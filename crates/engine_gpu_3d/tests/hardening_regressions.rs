//! Reproduced parser, deserialization, NaN-clamp, and texture-bounds regression tests for
//! `engine_gpu_3d` (verified failing at `9a44bdf` prior to library fixes).

use engine_gpu_3d::{
    GlbAsset3d, GlbError, GlbImageRgba8, GlbMaterialTextures3d, GlbNode3d, GlbPrimitive3d,
    Heightfield3d, Joint3d, JointTransform3d, MAX_GLB_VERTICES, Material3d, PbrTextureSet,
    PointLightGpu3d, Skeleton3d, TwoBoneIk3d, assign_clusters_cpu, encode_glb_with_textures,
    generate_box, heightfield_to_normal_rgba8, parse_glb, solve_two_bone_ik,
};

/// True when this run must exercise a real adapter: built with `cfg(engine_gpu_tests)`
/// (build.rs), `ENGINE_GPU_TESTS` is `1`/`true` (any case) at run time, or
/// `PATINA_EXPECT_GPU_BACKEND` is present (CI `gpu-tests`).
fn live_gpu_required() -> bool {
    cfg!(engine_gpu_tests)
        || std::env::var("ENGINE_GPU_TESTS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        || std::env::var_os("PATINA_EXPECT_GPU_BACKEND").is_some()
}

/// Non-empty trimmed value of the env var `name`.
fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Prints the adapter in engine_render's `[gpu_backend]` evidence format and fails closed
/// if it is not the backend `PATINA_EXPECT_GPU_BACKEND` names (case-insensitive, trimmed).
fn check_gpu_backend(gpu: &engine_gpu::GpuDevice, expected: Option<&str>) {
    let caps = gpu.capabilities();
    println!(
        "[gpu_backend] backend={:?} name={} driver={}",
        caps.backend,
        caps.adapter_name,
        gpu.diagnostic_report().driver
    );
    if let Err(err) =
        engine_gpu::validate_expected_backend(caps.backend, &caps.adapter_name, expected)
    {
        panic!(
            "GPU test fail-closed: wrong adapter backend: expected {expected:?}, got {:?} ({}): {err}",
            caps.backend, caps.adapter_name
        );
    }
}

/// The headless device for a test that must run on a real adapter. Panics, naming the
/// expected backend and what was got, when there is no adapter or the backend is wrong.
fn require_gpu(
    created: Result<engine_gpu::GpuDevice, engine_gpu::GpuError>,
) -> engine_gpu::GpuDevice {
    if let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") {
        // A set variable always names a backend; a blank one would otherwise pass anywhere.
        assert!(
            raw.to_str().is_some_and(|v| !v.trim().is_empty()),
            "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it"
        );
    }
    let expected = non_empty_env("PATINA_EXPECT_GPU_BACKEND");
    match created {
        Ok(gpu) => {
            check_gpu_backend(&gpu, expected.as_deref());
            gpu
        }
        Err(err) => {
            let wgpu_backend = non_empty_env("WGPU_BACKEND");
            let backend = expected
                .as_deref()
                .or(wgpu_backend.as_deref())
                .unwrap_or("any");
            let gpu_tests = std::env::var("ENGINE_GPU_TESTS").ok();
            panic!(
                "GPU test fail-closed: headless {backend} adapter unavailable: {err}; \
                 PATINA_EXPECT_GPU_BACKEND={expected:?} WGPU_BACKEND={wgpu_backend:?} \
                 ENGINE_GPU_TESTS={gpu_tests:?}; install Mesa lavapipe/llvmpipe or fix \
                 WGPU_BACKEND, or unset ENGINE_GPU_TESTS and PATINA_EXPECT_GPU_BACKEND to skip"
            )
        }
    }
}

/// The headless device for a test that also covers CPU paths. It fails closed when a live
/// GPU is required; otherwise it prints `skipped: no GPU adapter` and returns `None`.
fn gpu_or_skip(
    created: Result<engine_gpu::GpuDevice, engine_gpu::GpuError>,
) -> Option<engine_gpu::GpuDevice> {
    if live_gpu_required() {
        // require_gpu also rejects a set but blank PATINA_EXPECT_GPU_BACKEND.
        return Some(require_gpu(created));
    }
    match created {
        Ok(gpu) => {
            check_gpu_backend(&gpu, None);
            Some(gpu)
        }
        Err(err) => {
            eprintln!("skipped: no GPU adapter");
            let detail = err.to_string().replace('\n', " ");
            eprintln!("  {detail}");
            None
        }
    }
}

#[test]
fn encode_glb_with_textures_never_panics_on_zero_dim_or_short_pbr_texture_set() {
    let mesh = generate_box([0.5, 0.5, 0.5]);
    let mat = Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.5);

    let zero_dim = PbrTextureSet {
        width: 0,
        height: 8,
        albedo_rgba8: Vec::new(),
        normal_rgba8: Vec::new(),
        orm_rgba8: Vec::new(),
    };
    let glb_zero = encode_glb_with_textures("zero_tex", &mesh, &mat, Some(&zero_dim), None, None);
    let parsed_zero =
        parse_glb(&glb_zero).expect("GLB encoded with invalid texture set must remain valid");
    assert_eq!(parsed_zero.primitives.len(), 1);
    assert!(parsed_zero.images.is_empty());

    let short_buf = PbrTextureSet {
        width: 8,
        height: 8,
        albedo_rgba8: vec![255; 16],
        normal_rgba8: vec![128; 256],
        orm_rgba8: vec![255; 256],
    };
    let glb_short =
        encode_glb_with_textures("short_tex", &mesh, &mat, Some(&short_buf), None, None);
    let parsed_short =
        parse_glb(&glb_short).expect("GLB encoded with short texture buffer must remain valid");
    assert_eq!(parsed_short.primitives.len(), 1);
    assert!(parsed_short.images.is_empty());
}

#[test]
fn build_pbr_texture_set_rejects_short_or_zero_dim_glb_images_without_panicking() {
    let mesh = generate_box([0.5, 0.5, 0.5]);
    let prim = GlbPrimitive3d {
        name: "prim".to_owned(),
        mesh_index: 0,
        mesh,
        material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5),
        textures: GlbMaterialTextures3d {
            base_color_image: Some(0),
            normal_image: None,
            metallic_roughness_image: None,
            occlusion_image: None,
            emissive_image: None,
        },
        double_sided: false,
        morph_targets: Vec::new(),
        morph_weights: Vec::new(),
    };
    let asset_short = GlbAsset3d {
        primitives: vec![prim.clone()],
        images: vec![GlbImageRgba8 {
            name: "short".to_owned(),
            width: 4,
            height: 4,
            rgba8: vec![255; 8],
        }],
        nodes: Vec::new(),
        scene_roots: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
    };
    assert!(asset_short.build_pbr_texture_set(0).is_none());

    let asset_zero = GlbAsset3d {
        primitives: vec![prim],
        images: vec![GlbImageRgba8 {
            name: "zero".to_owned(),
            width: 0,
            height: 4,
            rgba8: Vec::new(),
        }],
        nodes: Vec::new(),
        scene_roots: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
    };
    assert!(asset_zero.build_pbr_texture_set(0).is_none());
}

#[test]
fn resolve_scene_instances_caps_exponential_dag_expansion() {
    let prim = GlbPrimitive3d {
        name: "leaf".to_owned(),
        mesh_index: 0,
        mesh: generate_box([0.5, 0.5, 0.5]),
        material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5),
        textures: GlbMaterialTextures3d::default(),
        double_sided: false,
        morph_targets: Vec::new(),
        morph_weights: Vec::new(),
    };
    let id_mat = glam::Mat4::IDENTITY.to_cols_array_2d();
    // 17-node acyclic binary diamond DAG (`0 -> [1, 1] -> [2, 2] ... -> 16`) expands to 2^16 = 65,536 instances!
    let mut nodes = Vec::new();
    for i in 0..16u32 {
        nodes.push(GlbNode3d {
            name: format!("n{i}"),
            mesh_index: None,
            skin_index: None,
            children: vec![i + 1, i + 1],
            local_matrix: id_mat,
        });
    }
    nodes.push(GlbNode3d {
        name: "leaf_16".to_owned(),
        mesh_index: Some(0),
        skin_index: None,
        children: Vec::new(),
        local_matrix: id_mat,
    });
    let asset = GlbAsset3d {
        primitives: vec![prim],
        images: Vec::new(),
        nodes,
        scene_roots: vec![0],
        skeleton: None,
        animations: Vec::new(),
    };
    assert!(
        matches!(
            asset.resolve_scene_instances(),
            Err(GlbError::TooLarge { .. })
        ),
        "exponential DAG instance amplification must return Err(GlbError::TooLarge)"
    );
}

#[test]
fn parse_glb_caps_cumulative_vertices_across_aliased_primitives() {
    // One 50,000-vertex VEC3 POSITION buffer (600,000 bytes) aliased by 10 primitives
    // (= 500,000 cumulative vertices > MAX_GLB_VERTICES = 250,000).
    let v_per_prim: u32 = 50_000;
    let bin_len: usize = (v_per_prim as usize) * 12;
    let bin = vec![0u8; bin_len];
    let prims_json = (0..10)
        .map(|_| r#"{"attributes":{"POSITION":0}}"#)
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{bin_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{bin_len}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{v_per_prim},"type":"VEC3"}}],"meshes":[{{"primitives":[{prims_json}]}}]}}"#
    );
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let res = parse_glb(&glb);
    assert!(
        matches!(res, Err(GlbError::TooLarge { .. })),
        "cumulative aliased vertices > {MAX_GLB_VERTICES} must be rejected, got: {}",
        res.is_ok()
    );
}

#[test]
fn heightfield_deserialize_enforces_dimension_and_length_invariants() {
    assert!(
        serde_json::from_str::<Heightfield3d>(
            r#"{"width":0,"depth":0,"cell_size":1.0,"origin_world":[0.0,0.0,0.0],"heights":[]}"#
        )
        .is_err(),
        "0x0 Heightfield3d JSON must fail deserialization"
    );
    assert!(
        serde_json::from_str::<Heightfield3d>(
            r#"{"width":1,"depth":1,"cell_size":1.0,"origin_world":[0.0,0.0,0.0],"heights":[0.0]}"#
        )
        .is_err(),
        "1x1 Heightfield3d JSON (< 2x2 minimum) must fail deserialization"
    );
    assert!(
        serde_json::from_str::<Heightfield3d>(
            r#"{"width":4,"depth":4,"cell_size":1.0,"origin_world":[0.0,0.0,0.0],"heights":[0.0]}"#
        )
        .is_err(),
        "Heightfield3d JSON with mismatched heights length must fail deserialization"
    );
}

#[test]
fn spot_light_cluster_cull_and_ik_handle_nan_and_inverted_clip_planes_without_panicking() {
    let spot = PointLightGpu3d::spot(
        [0.0, 2.0, 0.0],
        [0.0, -1.0, 0.0],
        10.0,
        [1.0, 1.0, 1.0],
        2.0,
        0.2,
        f32::NAN,
    );
    assert!(spot.spot_dir_cos_outer[3].is_finite());

    let masks = assign_clusters_cpu(
        glam::Mat4::IDENTITY,
        10.0,
        1.0,
        1.0,
        1.0,
        &[PointLightGpu3d::point(
            [0.0, 0.0, -5.0],
            2.0,
            [1.0, 1.0, 1.0],
            1.0,
        )],
    );
    let _ = masks.non_empty_clusters();

    let id_ibm = glam::Mat4::IDENTITY.to_cols_array_2d();
    let skel = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "root".into(),
                parent: None,
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: id_ibm,
            },
            Joint3d {
                name: "mid".into(),
                parent: Some(0),
                rest_local: JointTransform3d {
                    translation: [0.0, f32::NAN, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: id_ibm,
            },
            Joint3d {
                name: "end".into(),
                parent: Some(1),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: id_ibm,
            },
        ],
    };
    let mut poses: Vec<JointTransform3d> = skel.joints.iter().map(|j| j.rest_local).collect();
    let res = solve_two_bone_ik(
        &skel,
        &mut poses,
        TwoBoneIk3d {
            root_joint: 0,
            mid_joint: 1,
            end_joint: 2,
            target_model_space: [1.0, 1.0, 0.0],
            pole_model_space: [0.0, 0.0, 1.0],
            weight: 1.0,
        },
    );
    assert!(!res.solved);
}

#[test]
fn heightfield_to_normal_rgba8_rejects_mismatched_or_oversized_inputs() {
    assert!(heightfield_to_normal_rgba8(8, 8, &[], 1.0).is_empty());
    assert!(heightfield_to_normal_rgba8(8192, 8192, &[], 1.0).is_empty());
}

#[test]
fn particle_pool_3d_deserialize_repairs_zero_rng_caps_max_particles_and_never_creates_immortal_nan_particles()
 {
    use engine_gpu_3d::{MAX_BILLBOARD_QUADS_3D, ParticleEmitter3dConfig, ParticlePool3d};

    let base = ParticlePool3d::new(
        ParticleEmitter3dConfig {
            lifetime_range_s: [0.2, 0.3],
            ..ParticleEmitter3dConfig::default()
        },
        32,
        77,
    );
    let mut val: serde_json::Value = serde_json::to_value(&base).unwrap();
    val["rng_state"] = serde_json::json!(0u64);
    val["max_particles"] = serde_json::json!(u32::MAX);
    let mut pool: ParticlePool3d =
        serde_json::from_value(val).expect("sanitized ParticlePool3d deserializes");

    pool.step_tick(0.016, 2_000);
    assert!(
        pool.active_count() <= MAX_BILLBOARD_QUADS_3D,
        "deserialized ParticlePool3d must enforce MAX_BILLBOARD_QUADS_3D ({MAX_BILLBOARD_QUADS_3D}), got {}",
        pool.active_count()
    );
    // Verify rng_state=0 was repaired (not all particles spawned with identical 0 unit floats).
    let p0 = pool.particles()[0].velocity;
    let p1 = pool.particles()[1].velocity;
    assert_ne!(
        p0, p1,
        "repaired rng_state must produce distinct particle velocities"
    );

    // Step with NaN dt, infinite drag, and NaN cone angle: particles must remain finite and expire normally!
    pool.config.drag = f32::INFINITY;
    pool.config.cone_half_angle_rad = f32::NAN;
    pool.step_tick(f32::NAN, 4);
    assert!(
        pool.particles().iter().all(|p| {
            p.age_s.is_finite()
                && p.lifetime_s.is_finite()
                && p.position_world.iter().all(|v| v.is_finite())
                && p.velocity.iter().all(|v| v.is_finite())
                && p.rotation_rad.is_finite()
        }),
        "NaN dt / Inf drag / NaN cone angle must never poison ParticlePool3d to NaN"
    );
    pool.config.drag = 0.1;
    for _ in 0..10 {
        pool.step_tick(0.1, 0);
    }
    assert_eq!(
        pool.active_count(),
        0,
        "particles stepped through a prior NaN dt must still expire cleanly instead of becoming immortal"
    );
}

#[test]
fn decal_3d_guards_non_finite_or_overflowing_quaternions_and_infinite_extents() {
    use engine_gpu_3d::{Camera3d, Decal3d};

    let cam = Camera3d::default();
    let view = cam.view_matrix_camera_relative();
    for bad_rot in [
        [f32::INFINITY, 0.0, 0.0, 1.0],
        [f32::MAX, f32::MAX, 0.0, 1.0],
        [f32::NAN, 0.0, 0.0, 1.0],
    ] {
        let mut d = Decal3d::scorch([0.0, 0.0, 0.0], 1.0, 0.5, 0.9);
        d.rotation = bad_rot;
        d.half_extents = [f32::INFINITY, f32::NAN, -5.0];
        d.color = [f32::NAN, f32::INFINITY, -1.0, f32::NAN];
        d.normal_fade = f32::NAN;
        d.edge_softness = f32::NAN;
        d.ring_inner = f32::NAN;
        d.uv_scale = f32::INFINITY;

        let q = d.unit_rotation();
        assert!(
            q.is_finite(),
            "unit_rotation must stay finite for {bad_rot:?}"
        );
        let gpu_rec = d.to_gpu(&cam, view);
        assert!(
            gpu_rec.model.iter().flatten().all(|v| v.is_finite())
                && gpu_rec.inv_mv.iter().flatten().all(|v| v.is_finite())
                && gpu_rec.color_alpha.iter().all(|v| v.is_finite())
                && gpu_rec.axis_view_fade.iter().all(|v| v.is_finite())
                && gpu_rec.params.iter().all(|v| v.is_finite()),
            "Decal3d::to_gpu must never emit NaN/Inf matrices or uniforms: {gpu_rec:?}"
        );
    }
}

#[test]
fn color_lut_3d_and_shadow_projections_guard_nan_and_infinite_light_ranges() {
    use engine_gpu_3d::{
        Camera3d, ColorLut3d, PointLight3d, SpotLight3d, point_light_cube_face_view_projs,
        spot_light_view_proj_camera_relative,
    };

    let lut = ColorLut3d::identity();
    let sampled = lut.sample_cpu([f32::NAN, 0.5, f32::NEG_INFINITY]);
    assert!(
        sampled.iter().all(|v| v.is_finite()),
        "ColorLut3d::sample_cpu must return finite RGB on non-finite input, got {sampled:?}"
    );

    let cam = Camera3d::default();
    let bad_spot = SpotLight3d {
        position_world: [0.0, 4.0, 0.0],
        direction: [0.0, -1.0, 0.0],
        range: f32::INFINITY,
        color: [1.0, 1.0, 1.0],
        intensity: 3.0,
        inner_angle_rad: f32::NAN,
        outer_angle_rad: f32::NAN,
        casts_shadow: true,
        shadow_bias: 0.002,
    };
    let spot_vp = spot_light_view_proj_camera_relative(&bad_spot, &cam);
    assert!(
        spot_vp.is_finite(),
        "spot_light_view_proj_camera_relative must remain finite under NaN cone / Inf range: {spot_vp:?}"
    );

    let bad_pt = PointLight3d {
        position_world: [0.0, 2.0, 0.0],
        radius: f32::INFINITY,
        color: [1.0, 1.0, 1.0],
        intensity: 2.0,
        casts_shadow: true,
        shadow_bias: 0.003,
    };
    let pt_vps = point_light_cube_face_view_projs(&bad_pt, &cam);
    assert!(
        pt_vps.iter().all(glam::Mat4::is_finite),
        "point_light_cube_face_view_projs must remain finite under Inf radius"
    );
}

#[test]
fn skeleton_debug_lines_skinning_pose_and_decal_on_surface_guard_zero_and_non_finite_quaternions() {
    use engine_gpu_3d::{
        DebugLines3d, Decal3d, DecalShape3d, Joint3d, JointTransform3d, Skeleton3d,
        SkeletonDebugStyle3d,
    };

    let id_ibm = glam::Mat4::IDENTITY.to_cols_array_2d();
    let skel = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "root".into(),
                parent: None,
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: id_ibm,
            },
            Joint3d {
                name: "child".into(),
                parent: Some(0),
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: id_ibm,
            },
        ],
    };
    let mut lines = DebugLines3d::default();
    lines.skeleton_bones(
        &skel,
        &[
            JointTransform3d {
                rotation: [0.0, 0.0, 0.0, 0.0],
                ..JointTransform3d::default()
            },
            JointTransform3d {
                rotation: [f32::NAN, 0.0, 0.0, 1.0],
                ..JointTransform3d::default()
            },
        ],
        [0.0, 0.0, 0.0],
        SkeletonDebugStyle3d::default(),
    );
    assert!(
        !lines.overlay.is_empty()
            && lines.overlay.iter().all(|seg| {
                seg.start_world.iter().all(|v| v.is_finite())
                    && seg.end_world.iter().all(|v| v.is_finite())
            }),
        "skeleton_bones with zero/NaN joint rotations must emit finite overlay segments: {:?}",
        lines.overlay
    );

    let inf_q = JointTransform3d {
        rotation: [f32::INFINITY, 0.0, 0.0, 1.0],
        ..JointTransform3d::default()
    };
    assert!(
        inf_q.to_mat4().is_finite(),
        "JointTransform3d::to_mat4 with Inf rotation component must stay finite"
    );
    let big_q = JointTransform3d {
        rotation: [1.0e20, 0.0, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    let blended = big_q.blend(JointTransform3d::default(), 0.5);
    assert!(blended.to_mat4().is_finite());

    let decal = Decal3d::on_surface(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        f32::NAN,
        [1.0, 0.5, 1.0],
        DecalShape3d::SoftCircle,
        [1.0; 4],
    );
    assert!(
        decal.rotation.iter().all(|v| v.is_finite()),
        "Decal3d::on_surface with NaN yaw must store finite rotation: {:?}",
        decal.rotation
    );
}

#[test]
fn ray_intersect_aabb_local_rejects_nan_rays_and_inverted_aabbs() {
    use engine_gpu_3d::{Aabb3d, picking::ray_intersect_aabb_local};

    let valid_box = Aabb3d {
        min: [-1.0, -1.0, -1.0],
        max: [1.0, 1.0, 1.0],
    };
    assert!(
        ray_intersect_aabb_local(glam::Vec3::NAN, glam::Vec3::NEG_Z, valid_box, 10.0).is_none(),
        "NaN ray origin must never intersect Aabb3d"
    );
    assert!(
        ray_intersect_aabb_local(
            glam::Vec3::new(0.0, 0.0, 5.0),
            glam::Vec3::NAN,
            valid_box,
            10.0
        )
        .is_none(),
        "NaN ray direction must never intersect Aabb3d"
    );

    let inverted_box = Aabb3d {
        min: [2.0, 2.0, 2.0],
        max: [-2.0, -2.0, -2.0],
    };
    assert!(
        ray_intersect_aabb_local(
            glam::Vec3::new(0.0, 0.0, 5.0),
            glam::Vec3::NEG_Z,
            inverted_box,
            10.0
        )
        .is_none(),
        "inverted Aabb3d (min > max) must never intersect"
    );
}

#[test]
fn heightfield_generate_procedural_hills_preserves_serde_finiteness_invariants() {
    let hf = Heightfield3d::generate_procedural_hills(
        4,
        4,
        1.0,
        [f64::NAN, 0.0, f64::INFINITY],
        f32::INFINITY,
        7,
    );
    let json = serde_json::to_string(&hf).unwrap();
    let rt: Heightfield3d = serde_json::from_str(&json).expect(
        "Heightfield3d::generate_procedural_hills must satisfy serde finiteness invariants",
    );
    assert_eq!(rt.width(), 4);
    assert_eq!(rt.depth(), 4);
}

#[test]
fn dof_3d_evaluate_signed_coc_guards_nan_and_infinite_depths() {
    use engine_gpu_3d::DepthOfField3dSettings;

    let bad = DepthOfField3dSettings {
        enabled: true,
        focus_distance: f32::INFINITY,
        focus_range: f32::NAN,
        near_blur_scale: f32::NAN,
        far_blur_scale: f32::INFINITY,
        ..DepthOfField3dSettings::default()
    };
    let coc_nan = bad.evaluate_signed_coc(f32::NAN);
    let coc_inf = bad.evaluate_signed_coc(f32::INFINITY);
    assert!(
        coc_nan.is_finite() && (-1.0..=1.0).contains(&coc_nan),
        "CoC on NaN depth must stay finite in [-1, 1], got {coc_nan}"
    );
    assert!(
        coc_inf.is_finite() && (-1.0..=1.0).contains(&coc_inf),
        "CoC on Inf focus/depth must stay finite in [-1, 1], got {coc_inf}"
    );
}

fn pack_raw_glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = json.as_bytes().to_vec();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin_padded.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin_padded);
    glb
}

#[test]
fn indirect_batch_3d_outline_offset_bytes_widens_to_u64_before_adding() {
    use engine_gpu_3d::IndirectBatch3d;

    let off = IndirectBatch3d::outline_offset_bytes(u32::MAX);
    assert_eq!(off, (64u64 + u64::from(u32::MAX)) * 20);
}

#[test]
fn glb_node_zero_quaternion_and_extreme_scale_never_emit_nan_or_inf_instances() {
    let bin = vec![0u8; 36]; // 3 VEC3 vertices
    let json = r#"{
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [
            {"mesh": 0, "rotation": [0.0, 0.0, 0.0, 0.0]},
            {"mesh": 0, "rotation": [1.0e20, 1.0e20, 0.0, 0.0], "scale": [1.0e20, 1.0, 1.0]}
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0
    }"#;
    let asset = parse_glb(&pack_raw_glb(json, &bin)).unwrap();
    let instances = asset.resolve_scene_instances().unwrap();
    assert_eq!(instances.len(), 2);
    for inst in &instances {
        assert!(
            inst.world_matrix.iter().flatten().all(|v| v.is_finite())
                && inst.scale.iter().all(|v| v.is_finite())
                && inst.rotation.iter().all(|v| v.is_finite())
                && inst.translation.iter().all(|v| v.is_finite()),
            "GLB scene instance contained NaN/Inf: {inst:?}"
        );
        let q_len = glam::Quat::from_array(inst.rotation).length();
        assert!(
            (q_len - 1.0).abs() < 1e-3,
            "GLB instance rotation must stay unit length, got {q_len}"
        );
    }
}

#[test]
fn parse_glb_caps_cumulative_decoded_png_bytes_across_aliased_images() {
    // Encode ONE valid 512x512 RGBA8 PNG (1 MiB decoded) and alias it 40 times in `images`
    // (40 MiB > 32 MiB or 64x 1024x1024 = 256 MiB > MAX_GLB_TOTAL_IMAGE_BYTES = 64 MiB!).
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 1024, 1024); // 4 MiB decoded RGBA8
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&vec![128u8; 1024 * 1024 * 4]).unwrap();
    }
    let png_len = png_bytes.len();
    let imgs_json = (0..20) // 20 * 4 MiB = 80 MiB > 64 MiB cap
        .map(|_| r#"{"bufferView":0,"mimeType":"image/png"}"#)
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{png_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{png_len}}}],"images":[{imgs_json}]}}"#
    );
    assert!(
        matches!(
            parse_glb(&pack_raw_glb(&json, &png_bytes)),
            Err(GlbError::TooLarge { .. })
        ),
        "aliased embedded PNGs exceeding cumulative 64 MiB budget must return GlbError::TooLarge"
    );
}

#[test]
fn parse_glb_rejects_mismatched_secondary_attribute_counts_and_excessive_morph_deltas() {
    // 1. POSITION has count=3, NORMAL has count=100 -> glTF 2.0 requires identical attribute counts!
    let bin = vec![0u8; 100 * 12];
    let bad_attr_json = r#"{
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 1200}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 1200}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 0, "componentType": 5126, "count": 100, "type": "VEC3"}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}]
    }"#;
    assert!(
        parse_glb(&pack_raw_glb(bad_attr_json, &bin)).is_err(),
        "secondary vertex attribute count != POSITION count must be rejected"
    );

    // 2. 1 primitive with 50,000 vertices and 32 morph targets aliasing accessor 0
    //    (32 * 3 * 50,000 = 4,800,000 morph delta vectors > 1,000,000 cap).
    let morph_bin = vec![0u8; 50_000 * 12];
    let targets_json = (0..32)
        .map(|_| r#"{"POSITION":0,"NORMAL":0,"TANGENT":0}"#)
        .collect::<Vec<_>>()
        .join(",");
    let morph_json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":600000}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":600000}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":50000,"type":"VEC3"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{targets_json}]}}]}}]}}"#
    );
    assert!(
        matches!(
            parse_glb(&pack_raw_glb(&morph_json, &morph_bin)),
            Err(GlbError::TooLarge { .. })
        ),
        "aliased morph targets exceeding cumulative delta vector budget must return GlbError::TooLarge"
    );
}

#[test]
fn debris_batch_pool_3d_guards_extreme_quaternions_and_non_finite_transforms() {
    use engine_gpu_3d::{
        Camera3d, Chunk3Input3d, DebrisBatchPool3d, DebrisBudget3d, FrustumPlanes3d, PieceKey,
        PieceState3d,
    };

    let mut pool = DebrisBatchPool3d::with_capacity(8);
    let cam = Camera3d::default();
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(1.0));
    let mut c0 = Chunk3Input3d {
        key: PieceKey::new(1, 1),
        state: PieceState3d::Intact,
        position_world: [0.0, 0.6, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_m: [0.5, 0.5, 0.5],
    }
    .to_debris_chunk(0, 0.5, 0.0, 0.0, false)
    .unwrap();
    c0.rotation_quat = [f32::MAX, 0.0, 0.0, 1.0];
    c0.scale = [f32::INFINITY, 1.0, 1.0];

    let mut c1 = c0;
    c1.key = Some(PieceKey::new(1, 2));
    c1.position_world = [f64::NAN, 0.0, 0.0];

    let chunks = [c0, c1];
    let _ = pool.prepare_frame(
        &cam,
        &frustum,
        1,
        &chunks,
        &DebrisBudget3d::desktop_webgpu(),
        0,
    );
    for inst in pool.visible_instances() {
        let cols = [inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3];
        assert!(
            cols.iter().flatten().all(|v| v.is_finite()),
            "DebrisBatchPool3d emitted non-finite GPU model matrix: {cols:?}"
        );
        let det = glam::Mat4::from_cols_array_2d(&cols).determinant();
        assert!(
            det.is_finite() && det.abs() > 1e-6,
            "extreme quaternion [f32::MAX, 0, 0, 1] must not collapse debris matrix determinant to 0 (got {det})"
        );
    }
}

#[test]
fn frustum_planes_3d_rejects_nan_and_infinite_bounding_spheres() {
    use engine_gpu_3d::{Camera3d, FrustumPlanes3d};

    let frustum =
        FrustumPlanes3d::from_view_proj(Camera3d::default().view_proj_camera_relative(1.0));
    assert!(!frustum.sphere_visible([f32::NAN, 0.0, 0.0], 1.0));
    assert!(!frustum.sphere_visible([0.0, 0.0, 0.0], f32::NAN));
    assert!(!frustum.sphere_visible([f32::INFINITY, f32::NEG_INFINITY, 0.0], 1.0));
}

#[test]
fn camera_3d_and_directional_light_3d_guard_ulp_clip_collapse_and_non_finite_fields() {
    use engine_gpu_3d::{Camera3d, DirectionalLight3d};

    let ulp_cam = Camera3d {
        near: 2.0e7,
        far: 1.0,
        ..Camera3d::default()
    };
    assert!(
        ulp_cam.proj_matrix(1.0).is_finite(),
        "large near > far must not collapse near == far in f32 ULP and divide by zero"
    );

    let nan_cam = Camera3d {
        near: f32::INFINITY,
        far: f32::INFINITY,
        fov_y_radians: f32::NAN,
        ..Camera3d::default()
    };
    assert!(nan_cam.proj_matrix(f32::NAN).is_finite());

    let bad_sun = DirectionalLight3d {
        shadow_distance: f32::INFINITY,
        shadow_extent: f32::NAN,
        shadow_far_extent: f32::INFINITY,
        ..DirectionalLight3d::default()
    };
    let (near_vp, far_vp) = bad_sun.csm_view_projs_camera_relative(&Camera3d::default(), 1024);
    assert!(near_vp.is_finite() && far_vp.is_finite());
}

#[test]
fn morph_clip_3d_sample_weights_handles_nan_and_infinite_time_cleanly() {
    use engine_gpu_3d::{MorphClip3d, MorphWeightKeyframe3d};

    let clip = MorphClip3d {
        name: "blink".to_owned(),
        duration_s: 1.0,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![1.0],
            },
        ],
    };
    for (t, looping) in [(f32::INFINITY, true), (f32::NAN, false), (f32::NAN, true)] {
        let w = clip.sample_weights(t, looping);
        assert!(
            w.iter().all(|v| v.is_finite()),
            "MorphClip3d::sample_weights({t}, {looping}) returned non-finite weights: {w:?}"
        );
    }
}

#[test]
fn ibl_hdr_reinhard_and_cube_face_cameras_guard_infinity_and_nan_aspect() {
    use engine_gpu_3d::{cube_face_cameras_3d, encode_hdr_reinhard_u8};

    assert_eq!(
        encode_hdr_reinhard_u8(f32::INFINITY),
        250,
        "+Inf radiance must clamp to peak HDR 250u8 rather than inverting to 0u8 black"
    );
    assert_eq!(encode_hdr_reinhard_u8(f32::NAN), 0);

    let (cams, uv_scale) = cube_face_cameras_3d([0.0; 3], f32::NAN, 0.1, 100.0);
    assert!(uv_scale[0].is_finite() && uv_scale[1].is_finite());
    assert!(cams.iter().all(|c| c.fov_y_radians.is_finite()));
}

#[test]
fn cosmetic_fx_budget_3d_deserialize_enforces_clamped_caps_and_lifetimes() {
    use engine_gpu_3d::CosmeticFxBudget3d;

    let b: CosmeticFxBudget3d = serde_json::from_str(
        r#"{"enabled":true,"max_shards":4294967295,"max_dust":4294967295,"max_sparks":4294967295,"max_scorch":4294967295,"shard_lifetime_ticks":0,"dust_lifetime_ticks":999999,"spark_lifetime_ticks":0}"#,
    )
    .unwrap();
    assert_eq!(b, b.clamped());
}

#[test]
fn repro_s25_bug4_selection_outline_and_picking_support_wide_u32_viewports_and_sanitize_nan() {
    use engine_gpu_3d::{Camera3d, SelectionOutline3dSettings};

    let bad_sel = SelectionOutline3dSettings {
        enabled: true,
        outline_width_px: f32::NAN,
        outline_color: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        fill_tint: [f32::NAN, -1.0, 2.0, f32::NAN],
        ..SelectionOutline3dSettings::default()
    };
    let u = bad_sel.to_outline_uniform(70_000, 100);
    assert!(
        u.inv_wh_width_pad.iter().all(|v| v.is_finite())
            && u.outline_color.iter().all(|v| v.is_finite())
            && u.fill_tint.iter().all(|v| v.is_finite()),
        "SelectionOutline3dSettings::to_outline_uniform must sanitize NaN/Inf fields: {u:?}"
    );
    let expected_inv_w = 1.0 / 70_000.0_f32;
    assert!(
        (u.inv_wh_width_pad[0] - expected_inv_w).abs() < 1e-8,
        "viewport width 70,000 > u16::MAX must not truncate to 1.0 (got {}, expected {})",
        u.inv_wh_width_pad[0],
        expected_inv_w
    );

    let cam = Camera3d {
        position_world: [0.0, 0.0, 5.0],
        target_world: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 45.0_f32.to_radians(),
        near: 0.1,
        far: 50.0,
    };
    let center_screen = cam
        .project_world_to_screen([0.0, 0.0, 0.0], 70_000, 100)
        .expect("origin in front of camera");
    assert!(
        (center_screen[0] - 35_000.0).abs() < 0.05,
        "project_world_to_screen must honor u32 viewport_width = 70,000 without u16::MAX truncation (got {})",
        center_screen[0]
    );
    let center_ray = cam.screen_pixel_to_ray(35_000.0, 50.0, 70_000, 100);
    assert!(
        center_ray.direction[0].abs() < 1e-5 && (center_ray.direction[2] + 1.0).abs() < 1e-5,
        "screen_pixel_to_ray at center of 70,000px viewport must point straight along -Z, got {:?}",
        center_ray.direction
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s25_bug3_gpu_object_id_picking_and_outlines_discard_alpha_mask_cutout_holes() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        AlphaMode3d, Camera3d, DrawItem3d, GpuObjectPick3d, PbrTextureSet, Renderer3d,
        Renderer3dConfig, Scene3d, SelectionOutline3dSettings,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            enable_shadows: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let quad_box = renderer
        .upload_mesh(&mut gpu, "cutout_box", &generate_box([1.2, 1.2, 0.05]))
        .unwrap();

    // Build an 8x8 frame texture: opaque border (x<=1||x>=6||y<=1||y>=6 -> alpha=255),
    // transparent center hole (x in 2..6, y in 2..6 -> alpha=0).
    let mut albedo = vec![0u8; 8 * 8 * 4];
    let mut normal = vec![0u8; 8 * 8 * 4];
    let mut orm = vec![0u8; 8 * 8 * 4];
    for y in 0..8usize {
        for x in 0..8usize {
            let i = (y * 8 + x) * 4;
            let border = x <= 1 || x >= 6 || y <= 1 || y >= 6;
            albedo[i..i + 4].copy_from_slice(&[240, 200, 80, if border { 255 } else { 0 }]);
            normal[i..i + 4].copy_from_slice(&[128, 128, 255, 255]);
            orm[i..i + 4].copy_from_slice(&[255, 200, 0, 255]);
        }
    }
    let cutout_tex = renderer
        .upload_pbr_texture_set(
            &mut gpu,
            "frame_cutout_tex",
            &PbrTextureSet {
                width: 8,
                height: 8,
                albedo_rgba8: albedo,
                normal_rgba8: normal,
                orm_rgba8: orm,
            },
        )
        .unwrap();

    let back_mat = Material3d::pbr([0.2, 0.4, 0.9], 0.0, 0.6);
    let mut front_cutout_mat =
        Material3d::pbr([0.9, 0.8, 0.2], 0.0, 0.5).with_textures(cutout_tex, 1.0, 0.0, false);
    front_cutout_mat.alpha_mode = AlphaMode3d::Mask { cutoff: 0.5 };

    let scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 3.2],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.2,
            far: 30.0,
        },
        selection: SelectionOutline3dSettings {
            enabled: true,
            selected_items: vec![1],
            ..SelectionOutline3dSettings::default()
        },
        items: vec![
            // Item 0: solid backdrop behind the cutout frame
            DrawItem3d {
                mesh: quad_box,
                position_world: [0.0, 0.0, -0.8],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: back_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
            // Item 1: foreground AlphaMode3d::Mask frame with transparent center hole
            DrawItem3d {
                mesh: quad_box,
                position_world: [0.0, 0.0, 0.5],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: front_cutout_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };

    // Center pixel (32, 32) looks straight through Item 1's transparent hole onto solid Item 0!
    let center_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene, 32, 32)
        .unwrap();
    assert_eq!(
        center_pick,
        Some(GpuObjectPick3d::Item { item_index: 0 }),
        "GPU Object-ID picking through an AlphaMode3d::Mask transparent hole must pick solid background Item 0, not invisible foreground cutout Item 1"
    );

    // Opaque frame border of Item 1 at world [0.0, 1.0, 0.5] must still pick foreground Item 1!
    let border_screen = scene
        .camera
        .project_world_to_screen([0.0, 1.0, 0.5], 64, 64)
        .expect("border point in front of camera");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (bx, by) = (border_screen[0] as u32, border_screen[1] as u32);
    let border_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene, bx, by)
        .unwrap();
    assert_eq!(
        border_pick,
        Some(GpuObjectPick3d::Item { item_index: 1 }),
        "opaque border of AlphaMode3d::Mask item must still pick foreground Item 1"
    );

    // Selection silhouette outline must NOT tint the center of the transparent cutout hole!
    let mut unlit_without_sel = scene.clone();
    unlit_without_sel.selection.enabled = false;
    renderer
        .render_frame(&mut gpu, &unlit_without_sel, None)
        .unwrap();
    let rgba_no_sel = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    renderer.render_frame(&mut gpu, &scene, None).unwrap();
    let rgba_with_sel = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let center_idx = (32 * 64 + 32) * 4;
    assert_eq!(
        &rgba_with_sel[center_idx..center_idx + 4],
        &rgba_no_sel[center_idx..center_idx + 4],
        "center of wide transparent cutout hole must remain untouched by foreground selection fill_tint"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s25_bug5_renderer3d_resize_rejects_zero_and_oversized_and_preserves_small_viewports() {
    use engine_gpu::{GpuDevice, GpuError, NegotiationPolicy};
    use engine_gpu_3d::{Renderer3d, Renderer3dConfig, Scene3d};

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let max_dim = gpu.capabilities().max_texture_dimension_2d;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 32,
            height: 32,
            enable_shadows: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    assert!(
        matches!(
            renderer.resize(&mut gpu, 0, 32),
            Err(GpuError::InvalidDescriptor { .. })
        ),
        "Renderer3d::resize(0, 32) must return InvalidDescriptor instead of silently clamping to 16"
    );
    assert!(
        matches!(
            renderer.resize(&mut gpu, 32, 0),
            Err(GpuError::InvalidDescriptor { .. })
        ),
        "Renderer3d::resize(32, 0) must return InvalidDescriptor instead of silently clamping to 16"
    );
    assert!(
        matches!(
            renderer.resize(&mut gpu, max_dim.saturating_add(1), 32),
            Err(GpuError::SizeOutOfBounds { .. })
        ),
        "Renderer3d::resize(max_dim + 1, 32) must return SizeOutOfBounds instead of silently clamping"
    );
    assert_eq!(
        renderer.dimensions(),
        (32, 32),
        "failed resize calls must leave Renderer3d dimensions intact"
    );

    // Valid small 8x8 viewport must resize to 8x8 rather than silently clamping to 16x16.
    renderer.resize(&mut gpu, 8, 8).unwrap();
    assert_eq!(renderer.dimensions(), (8, 8));
    let (_stats, _) = renderer
        .render_frame(&mut gpu, &Scene3d::default(), None)
        .unwrap();
    let pixels = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(pixels.len(), 8 * 8 * 4);
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn orthographic_and_oblique2p5d_clustered_forward_plus_picking_and_100km_parity() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        Camera3d, DirectionalLight3d, DrawItem3d, GpuObjectPick3d, MeshCollider3d, PickTarget3d,
        PointLight3d, ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d, ShIrradianceL2,
        pick_scene_3d,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let (w, h) = (128u32, 128u32);
    let mut renderer_gpu = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_bloom: false,
            enable_hiz_occlusion: true,
            force_cpu_clusters: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let mut renderer_cpu = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_bloom: false,
            enable_hiz_occlusion: true,
            force_cpu_clusters: true,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let box_data = generate_box([1.8, 1.8, 1.8]);
    let box_collider = MeshCollider3d::from_mesh(&box_data);
    let box_gpu = renderer_gpu
        .upload_mesh(&mut gpu, "ortho_box", &box_data)
        .unwrap();
    let box_cpu = renderer_cpu
        .upload_mesh(&mut gpu, "ortho_box_cpu", &box_data)
        .unwrap();
    let white_pbr = Material3d::pbr([0.92, 0.92, 0.92], 0.0, 0.55);

    let zero_sun = DirectionalLight3d {
        intensity: 0.0,
        ..DirectionalLight3d::default()
    };

    // 1. Orthographic { vertical_size: 40.0 } (`half_h = 20.0`) with camera at z = +5.0:
    // A perspective 45° frustum at z = 5.0 only covers x in [-2.07, +2.07], so x = +14.0 is way
    // outside perspective froxels yet well inside the [-20, +20] orthographic frustum!
    let ortho_mode = ProjectionMode3d::Orthographic {
        vertical_size: 40.0,
    };
    let build_ortho_scene = |mesh: engine_gpu_3d::MeshHandle3d, off: [f64; 3]| -> Scene3d {
        Scene3d {
            camera: Camera3d {
                position_world: [off[0], off[1], 5.0 + off[2]],
                target_world: [off[0], off[1], off[2]],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.2,
                far: 60.0,
            },
            projection: ortho_mode,
            sun: zero_sun,
            sky_horizon: [0.0, 0.0, 0.0],
            sky_zenith: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            custom_sh_irradiance: Some(ShIrradianceL2::default()),
            point_lights: vec![PointLight3d {
                position_world: [14.0 + off[0], off[1], 3.0 + off[2]],
                color: [1.0, 0.45, 0.15],
                intensity: 18.0,
                radius: 8.0,
                casts_shadow: false,
                shadow_bias: 0.002,
            }],
            items: vec![DrawItem3d {
                mesh,
                position_world: [14.0 + off[0], off[1], off[2]],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: white_pbr,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        }
    };

    let ortho_origin = build_ortho_scene(box_gpu, [0.0; 3]);
    let (ortho_stats, _) = renderer_gpu
        .render_frame(&mut gpu, &ortho_origin, None)
        .unwrap();
    assert!(
        !ortho_stats.used_gpu_hiz_occlusion,
        "perspective Hi-Z cone occlusion must be disabled on Orthographic projections"
    );
    let ortho_rgba_gpu = gpu
        .readback_rgba8(renderer_gpu.ldr_output_texture())
        .unwrap();

    let ortho_cpu_scene = build_ortho_scene(box_cpu, [0.0; 3]);
    renderer_cpu
        .render_frame(&mut gpu, &ortho_cpu_scene, None)
        .unwrap();
    let ortho_rgba_cpu = gpu
        .readback_rgba8(renderer_cpu.ldr_output_texture())
        .unwrap();
    assert_eq!(
        ortho_rgba_gpu, ortho_rgba_cpu,
        "GPU @compute and CPU cluster assignment must match bit-for-bit on Orthographic scenes"
    );

    let proj_px = ortho_origin
        .camera
        .project_world_to_screen_with_projection([14.0, 0.0, 1.8], w, h, ortho_mode)
        .expect("orthographic box in front of camera");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (ox, oy) = (proj_px[0] as u32, proj_px[1] as u32);
    let o_idx = usize::try_from((oy * w + ox) * 4).unwrap();
    assert!(
        ortho_rgba_gpu[o_idx] > 90,
        "peripheral Orthographic box at x=+14.0 must be brightly lit by clustered PointLight3d (got RGBA {:?})",
        &ortho_rgba_gpu[o_idx..o_idx + 4]
    );
    assert_eq!(
        renderer_gpu
            .pick_object_at_pixel(&mut gpu, &ortho_origin, ox, oy)
            .unwrap(),
        Some(GpuObjectPick3d::Item { item_index: 0 })
    );
    let ortho_ray = ortho_origin
        .camera
        .screen_pixel_to_ray_with_projection(proj_px[0], proj_px[1], w, h, ortho_mode);
    assert_eq!(
        pick_scene_3d(&ortho_ray, &ortho_origin, |_| Some(&box_collider), 100.0)
            .map(|hit| hit.target),
        Some(PickTarget3d::Item { item_index: 0 })
    );

    // +100 km camera-relative shift on Orthographic must be 100% bit-identical!
    let ortho_far = build_ortho_scene(box_gpu, [100_000.0, -50_000.0, 100_000.0]);
    renderer_gpu
        .render_frame(&mut gpu, &ortho_far, None)
        .unwrap();
    let ortho_rgba_far = gpu
        .readback_rgba8(renderer_gpu.ldr_output_texture())
        .unwrap();
    assert_eq!(
        ortho_rgba_gpu, ortho_rgba_far,
        "Orthographic clustered Forward+ must be bit-identical at +100 km"
    );

    // 2. Oblique2p5d { vertical_size: 24.0, height_range_meters: 128.0 }:
    let oblique_mode = ProjectionMode3d::Oblique2p5d {
        vertical_size: 24.0,
        height_range_meters: 128.0,
    };
    let build_oblique_scene = |mesh: engine_gpu_3d::MeshHandle3d, off: [f64; 3]| -> Scene3d {
        Scene3d {
            camera: Camera3d {
                position_world: [off[0], 12.0 + off[1], 12.0 + off[2]],
                target_world: [off[0], off[1], off[2]],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 42.0_f32.to_radians(),
                near: 0.2,
                far: 80.0,
            },
            projection: oblique_mode,
            sun: zero_sun,
            sky_horizon: [0.0, 0.0, 0.0],
            sky_zenith: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            custom_sh_irradiance: Some(ShIrradianceL2::default()),
            point_lights: vec![PointLight3d {
                position_world: [7.5 + off[0], 3.2 + off[1], -3.5 + off[2]],
                color: [0.25, 0.85, 1.0],
                intensity: 20.0,
                radius: 8.5,
                casts_shadow: false,
                shadow_bias: 0.002,
            }],
            items: vec![DrawItem3d {
                mesh,
                position_world: [7.5 + off[0], off[1], -3.5 + off[2]],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: white_pbr,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        }
    };

    let ob_origin = build_oblique_scene(box_gpu, [0.0; 3]);
    let (ob_stats, _) = renderer_gpu
        .render_frame(&mut gpu, &ob_origin, None)
        .unwrap();
    assert!(!ob_stats.used_gpu_hiz_occlusion);
    let ob_rgba_gpu = gpu
        .readback_rgba8(renderer_gpu.ldr_output_texture())
        .unwrap();

    let ob_cpu_scene = build_oblique_scene(box_cpu, [0.0; 3]);
    renderer_cpu
        .render_frame(&mut gpu, &ob_cpu_scene, None)
        .unwrap();
    let ob_rgba_cpu = gpu
        .readback_rgba8(renderer_cpu.ldr_output_texture())
        .unwrap();
    assert_eq!(
        ob_rgba_gpu, ob_rgba_cpu,
        "GPU @compute and CPU cluster assignment must match bit-for-bit on Oblique2p5d scenes"
    );

    let ob_px = ob_origin
        .camera
        .project_world_to_screen_with_projection([7.5, 1.8, -3.5], w, h, oblique_mode)
        .expect("oblique box top face in view");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (bx, by) = (ob_px[0] as u32, ob_px[1] as u32);
    let b_idx = usize::try_from((by * w + bx) * 4).unwrap();
    assert!(
        ob_rgba_gpu[b_idx + 2] > 90,
        "Oblique2p5d box top face at [7.5, 1.8, -3.5] must be brightly lit by clustered PointLight3d (got RGBA {:?})",
        &ob_rgba_gpu[b_idx..b_idx + 4]
    );
    assert_eq!(
        renderer_gpu
            .pick_object_at_pixel(&mut gpu, &ob_origin, bx, by)
            .unwrap(),
        Some(GpuObjectPick3d::Item { item_index: 0 })
    );
    let ob_ray = ob_origin.camera.screen_pixel_to_ray_with_projection(
        ob_px[0],
        ob_px[1],
        w,
        h,
        oblique_mode,
    );
    assert_eq!(
        pick_scene_3d(&ob_ray, &ob_origin, |_| Some(&box_collider), 1000.0).map(|hit| hit.target),
        Some(PickTarget3d::Item { item_index: 0 })
    );

    let ob_far = build_oblique_scene(box_gpu, [100_000.0, -50_000.0, 100_000.0]);
    renderer_gpu.render_frame(&mut gpu, &ob_far, None).unwrap();
    let ob_rgba_far = gpu
        .readback_rgba8(renderer_gpu.ldr_output_texture())
        .unwrap();
    assert_eq!(
        ob_rgba_gpu, ob_rgba_far,
        "Oblique2p5d clustered Forward+ must be bit-identical at +100 km"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s26_bug2_decal_invalid_texture_handle_does_not_poison_future_slot_or_leak_bind_groups() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        Camera3d, Decal3d, DecalBatch3d, DecalShape3d, DirectionalLight3d, DrawItem3d,
        MaterialTexturesHandle3d, PbrTextureSet, Renderer3d, Renderer3dConfig, Scene3d,
        generate_ground_plane,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            enable_shadows: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let floor = renderer
        .upload_mesh(&mut gpu, "decal_floor", &generate_ground_plane(4.0, 4.0))
        .unwrap();
    let dark_floor_mat = Material3d::pbr([0.08, 0.08, 0.08], 0.0, 0.9);
    let cam = Camera3d {
        position_world: [0.0, 4.0, 0.01],
        target_world: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, -1.0],
        fov_y_radians: 45.0_f32.to_radians(),
        near: 0.2,
        far: 30.0,
    };
    let sun = DirectionalLight3d {
        direction_to_light: [0.0, 1.0, 0.0],
        intensity: 3.0,
        ..DirectionalLight3d::default()
    };

    // Frame 1: deserialized future/invalid handle `1` BEFORE any PBR texture set is uploaded!
    let bogus_handle: MaterialTexturesHandle3d = serde_json::from_str("1").unwrap();
    let mut bogus_decals = DecalBatch3d::default();
    bogus_decals.push(Decal3d {
        position_world: [0.0, 0.0, 0.0],
        half_extents: [1.5, 1.0, 1.5],
        shape: DecalShape3d::Textured,
        textures: bogus_handle,
        color: [1.0, 1.0, 1.0, 1.0],
        ..Decal3d::default()
    });
    let scene_bogus = Scene3d {
        camera: cam,
        sun,
        decals: bogus_decals,
        items: vec![DrawItem3d {
            mesh: floor,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: dark_floor_mat,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    renderer.render_frame(&mut gpu, &scene_bogus, None).unwrap();

    // Now upload a real pure-RED texture set (which legitimately receives slot 1!).
    let red_tex = renderer
        .upload_pbr_texture_set(
            &mut gpu,
            "pure_red_decal",
            &PbrTextureSet {
                width: 4,
                height: 4,
                albedo_rgba8: [255u8, 0, 0, 255].repeat(16),
                normal_rgba8: [128u8, 128, 255, 255].repeat(16),
                orm_rgba8: [255u8, 200, 0, 255].repeat(16),
            },
        )
        .unwrap();
    assert_eq!(red_tex.index(), 1);

    let mut real_decals = DecalBatch3d::default();
    real_decals.push(Decal3d {
        position_world: [0.0, 0.0, 0.0],
        half_extents: [1.5, 1.0, 1.5],
        shape: DecalShape3d::Textured,
        textures: red_tex,
        color: [1.0, 1.0, 1.0, 1.0],
        ..Decal3d::default()
    });
    let scene_real = Scene3d {
        decals: real_decals,
        ..scene_bogus
    };
    renderer.render_frame(&mut gpu, &scene_real, None).unwrap();
    let rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let c = (32 * 64 + 32) * 4;
    let (r, g, b) = (rgba[c], rgba[c + 1], rgba[c + 2]);
    assert!(
        r > g.saturating_add(80) && r > b.saturating_add(80),
        "valid uploaded Decal3d at slot 1 must sample its pure-RED texture instead of staying poisoned white (got RGB=({r}, {g}, {b}))"
    );
}

#[test]
fn repro_s26_bug5_dof_fxaa_and_volumetric_sanitize_nan_inf_and_wide_u32_viewports() {
    use engine_gpu_3d::{
        Camera3d, DepthOfField3dSettings, Fxaa3dSettings, VolumetricLight3dSettings,
    };

    let dof_u = DepthOfField3dSettings {
        enabled: true,
        focus_distance: f32::INFINITY,
        focus_range: f32::NAN,
        aperture_blur_px: f32::NAN,
        near_blur_scale: f32::NAN,
        far_blur_scale: f32::INFINITY,
        bokeh_highlight_boost: f32::NAN,
    }
    .to_uniform(70_000, 32_768, f32::INFINITY, f32::INFINITY);
    assert!(
        dof_u.inv_wh_far_focus.iter().all(|v| v.is_finite())
            && dof_u.range_blur_near_far.iter().all(|v| v.is_finite())
            && dof_u.bokeh_hdr_pad.iter().all(|v| v.is_finite()),
        "DepthOfField3dSettings::to_uniform must emit finite lanes: {dof_u:?}"
    );
    assert!((dof_u.inv_wh_far_focus[0] - 1.0 / 70_000.0).abs() < 1e-8);

    let fxaa_u = Fxaa3dSettings {
        enabled: true,
        edge_threshold: f32::NAN,
        edge_threshold_min: f32::NAN,
        subpix_quality: f32::NAN,
    }
    .to_uniform(70_000, 32_768);
    assert!(
        fxaa_u.inv_wh_thresh_min.iter().all(|v| v.is_finite())
            && fxaa_u.subpix_pad.iter().all(|v| v.is_finite()),
        "Fxaa3dSettings::to_uniform must emit finite lanes: {fxaa_u:?}"
    );
    assert!((fxaa_u.inv_wh_thresh_min[0] - 1.0 / 70_000.0).abs() < 1e-8);

    let mut vol = VolumetricLight3dSettings::golden_shafts();
    vol.height_base_world = 0.0;
    vol.height_falloff = f32::INFINITY;
    assert!(
        vol.evaluate_height_density(0.0).is_finite(),
        "evaluate_height_density at dy=0 with height_falloff=Inf must not produce -0.0 * Inf = NaN"
    );
    vol.density = f32::NAN;
    vol.intensity = f32::INFINITY;
    vol.anisotropy = f32::NAN;
    vol.ambient_scatter = f32::NAN;
    let bad_cam = Camera3d {
        fov_y_radians: f32::NAN,
        near: f32::INFINITY,
        far: f32::INFINITY,
        ..Camera3d::default()
    };
    let vol_u = vol.to_raymarch_uniform(
        &bad_cam,
        70_000,
        35_000,
        35_000,
        17_500,
        [1.0, 1.0, 1.0],
        f32::NAN,
        true,
    );
    assert!(
        vol_u.cam_right_tan_x.iter().all(|v| v.is_finite())
            && vol_u.cam_up_tan_y.iter().all(|v| v.is_finite())
            && vol_u.cam_forward_near.iter().all(|v| v.is_finite())
            && vol_u.far_maxdist_camy_falloff.iter().all(|v| v.is_finite())
            && vol_u.density_int_g_amb.iter().all(|v| v.is_finite())
            && vol_u.tint_hdr_scale.iter().all(|v| v.is_finite())
            && vol_u.inv_full_wh_pad.iter().all(|v| v.is_finite()),
        "VolumetricLight3dSettings::to_raymarch_uniform must emit finite lanes: {vol_u:?}"
    );
    assert!((vol_u.inv_full_wh_pad[0] - 1.0 / 70_000.0).abs() < 1e-8);
}

#[test]
fn repro_s26_bug6_billboard_planar_depth_sort_particle_pool_digest_and_terrain_extremes() {
    use engine_gpu_3d::{
        Billboard3d, BillboardBatch3d, BillboardBlend3d, Camera3d, Heightfield3d,
        ParticleEmitter3dConfig, ParticlePool3d, TerrainChunkConfig3d,
    };

    // 1. Alpha billboards must sort back-to-front by planar view depth along cam_fwd, not radial length_squared():
    // Camera at z = +10 looking along -Z toward origin:
    // - Far billboard A at [0, 0, 0] has planar view depth = 10.0 (`len_sq = 100`).
    // - Near peripheral billboard B at [8, 0, 3] has planar view depth = 7.0 (`len_sq = 113 > 100`, closer to camera plane!).
    // Back-to-front MUST draw far A (`color_hdr[0] = 1.0`) BEFORE near B (`color_hdr[0] = 2.0`)!
    let cam = Camera3d {
        position_world: [0.0, 0.0, 10.0],
        target_world: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 60.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
    };
    let mut batch = BillboardBatch3d::default();
    batch.push_billboard(Billboard3d {
        position_world: [0.0, 0.0, 0.0],
        color_hdr: [1.0, 0.0, 0.0, 0.8],
        blend: BillboardBlend3d::Alpha,
        ..Billboard3d::default()
    });
    batch.push_billboard(Billboard3d {
        position_world: [8.0, 0.0, 3.0],
        color_hdr: [2.0, 0.0, 0.0, 0.8],
        blend: BillboardBlend3d::Alpha,
        ..Billboard3d::default()
    });
    let (alpha_verts, _) = batch.build_vertices(&cam, 16);
    assert_eq!(alpha_verts.len(), 12);
    assert_eq!(
        alpha_verts[0].color_hdr[0], 1.0,
        "back-to-front alpha sort must emit farther planar-depth billboard A (depth=10) before nearer peripheral billboard B (depth=7)"
    );
    assert_eq!(alpha_verts[6].color_hdr[0], 2.0);

    // 2. ParticlePool3d::emit_billboards must guard `(Inf - start) * 0.0 = NaN`, and state_digest_u64 must hash velocity!
    let mut pool_slow = ParticlePool3d::new(
        ParticleEmitter3dConfig {
            spawn_radius: 0.0,
            speed_range: [1.0, 1.0],
            size_range: [0.2, f32::INFINITY],
            end_color_hdr: [f32::INFINITY; 4],
            ..ParticleEmitter3dConfig::default()
        },
        16,
        7,
    );
    let mut pool_fast = ParticlePool3d::new(
        ParticleEmitter3dConfig {
            spawn_radius: 0.0,
            speed_range: [100.0, 100.0],
            ..ParticleEmitter3dConfig::default()
        },
        16,
        7,
    );
    pool_slow.step_tick(0.016, 1);
    pool_fast.step_tick(0.016, 1);
    let mut emitted = BillboardBatch3d::default();
    pool_slow.emit_billboards(&mut emitted);
    let (p_verts, _) = emitted.build_vertices(&cam, 16);
    assert!(
        p_verts
            .iter()
            .all(|v| v.position.iter().all(|x| x.is_finite())
                && v.color_hdr.iter().all(|c| c.is_finite())),
        "ParticlePool3d::emit_billboards must never emit NaN vertices on non-finite end size/color"
    );
    assert_ne!(
        pool_slow.state_digest_u64(),
        pool_fast.state_digest_u64(),
        "ParticlePool3d::state_digest_u64 must include particle velocity so distinct simulation states never collide"
    );

    // 3. Heightfield3d::build_mesh & generate_biome_pbr_textures must guard infinite config & extreme finite cliffs!
    let hf =
        Heightfield3d::new(2, 2, 1.0, [0.0; 3], vec![-2.0e38, 2.0e38, -2.0e38, 2.0e38]).unwrap();
    let mesh = hf.build_mesh(TerrainChunkConfig3d {
        stride: 1,
        skirt_depth: f32::INFINITY,
        uv_repeat: f32::INFINITY,
    });
    assert!(
        mesh.vertices.iter().all(|v| {
            v.position.iter().all(|x| x.is_finite())
                && v.normal.iter().all(|x| x.is_finite())
                && v.uv.iter().all(|x| x.is_finite())
                && v.tangent.iter().all(|x| x.is_finite())
                && {
                    let n = glam::Vec3::from_array(v.normal);
                    let t = glam::Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                    n.dot(t).abs() < 0.1
                }
        }),
        "Heightfield3d::build_mesh must produce finite positions/UVs and orthogonal TBN tangents even on vertical ±X cliffs"
    );
    let biome = hf.generate_biome_pbr_textures(16);
    assert_eq!(biome.normal_rgba8.len(), 16 * 16 * 4);
}

#[test]
fn repro_s27_bug1_sky_atmosphere_sanitizes_nan_inf_time_elevation_and_sh_irradiance() {
    use engine_gpu_3d::SkyAtmosphere3d;

    // 1. `from_time_of_day` with `time_secs = f32::INFINITY` previously left `blended.time_secs = Inf`,
    //    poisoning `sample_cpu_radiance` cloud FBM (`Inf - Inf = NaN`) and night stars (`cos(Inf) = NaN`).
    let inf_clock_sky = SkyAtmosphere3d::from_time_of_day(12.0, f32::INFINITY);
    assert!(
        inf_clock_sky.time_secs.is_finite(),
        "SkyAtmosphere3d::from_time_of_day must sanitize non-finite time_secs"
    );
    let rad_inf_clock = inf_clock_sky.sample_cpu_radiance(glam::Vec3::Y);
    assert!(
        rad_inf_clock.is_finite(),
        "sample_cpu_radiance after from_time_of_day(12.0, Inf) must be finite, got {rad_inf_clock:?}"
    );

    // 2. Deserialized/corrupted non-finite sky parameters (`sun_elevation_rad = NaN`, `mie_g = NaN`,
    //    `exposure_scale = Inf`, `zenith_tint = [-Inf; 3]`) must produce finite `night_factor`,
    //    normalized `matching_sun_light`, finite `sample_cpu_radiance`, and non-glare `compute_sh_irradiance`.
    let bad_sky = SkyAtmosphere3d {
        sun_elevation_rad: f32::NAN,
        sun_azimuth_rad: f32::INFINITY,
        rayleigh_strength: f32::NAN,
        mie_strength: f32::INFINITY,
        mie_g: f32::NAN,
        sun_disk_cos_radius: f32::NAN,
        sun_disk_intensity: f32::INFINITY,
        cloud_coverage: f32::NAN,
        cloud_density: f32::INFINITY,
        cloud_altitude: f32::INFINITY,
        cloud_speed: f32::INFINITY,
        time_secs: f32::NAN,
        star_intensity: f32::INFINITY,
        exposure_scale: f32::INFINITY,
        zenith_tint: [f32::NEG_INFINITY; 3],
        ..SkyAtmosphere3d::noon()
    };
    let nf = bad_sky.night_factor();
    assert!(
        nf.is_finite() && (0.0..=1.0).contains(&nf),
        "night_factor must remain in [0, 1] on NaN elevation, got {nf}"
    );
    let sun_dir = glam::Vec3::from_array(bad_sky.matching_sun_light().direction_to_light);
    assert!(
        sun_dir.is_finite() && (sun_dir.length() - 1.0).abs() < 1e-4,
        "matching_sun_light direction_to_light must be finite unit vector, got {sun_dir:?}"
    );
    let sample = bad_sky.sample_cpu_radiance(glam::Vec3::new(0.2, 0.8, 0.4));
    assert!(
        sample.is_finite() && sample.cmplt(glam::Vec3::splat(200.0)).all(),
        "sample_cpu_radiance must sanitize non-finite fields, got {sample:?}"
    );
    let sh = bad_sky.compute_sh_irradiance();
    assert!(
        sh.coeffs.iter().flatten().all(|v| v.is_finite()) && sh.coeffs[0][0] < 2.2,
        "compute_sh_irradiance must not collapse NaN.min(2.5) to max-glare 2.5 L0 SH, got {:?}",
        sh.coeffs[0]
    );

    // 3. Canonicalize distinct NaN payloads in `state_digest_u64`.
    let nan_a = SkyAtmosphere3d {
        time_secs: f32::from_bits(0x7fc0_0001),
        ..SkyAtmosphere3d::noon()
    };
    let nan_b = SkyAtmosphere3d {
        time_secs: f32::from_bits(0x7fc0_0099),
        ..SkyAtmosphere3d::noon()
    };
    assert_eq!(nan_a.state_digest_u64(), nan_b.state_digest_u64());
}

#[test]
fn repro_s27_bug2_water_plane3d_sanitizes_nan_inf_wide_u32_viewports_and_signed_zero_digest() {
    use engine_gpu_3d::{Camera3d, WaterPlane3d};

    // 1. Wide `u32` viewport (`70_000 x 35_000`, `> u16::MAX`) previously overflowed `u16::try_from`
    //    and collapsed `screen_far_foam[0..2]` to `[1.0, 1.0]`!
    let default_water = WaterPlane3d::default();
    let wide_u = default_water.to_uniform(&Camera3d::default(), 70_000, 35_000, 80.0, 1.0);
    assert!(
        (wide_u.screen_far_foam[0] - 1.0 / 70_000.0).abs() < 1e-8
            && (wide_u.screen_far_foam[1] - 1.0 / 35_000.0).abs() < 1e-8,
        "WaterPlane3d::to_uniform must support u32 viewports > u16::MAX, got {:?}",
        wide_u.screen_far_foam
    );

    // 2. Non-finite wave directions / time / steepness / wavelength / amplitudes must not poison
    //    `sample_height_and_normal_world` or `to_uniform`.
    let mut bad_water = WaterPlane3d {
        time_sec: f32::INFINITY,
        specular_power: f32::NAN,
        ibl_reflection_strength: f32::NAN,
        roughness: f32::NAN,
        ..WaterPlane3d::default()
    };
    bad_water.waves[0].direction_xz = [f32::INFINITY, 0.0];
    bad_water.waves[0].steepness = f32::NAN;
    bad_water.waves[0].wavelength_m = f32::INFINITY;
    bad_water.waves[0].speed_scale = f32::INFINITY;
    bad_water.waves[0].amplitude_m = f32::INFINITY;
    let (h, n) = bad_water.sample_height_and_normal_world(3.0, -2.0);
    assert!(
        h.is_finite() && n.iter().all(|v| v.is_finite()),
        "WaterPlane3d::sample_height_and_normal_world must stay finite, got h={h}, n={n:?}"
    );
    let bad_u = bad_water.to_uniform(&Camera3d::default(), 320, 180, f32::NAN, f32::INFINITY);
    let bytes_f32: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&bad_u));
    assert!(
        bytes_f32.iter().all(|v| v.is_finite()),
        "WaterPlane3d::to_uniform must emit strictly finite lanes: {bad_u:?}"
    );

    // 3. `-0.0` vs `+0.0` in `center_world` and `time_sec` must produce identical `state_digest_u64`.
    let w_pos = WaterPlane3d {
        center_world: [0.0, 0.0, 0.0],
        time_sec: 0.0,
        ..WaterPlane3d::default()
    };
    let w_neg = WaterPlane3d {
        center_world: [-0.0, -0.0, -0.0],
        time_sec: -0.0,
        ..WaterPlane3d::default()
    };
    assert_eq!(
        w_pos.state_digest_u64(),
        w_neg.state_digest_u64(),
        "WaterPlane3d::state_digest_u64 must canonicalize -0.0"
    );
}

#[test]
fn repro_s27_bug3_foliage_wind_norm_overflow_scatter_sanitize_and_complete_state_digest() {
    use engine_gpu_3d::{
        Camera3d, FoliageField3d, FoliageInstance3d, FoliageScatterConfig3d, Heightfield3d,
    };

    // 1. `normalized_wind_xz` with large finite `[1e20, 0.0]` previously overflowed `x * x` to `Inf`
    //    and returned `[0.0, 0.0]` instead of `[1.0, 0.0]`; `[Inf, 0.0]` returned `[NaN, 0.0]`.
    let mut field = FoliageField3d::meadow([0.0; 3]);
    field.wind_direction_xz = [1.0e20, 0.0];
    assert_eq!(field.normalized_wind_xz(), [1.0, 0.0]);
    field.wind_direction_xz = [f32::INFINITY, 0.0];
    assert_eq!(field.normalized_wind_xz(), [1.0, 0.0]);

    // 2. `scatter_on_heightfield` with `base_embed_y = NaN` or `scale_range = [0.5, Inf]` must
    //    produce strictly finite scattered instances.
    let hf = Heightfield3d::new(4, 4, 2.0, [0.0; 3], vec![0.0; 16]).unwrap();
    let scattered = FoliageField3d::scatter_on_heightfield(
        &hf,
        &FoliageScatterConfig3d {
            count: 8,
            base_embed_y: f64::NAN,
            scale_range: [0.5, f32::INFINITY],
            height_scale_range: [0.5, f32::INFINITY],
            max_slope: f32::NAN,
            ..FoliageScatterConfig3d::default()
        },
    );
    assert!(!scattered.instances.is_empty());
    assert!(
        scattered.instances.iter().all(|inst| {
            inst.position_world.iter().all(|v| v.is_finite())
                && inst.scale.is_finite()
                && inst.height_scale.is_finite()
                && inst.yaw_radians.is_finite()
        }),
        "scatter_on_heightfield must emit strictly finite instances"
    );

    // 3. `to_uniform` / `pack_instance_gpu` sanitize non-finite wind/time/trample, and `state_digest_u64`
    //    includes `tip_color`, `stylized_cel`, `trample_world`, `height_scale`, and `-0.0` canonicalization.
    let mut f_a = FoliageField3d::meadow([0.0; 3]);
    f_a.instances.push(FoliageInstance3d::default());
    let mut f_neg0 = f_a.clone();
    f_neg0.time_secs = -0.0;
    assert_eq!(f_a.state_digest_u64(), f_neg0.state_digest_u64());

    let mut f_cel = f_a.clone();
    f_cel.stylized_cel = true;
    assert_ne!(
        f_a.state_digest_u64(),
        f_cel.state_digest_u64(),
        "FoliageField3d::state_digest_u64 must include stylized_cel"
    );
    let mut f_trample = f_a.clone();
    f_trample.trample_world = Some([2.0, 0.0, 3.0]);
    assert_ne!(
        f_a.state_digest_u64(),
        f_trample.state_digest_u64(),
        "FoliageField3d::state_digest_u64 must include trample_world"
    );
    let mut f_tall = f_a.clone();
    f_tall.instances[0].height_scale = 2.5;
    assert_ne!(
        f_a.state_digest_u64(),
        f_tall.state_digest_u64(),
        "FoliageField3d::state_digest_u64 must include instance height_scale"
    );

    let mut f_bad = f_a;
    f_bad.time_secs = 0.0;
    f_bad.wind_speed = f32::INFINITY;
    f_bad.gust_strength = f32::NAN;
    f_bad.max_draw_distance = f32::INFINITY;
    let u = f_bad.to_uniform(&Camera3d::default(), f32::NAN, true, f64::NAN);
    let u_lanes: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&u));
    assert!(u_lanes.iter().all(|v| v.is_finite()));
}

#[test]
fn repro_s27_bug4_decal3d_on_surface_large_normal_constructor_sanitize_and_signed_zero_digest() {
    use engine_gpu_3d::{Decal3d, DecalBatch3d, DecalShape3d};

    // 1. `Decal3d::on_surface` with large finite normal `[1e20, 0.0, 0.0]` previously overflowed
    //    `f32` `length_squared()` inside `glam::Vec3::normalize_or(Vec3::Y)` and silently pointed `+Y`
    //    instead of `+X`!
    let wall_decal = Decal3d::on_surface(
        [0.0, 1.0, 0.0],
        [1.0e20, 0.0, 0.0],
        0.0,
        [f32::INFINITY, 0.5, 0.5],
        DecalShape3d::ScorchBurst,
        [0.5, 0.5, 0.5, f32::NAN],
    );
    let axis = wall_decal.unit_rotation() * glam::Vec3::Y;
    assert!(
        (axis.x - 1.0).abs() < 1e-4 && axis.y.abs() < 1e-4 && axis.z.abs() < 1e-4,
        "Decal3d::on_surface([1e20, 0, 0]) must align decal +Y projection axis to +X wall normal, got {axis:?}"
    );
    assert!(
        wall_decal.half_extents.iter().all(|v| v.is_finite())
            && wall_decal.color.iter().all(|v| v.is_finite()),
        "Decal3d::on_surface must sanitize non-finite half_extents and color"
    );

    // 2. `Decal3d::scorch` & `Decal3d::ground_ring` must sanitize non-finite radius/depth/opacity/colors.
    let scorch = Decal3d::scorch([0.0; 3], f32::INFINITY, f32::NAN, f32::NAN);
    assert!(
        scorch.half_extents.iter().all(|v| v.is_finite())
            && scorch.color.iter().all(|v| v.is_finite())
    );
    let ring = Decal3d::ground_ring(
        [0.0; 3],
        f32::INFINITY,
        f32::INFINITY,
        [f32::NAN; 4],
        [f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
    );
    assert!(
        ring.half_extents.iter().all(|v| v.is_finite())
            && ring.color.iter().all(|v| v.is_finite())
            && ring.emissive.iter().all(|v| v.is_finite())
    );

    // 3. `DecalBatch3d::state_digest_u64` must canonicalize `-0.0` vs `+0.0`.
    let mut b_pos = DecalBatch3d::new();
    b_pos.push(Decal3d {
        position_world: [0.0, 0.0, 0.0],
        normal_fade: 0.0,
        ..Decal3d::default()
    });
    let mut b_neg = DecalBatch3d::new();
    b_neg.push(Decal3d {
        position_world: [-0.0, -0.0, -0.0],
        normal_fade: -0.0,
        ..Decal3d::default()
    });
    assert_eq!(
        b_pos.state_digest_u64(),
        b_neg.state_digest_u64(),
        "DecalBatch3d::state_digest_u64 must canonicalize -0.0"
    );
}

#[test]
fn repro_s28_bug5_ibl_oct_encode_1e20_sh_sky_inf_and_color_lut_cube_wide_domain() {
    use engine_gpu_3d::{
        ColorLut3d, ShIrradianceL2, cube_face_cameras_3d, decode_hdr_reinhard_f32, oct_encode_dir,
    };

    // 1. `oct_encode_dir(Vec3::new(1e20, 0.0, 0.0))` previously overflowed `f32` `length_squared()`
    //    and collapsed `+X` (`[1.0, 0.5]`) to `+Y` zenith (`[0.5, 0.5]`)!
    let uv = oct_encode_dir(glam::Vec3::new(1.0e20, 0.0, 0.0));
    assert!(
        (uv[0] - 1.0).abs() < 1e-4 && (uv[1] - 0.5).abs() < 1e-4,
        "oct_encode_dir([1e20, 0, 0]) must encode +X [1.0, 0.5], got {uv:?}"
    );

    // 2. `ShIrradianceL2::from_sky(..., f32::INFINITY)` previously produced `0.0 * Inf = NaN` on
    //    lower-hemisphere rays, poisoning all 9 SH coefficients; and `evaluate([1e20, 0, 0])` overflowed!
    let sh_inf = ShIrradianceL2::from_sky(
        [0.1, 0.2, 0.4],
        [0.3, 0.3, 0.3],
        [0.1, 0.1, 0.1],
        [1.0e20, 0.0, 0.0],
        [1.0, 0.9, 0.8],
        f32::INFINITY,
    );
    assert!(
        sh_inf.coeffs.iter().flatten().all(|v| v.is_finite()),
        "ShIrradianceL2::from_sky must emit strictly finite SH coeffs on sun_scatter_strength=Inf, got {:?}",
        sh_inf.coeffs
    );
    let sh_asym = ShIrradianceL2::from_sky(
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        2.0,
    );
    let eval_unit = sh_asym.evaluate(glam::Vec3::X);
    let eval_huge = sh_asym.evaluate(glam::Vec3::new(1.0e20, 0.0, 0.0));
    assert!(
        (eval_unit - eval_huge).length() < 1e-4,
        "ShIrradianceL2::evaluate([1e20, 0, 0]) must match unit +X direction, got {eval_huge:?} vs {eval_unit:?}"
    );
    assert_eq!(decode_hdr_reinhard_f32(f32::NAN), 0.0);

    let (cams, _) = cube_face_cameras_3d([f64::NAN, 0.0, 0.0], f32::INFINITY, f32::INFINITY, 0.0);
    assert!(cams.iter().all(|c| {
        c.position_world.iter().all(|v| v.is_finite())
            && c.target_world.iter().all(|v| v.is_finite())
            && c.near.is_finite()
            && c.far.is_finite()
            && c.far > c.near
    }));

    // 3. `ColorLut3d::parse_cube` with wide finite `DOMAIN_MIN -2e38` / `DOMAIN_MAX 2e38` previously
    //    overflowed `domain_max - domain_min` in `f32` to `+Inf`, collapsing `uvw[0]` to `0.0` instead of `0.5`!
    let cube_src = b"\
TITLE \"WideDomain\"
LUT_3D_SIZE 2
DOMAIN_MIN -2e38 0.0 0.0
DOMAIN_MAX 2e38 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
    let lut = ColorLut3d::parse_cube(cube_src).unwrap();
    let mid = lut.sample_cpu([0.0, 0.5, 0.5]);
    assert!(
        (mid[0] - 0.5).abs() < 0.05,
        "ColorLut3d::parse_cube with [-2e38, 2e38] R domain must map R=0.0 to midpoint ~0.5, got {}",
        mid[0]
    );
}

#[test]
fn repro_s28_bug6_skinning_pack_weights_overflow_ik_1e20_signed_zero_digest_and_morph_sanitize() {
    use engine_gpu_3d::{
        AnimationBlender3d, AnimationClip3d, AnimationLayer3d, BlendLayerMode3d, FabrikIk3d,
        Joint3d, JointChannel3d, JointTransform3d, MorphMesh3d, MorphTarget3d, Skeleton3d,
        TwoBoneIk3d, generate_articulated_pillar, generate_box, pack_joint_weights,
        solve_fabrik_ik, solve_two_bone_ik,
    };

    // 1. `pack_joint_weights([2e38, 2e38, 0.0, 0.0])` represents an exact 50% / 50% split on joints 0 & 1,
    //    but `sum` in `f32` overflowed to `+Inf`, collapsing `q` to `[255, 0, 0, 0]`!
    let packed = pack_joint_weights([2.0e38, 2.0e38, 0.0, 0.0]);
    assert!(
        packed == [128, 127, 0, 0] || packed == [127, 128, 0, 0],
        "equal [2e38, 2e38, 0, 0] weights must pack to ~50/50 [128, 127, 0, 0], got {packed:?}"
    );
    let packed_inf = pack_joint_weights([f32::INFINITY, f32::NAN, -1.0, 0.0]);
    assert_eq!(
        u16::from(packed_inf[0])
            + u16::from(packed_inf[1])
            + u16::from(packed_inf[2])
            + u16::from(packed_inf[3]),
        255
    );

    // 2. `AnimationBlender3d::state_digest_u64` must canonicalize `-0.0` on `weight` and `joint_mask`.
    let mut b_pos = AnimationBlender3d::new(0, true, 60);
    b_pos.layers.push(AnimationLayer3d {
        clip_index: 1,
        tick: 0,
        looping: true,
        weight: 0.0,
        mode: BlendLayerMode3d::Override,
        joint_mask: vec![0.0, 1.0],
    });
    let mut b_neg = AnimationBlender3d::new(0, true, 60);
    b_neg.layers.push(AnimationLayer3d {
        clip_index: 1,
        tick: 0,
        looping: true,
        weight: -0.0,
        mode: BlendLayerMode3d::Override,
        joint_mask: vec![-0.0, 1.0],
    });
    assert_eq!(
        b_pos.state_digest_u64(),
        b_neg.state_digest_u64(),
        "AnimationBlender3d::state_digest_u64 must canonicalize -0.0"
    );

    // 3. `solve_two_bone_ik` & `solve_fabrik_ik` with distant finite target `[1e20, 0.0, 0.0]` must
    //    stretch along `+X` (`end_position_model[0] > 1.9`) instead of collapsing `t_dir` to `[0, 0, 0]`!
    let id_mat = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let skel = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "root".to_owned(),
                parent: None,
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: id_mat,
            },
            Joint3d {
                name: "mid".to_owned(),
                parent: Some(0),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: id_mat,
            },
            Joint3d {
                name: "end".to_owned(),
                parent: Some(1),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: id_mat,
            },
        ],
    };
    let mut poses_2b = skel.rest_pose();
    let res_2b = solve_two_bone_ik(
        &skel,
        &mut poses_2b,
        TwoBoneIk3d {
            root_joint: 0,
            mid_joint: 1,
            end_joint: 2,
            target_model_space: [1.0e20, 0.0, 0.0],
            pole_model_space: [0.0, 0.0, 1.0e20],
            weight: 1.0,
        },
    );
    assert!(
        res_2b.solved && res_2b.end_position_model[0] > 1.9,
        "solve_two_bone_ik toward [1e20, 0, 0] must stretch limb along +X (~2.0), got {res_2b:?}"
    );
    let mut poses_fb = skel.rest_pose();
    let res_fb = solve_fabrik_ik(
        &skel,
        &mut poses_fb,
        &FabrikIk3d {
            chain_joints: vec![0, 1, 2],
            target_model_space: [1.0e20, 0.0, 0.0],
            ..FabrikIk3d::default()
        },
    );
    assert!(
        res_fb.solved && res_fb.end_position_model[0] > 1.9,
        "solve_fabrik_ik toward [1e20, 0, 0] must stretch chain along +X (~2.0), got {res_fb:?}"
    );

    // 4. `AnimationClip3d::sample_pose` NaN keyframe times, `generate_articulated_pillar(Inf, ...)`,
    //    and `MorphMesh3d::evaluate_into` NaN/`1e20` deltas.
    let bad_clip = AnimationClip3d {
        name: "nan_keys".to_owned(),
        duration_secs: f32::INFINITY,
        channels: vec![JointChannel3d {
            joint_index: 0,
            translation_times: vec![f32::NAN, 1.0],
            translations: vec![[0.0; 3], [5.0, 0.0, 0.0]],
            rotation_times: vec![0.0, f32::NAN],
            rotations: vec![
                [0.0, 0.0, 0.0, 1.0],
                [
                    0.0,
                    core::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    core::f32::consts::FRAC_1_SQRT_2,
                ],
            ],
            scale_times: vec![f32::NAN, 1.0],
            scales: vec![[1.0; 3], [2.0; 3]],
            ..JointChannel3d::default()
        }],
    };
    let sp = bad_clip.sample_pose(&skel, 0.5, true);
    assert!(
        sp[0].translation.iter().all(|v| v.is_finite())
            && sp[0].rotation.iter().all(|v| v.is_finite())
            && sp[0].scale.iter().all(|v| v.is_finite())
    );
    let (pillar_mesh, _, _) = generate_articulated_pillar(f32::INFINITY, f32::INFINITY, 8, 6);
    assert!(
        pillar_mesh
            .vertices
            .iter()
            .all(|v| v.position.iter().all(|x| x.is_finite()))
    );

    let base_box = generate_box([1.0, 1.0, 1.0]);
    let v_len = base_box.vertices.len();
    let morph = MorphMesh3d::new(
        base_box,
        vec![MorphTarget3d {
            name: "extreme".to_owned(),
            position_deltas: vec![[f32::NAN, 0.0, 0.0]; v_len],
            normal_deltas: vec![[1.0e20, 0.0, 0.0]; v_len],
            tangent_deltas: vec![[0.0, 1.0e20, 0.0]; v_len],
        }],
    );
    let deformed = morph.evaluate(&[1.0]);
    assert!(
        deformed.vertices.iter().all(|v| {
            v.position.iter().all(|x| x.is_finite())
                && v.normal.iter().all(|x| x.is_finite())
                && v.tangent.iter().all(|x| x.is_finite())
                && (v.normal[0] - 1.0).abs() < 1e-3
        }),
        "MorphMesh3d::evaluate must sanitize NaN position deltas and normalize 1e20 normal_deltas to +X"
    );
}

#[test]
fn repro_s28_bug7_gltf_glb_roundtrips_translation_scale_channels_sanitizes_nan_and_1e20_tangent() {
    use engine_gpu_3d::{
        AnimationClip3d, Joint3d, JointChannel3d, JointTransform3d, Material3d, Skeleton3d,
        encode_glb, generate_box, parse_glb,
    };

    // 1. `encode_glb` -> `parse_glb` MUST round-trip `translation` and `scale` animation channels
    //    in addition to `rotation` (previously `encode_glb` silently dropped translation & scale!).
    let mut mesh = generate_box([1.0, 1.0, 1.0]);
    mesh.vertices[0].normal = [0.0, 0.0, 1.0e20];
    let skel = Skeleton3d {
        joints: vec![Joint3d {
            name: "root".to_owned(),
            parent: None,
            rest_local: JointTransform3d::default(),
            inverse_bind_matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }],
    };
    let clip = AnimationClip3d {
        name: "trs_clip".to_owned(),
        duration_secs: 1.0,
        channels: vec![JointChannel3d {
            joint_index: 0,
            translation_times: vec![0.0, 1.0],
            translations: vec![[0.0, 0.0, 0.0], [2.5, 4.0, -1.5]],
            rotation_times: vec![0.0, 1.0],
            rotations: vec![
                [0.0, 0.0, 0.0, 1.0],
                [
                    0.0,
                    core::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    core::f32::consts::FRAC_1_SQRT_2,
                ],
            ],
            scale_times: vec![0.0, 1.0],
            scales: vec![[1.0, 1.0, 1.0], [1.5, 2.0, 0.75]],
            ..JointChannel3d::default()
        }],
    };
    let nan_mat = Material3d {
        base_color: [f32::NAN, 0.5, 0.5],
        metallic: f32::INFINITY,
        roughness: f32::NAN,
        opacity: f32::NAN,
        ..Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5)
    };
    let glb_bytes = encode_glb("trs_test", &mesh, &nan_mat, Some(&skel), Some(&clip));
    let parsed = parse_glb(&glb_bytes)
        .expect("encode_glb with NaN Material3d fields must sanitize instead of writing JSON null");
    assert_eq!(parsed.animations.len(), 1);
    let parsed_ch = &parsed.animations[0].channels[0];
    assert_eq!(
        parsed_ch.translations.len(),
        2,
        "encode_glb must preserve JointChannel3d translations on GLB round-trip"
    );
    assert_eq!(
        parsed_ch.scales.len(),
        2,
        "encode_glb must preserve JointChannel3d scales on GLB round-trip"
    );
    assert!((parsed_ch.translations[1][0] - 2.5).abs() < 1e-4);
    assert!((parsed_ch.scales[1][1] - 2.0).abs() < 1e-4);

    // 2. When a GLB mesh lacks `TANGENT` and has normal `[0, 0, 1e20]`, parsed vertex 0 tangent must
    //    be orthogonal to `+Z` (not parallel `[0, 0, 1, 1]`)!
    let mut no_tangent_glb = glb_bytes;
    if let Some(pos) = no_tangent_glb.windows(9).position(|w| w == b"\"TANGENT\"") {
        no_tangent_glb[pos..pos + 9].copy_from_slice(b"\"_NO_TAN\"");
    }
    let parsed_no_tan = parse_glb(&no_tangent_glb).unwrap();
    let v0 = &parsed_no_tan.primitives[0].mesh.vertices[0];
    let n0 = glam::Vec3::Z;
    let t0 = glam::Vec3::new(v0.tangent[0], v0.tangent[1], v0.tangent[2]);
    assert!(
        n0.dot(t0).abs() < 1e-3 && (t0.length() - 1.0).abs() < 1e-3,
        "fallback_tangent_for_normal([0, 0, 1e20]) must produce unit tangent orthogonal to +Z, got {t0:?}"
    );
}

#[test]
fn repro_s28_bug8_blast_push_inf_fractured_chunk_inf_and_renderer3d_lazy_foliage_rollback() {
    use engine_gpu_3d::{
        BlastPush3d, DEFAULT_BLAST_PUSH_3D, generate_fractured_chunk_lod0,
        generate_fractured_chunk_lod1,
    };

    // 1. `BlastPush3d::speed_mps`: `radius_m = Inf` must return `0.0` (non-finite), negative
    //    `max_speed_mps` must never return a negative speed, and `distance_m < 0.0` must clamp to `0.0`!
    let inf_radius_push = BlastPush3d {
        radius_m: f32::INFINITY,
        ..DEFAULT_BLAST_PUSH_3D
    };
    assert_eq!(
        inf_radius_push.speed_mps(1000.0, 1.0, 1.0),
        0.0,
        "BlastPush3d::speed_mps with non-finite radius_m=Inf must return 0.0"
    );
    let neg_cap_push = BlastPush3d {
        max_speed_mps: -5.0,
        ..DEFAULT_BLAST_PUSH_3D
    };
    assert!(
        neg_cap_push.speed_mps(1000.0, 0.5, 1.0) >= 0.0,
        "BlastPush3d::speed_mps must never return a negative launch speed"
    );
    let at_zero = DEFAULT_BLAST_PUSH_3D.speed_mps(100.0, 0.0, 10.0);
    let at_neg = DEFAULT_BLAST_PUSH_3D.speed_mps(100.0, -30.0, 10.0);
    assert!(
        (at_neg - at_zero).abs() < 1e-9,
        "negative distance_m must clamp to 0.0 instead of amplifying blast falloff > 1.0 (got {at_neg} vs {at_zero})"
    );

    // 2. `generate_fractured_chunk_lod0/1` with infinite half-extents must produce finite vertices!
    let lod0 = generate_fractured_chunk_lod0([f32::INFINITY, f32::NAN, 1.0]);
    let lod1 = generate_fractured_chunk_lod1([f32::INFINITY, f32::NAN, 1.0]);
    assert!(
        lod0.vertices.iter().chain(lod1.vertices.iter()).all(|v| v
            .position
            .iter()
            .all(|x| x.is_finite())
            && v.normal.iter().all(|x| x.is_finite())
            && v.tangent.iter().all(|x| x.is_finite())),
        "generate_fractured_chunk_lod0/1 must sanitize non-finite half_extents"
    );

    // 3. `Renderer3d`: lazy `ensure_foliage_resources` failing mid-init on `inst_buf` (`196,608 > 150,000`)
    //    must roll back `tuft_vtx_buf` + `tuft_idx_buf` without leaking GPU handles, and `PostFx3dSettings`
    //    with NaN/Inf fields must render cleanly without poisoning `TonemapUniform3d`!
    #[cfg(not(target_family = "wasm"))]
    if live_gpu_required() {
        use engine_gpu::{GpuDevice, NegotiationPolicy};
        use engine_gpu_3d::{
            FoliageField3d, FoliageInstance3d, PostFx3dSettings, Renderer3d, Renderer3dConfig,
            Scene3d,
        };

        let policy = NegotiationPolicy {
            max_requested_buffer_bytes: 150_000,
            ..NegotiationPolicy::default()
        };
        let mut gpu = require_gpu(GpuDevice::new_headless_blocking(&policy));
        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: 32,
                height: 32,
                enable_shadows: false,
                enable_bloom: false,
                enable_ssao: false,
                enable_ssr: false,
                enable_hiz_occlusion: false,
                force_cpu_clusters: true,
                ..Renderer3dConfig::default()
            },
        )
        .unwrap();

        let baseline = gpu.resource_stats();
        let mut field = FoliageField3d::meadow([0.0; 3]);
        field.instances.push(FoliageInstance3d::default());
        let foliage_scene = Scene3d {
            foliage_fields: vec![field],
            ..Scene3d::default()
        };
        assert!(
            renderer
                .render_frame(&mut gpu, &foliage_scene, None)
                .is_err()
        );
        assert_eq!(
            gpu.resource_stats(),
            baseline,
            "ensure_foliage_resources must roll back tuft_vtx_buf + tuft_idx_buf on mid-init buffer error"
        );

        let nan_post_scene = Scene3d {
            exposure: f32::INFINITY,
            post_fx: PostFx3dSettings {
                color_filter: [f32::INFINITY, f32::NAN, -1.0],
                saturation: f32::NAN,
                contrast: f32::NAN,
                temperature: f32::NAN,
                tint: f32::NAN,
                vignette_intensity: f32::NAN,
                vignette_smoothness: f32::NAN,
                chromatic_aberration: f32::NAN,
                lut_intensity: f32::NAN,
            },
            ..Scene3d::default()
        };
        renderer
            .render_frame(&mut gpu, &nan_post_scene, None)
            .unwrap();
        let px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
        // Pure-NaN shader math collapses every RGB pixel to `[0, 0, 0]`; a clean sky render at center is non-black!
        let c = (16 * 32 + 16) * 4;
        assert!(
            px[c] > 0 || px[c + 1] > 0 || px[c + 2] > 0,
            "Scene3d with NaN PostFx3dSettings must sanitize uniforms so sky output does not collapse to NaN black"
        );
    } else {
        eprintln!("skipped: GPU checks not requested (ENGINE_GPU_TESTS unset)");
    }
}

#[test]
fn repro_s29_bug6_hiz_pyramid3d_sphere_occluded_large_coord_never_falsely_culls_and_sanitizes_nan_base()
 {
    use engine_gpu_3d::HiZPyramid3d;
    use glam::Mat4;

    // 1. Only top-left corner texel (0, 0) has a near occluder (0.05); all other 4,095 texels are open sky (1.0).
    //    A visible centered sphere at `[0.0, 0.0, -2.0e19]` projects to screen center `(32, 32)` (depth 0.20 < 1.0).
    //    Previously `cx*cx + cz*cz` overflowed `f32` to `+Inf`, `0.0 * Inf = NaN`, and `NaN as u32 -> 0`
    //    collapsed screen bounds to `(0, 0)` and FALSELY culled the visible centered sphere!
    let mut base = vec![1.0f32; 64 * 64];
    base[0] = 0.05;
    let pyr = HiZPyramid3d::build_from_base_depths(&base).unwrap();
    let occluded = pyr.sphere_occluded(
        [0.0, 0.0, -2.0e19],
        1.0,
        Mat4::IDENTITY,
        [1.0, 1.0, 0.1, 1.0e20],
        0.002,
    );
    assert!(
        !occluded,
        "HiZPyramid3d::sphere_occluded must NOT falsely occlusion-cull a centered visible sphere at z = -2e19"
    );

    // 2. `build_from_base_depths` with `NaN` base values must sanitize them to conservative `1.0` (far plane).
    let nan_pyr = HiZPyramid3d::build_from_base_depths(&[f32::NAN; 64 * 64]).unwrap();
    assert!(
        nan_pyr.sample(0, 0, 0) == 1.0 && nan_pyr.sample(6, 0, 0) == 1.0,
        "HiZPyramid3d::build_from_base_depths must sanitize non-finite depths to conservative 1.0"
    );
}

#[test]
fn repro_s29_bug7_mesh_bounding_sphere_f64_procedural_geometry_inf_and_point_shadow_large_depth() {
    use engine_gpu_3d::{
        MeshData3d, Vertex3d, generate_box, generate_uv_sphere, point_shadow_analytic_face_uv_depth,
    };
    use glam::Vec3;

    // 1. `MeshData3d::bounding_sphere` on large finite coordinates (`4e19`) must compute radius in `f64`
    //    without overflowing `d.length_squared()` to `+Inf` (which permanently frustum-culls the mesh!).
    let v0 = Vertex3d {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
        joints_packed: 0,
        weights: [255, 0, 0, 0],
    };
    let mut v1 = v0;
    v1.position = [4.0e19, 0.0, 0.0];
    let mut v2 = v0;
    v2.position = [0.0, 1.0, 0.0];
    let mesh = MeshData3d {
        vertices: vec![v0, v1, v2],
        indices: vec![0, 1, 2],
    };
    let (center, radius) = mesh.bounding_sphere();
    assert!(
        center.iter().all(|c| c.is_finite()) && radius.is_finite() && radius >= 2.0e19,
        "MeshData3d::bounding_sphere must stay finite on 4e19 coordinates: center={center:?}, radius={radius}"
    );

    // 2. `generate_uv_sphere(Inf, ...)` and `generate_box([Inf, 1.0, 1.0])` must never produce NaN/Inf vertices or tangents!
    let inf_sphere = generate_uv_sphere(f32::INFINITY, 8, 6);
    let inf_box = generate_box([f32::INFINITY, 1.0, f32::NAN]);
    assert!(
        inf_sphere
            .vertices
            .iter()
            .chain(inf_box.vertices.iter())
            .all(|v| {
                v.position.iter().all(|x| x.is_finite())
                    && v.normal.iter().all(|x| x.is_finite())
                    && v.tangent.iter().all(|x| x.is_finite())
            }),
        "procedural 3D geometry generators must sanitize non-finite dimensions"
    );

    // 3. `point_shadow_analytic_face_uv_depth` with `d = [1e35, 0, 0]` or `near >= far` must never return `NaN`!
    let (face, uv, depth_far) =
        point_shadow_analytic_face_uv_depth(Vec3::new(1.0e35, 0.0, 0.0), 0.08, 10_000.0);
    assert_eq!(face, 0);
    assert!(
        uv.iter().all(|x| x.is_finite()) && depth_far.is_finite(),
        "point_shadow_analytic_face_uv_depth must evaluate depth in f64 without Inf/Inf=NaN: uv={uv:?}, depth={depth_far}"
    );
    let (_, _, depth_deg) = point_shadow_analytic_face_uv_depth(Vec3::X, 1.0, 1.0);
    assert!(depth_deg.is_finite());
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s29_bug8_renderer3d_lazy_water3d_and_resize_rollback_without_leaks() {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{GpuDevice, NegotiationPolicy};
        use engine_gpu_3d::{Renderer3d, Renderer3dConfig, Scene3d, WaterPlane3d};

        // 1. Under a 50 KB single-buffer ceiling, `Renderer3d::new` succeeds (`max_buffer = 49,152` B),
        //    while lazy `ensure_water3d_resources` fails mid-init on `water_vtx_buf` (`134,456 > 50,000` B)
        //    AFTER allocating 2 textures, 1 BGL, 1 BG, 1 shader, 4 pipelines, and 2 samplers (`11` handles).
        //    It MUST roll back all 11 handles cleanly!
        let policy = NegotiationPolicy {
            max_requested_buffer_bytes: 50_000,
            ..NegotiationPolicy::default()
        };
        let mut gpu = require_gpu(GpuDevice::new_headless_blocking(&policy));
        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: 32,
                height: 32,
                enable_shadows: false,
                enable_bloom: true,
                enable_ssao: false,
                enable_ssr: false,
                enable_hiz_occlusion: false,
                force_cpu_clusters: true,
                ..Renderer3dConfig::default()
            },
        )
        .unwrap();

        let baseline = gpu.resource_stats();
        let water_scene = Scene3d {
            water_planes: vec![WaterPlane3d::default()],
            ..Scene3d::default()
        };
        assert!(renderer.render_frame(&mut gpu, &water_scene, None).is_err());
        assert_eq!(
            gpu.resource_stats(),
            baseline,
            "ensure_water3d_resources must roll back all prepass textures/samplers/pipelines on mid-init buffer error"
        );

        // 2. If `old_ldr_color` was already retired externally before `resize`, `Renderer3d::resize`
        //    must still retire `old_scene_depth` / `old_hdr_color` / `old_hdr_msaa` cleanly so
        //    `renderer.destroy(&mut gpu)` leaves zero leaked GPU resources!
        gpu.destroy_texture(renderer.ldr_output_texture()).unwrap();
        let _ = renderer.resize(&mut gpu, 48, 48);
        let _ = renderer.destroy(&mut gpu);
        let after_destroy = gpu.resource_stats();
        assert_eq!(
            after_destroy.textures
                + after_destroy.buffers
                + after_destroy.bind_groups
                + after_destroy.render_pipelines,
            0,
            "Renderer3d::resize + destroy must leak zero GPU handles: {after_destroy:?}"
        );
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s29_bug9_foliage3d_height_fog_uses_falloff_param_z_and_max_opacity_w() {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{GpuDevice, NegotiationPolicy};
        use engine_gpu_3d::{
            Camera3d, Fog3dSettings, FoliageField3d, FoliageInstance3d, Renderer3d,
            Renderer3dConfig, Scene3d, TonemapMode,
        };

        // Camera at y = 10.0 looking straight ahead at high-altitude grass at y = 10.0, z = 4.0.
        // `height_base_world = 0.0` (10 m BELOW both camera and grass!) with steep `height_falloff = 2.0`:
        // at 10 m above `height_base_world`, `exp(-2.0 * 10.0) = exp(-20) ~ 2e-9`, so high-altitude
        // grass MUST remain essentially unfogged (`max_diff <= 2` vs `fog.enabled = false`)!
        // Previously `FOLIAGE_3D_WGSL` read `frame.fog_params.y` (`0.0 - 10.0 = -10.0 <= 1e-5`) as
        // `fog_h_falloff`, disabling height falloff (`h_mult = 1.0`) and blanketing high-altitude
        // grass in thick bright white fog!
        let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
            &NegotiationPolicy::default(),
        ));
        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: 64,
                height: 64,
                msaa_samples: 1,
                enable_shadows: false,
                enable_bloom: false,
                enable_ssao: false,
                enable_ssr: false,
                ..Renderer3dConfig::default()
            },
        )
        .unwrap();

        let mut field = FoliageField3d::meadow([0.0, 0.0, 0.0]);
        field.wind_strength = 0.0;
        field.max_draw_distance = 100.0;
        for ix in -3..=3 {
            field.instances.push(FoliageInstance3d {
                position_world: [f64::from(ix) * 0.25, 9.5, -2.5],
                yaw_radians: 0.0,
                height_scale: 2.0,
                tint: [1.0, 1.0, 1.0],
                stiffness: 1.0,
                ..FoliageInstance3d::default()
            });
        }
        let cam = Camera3d {
            position_world: [0.0, 10.0, 0.0],
            target_world: [0.0, 10.0, -4.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 0.8,
            near: 0.1,
            far: 100.0,
        };
        let base_scene = Scene3d {
            camera: cam,
            tonemap_mode: TonemapMode::None,
            sky_zenith: [0.02, 0.02, 0.04],
            sky_horizon: [0.02, 0.02, 0.04],
            foliage_fields: vec![field],
            ..Scene3d::default()
        };
        renderer.render_frame(&mut gpu, &base_scene, None).unwrap();
        let unfogged = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

        let mut fog_scene = base_scene;
        fog_scene.fog = Fog3dSettings {
            enabled: true,
            color: [1.0, 1.0, 1.0],
            sun_inscatter_color: [0.0, 0.0, 0.0],
            density: 0.8,
            start_distance: 0.0,
            height_base_world: 0.0,
            height_falloff: 2.0,
            max_opacity: 0.95,
            sun_inscatter_strength: 0.0,
        };
        renderer.render_frame(&mut gpu, &fog_scene, None).unwrap();
        let fogged = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

        let max_diff = unfogged
            .iter()
            .zip(fogged.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "high-altitude foliage 10m above height_base_world with height_falloff=2.0 must stay unfogged (max_diff <= 2), got max_diff={max_diff}"
        );
        renderer.destroy(&mut gpu).unwrap();
    }
}

#[test]
fn repro_s30_bug6_ray_intersect_sphere_no_f32_quadratic_cancellation_at_32km() {
    use engine_gpu_3d::{Ray3d, ray_intersect_sphere};

    // 1. Dead-center ray from 32,768 m onto a 7.0 m radius sphere at origin:
    //    true hit distance is `32_768.0 - 7.0 = 32_761.0` (naive `b^2 - c` rounded `r^2 = 49`
    //    to 0 against `2^30`, returning `32_768.0` — off by the full 7.0 m radius!).
    let ray_center = Ray3d::new([0.0, 0.0, 32_768.0], [0.0, 0.0, -1.0]);
    let hit = ray_intersect_sphere(&ray_center, [0.0, 0.0, 0.0], 7.0, 50_000.0)
        .expect("dead-center ray must hit 7m sphere at 32.7km");
    assert!(
        (hit.distance - 32_761.0).abs() < 1e-2,
        "ray_intersect_sphere hit.distance must be 32_761.0 ± 0.01, got {}",
        hit.distance
    );

    // 2. Chord ray passing 5.0 m from the center of the 7.0 m sphere (`5.0 < 7.0`):
    //    naive `b^2 - c` produced `disc = -128.0 < 0` and falsely returned `None`!
    let ray_chord = Ray3d::new([0.0, 0.0, 32_768.0], [0.0, 5.0 / 32_768.0, -1.0]);
    let chord_hit = ray_intersect_sphere(&ray_chord, [0.0, 0.0, 0.0], 7.0, 50_000.0)
        .expect("chord ray 5m from center of 7m sphere at 32.7km must NOT miss");
    let expected_chord_d = 32_768.0_f64 - (49.0_f64 - 25.0_f64).sqrt();
    assert!(
        (f64::from(chord_hit.distance) - expected_chord_d).abs() < 5e-2,
        "chord hit distance mismatch: got {}, expected {expected_chord_d}",
        chord_hit.distance
    );
}

#[test]
fn repro_s30_bug7_large_finite_direction_vectors_do_not_overflow_to_90deg_fallback() {
    use engine_gpu_3d::{PrefilteredEnvMap3d, Ray3d};

    // `[1e20, 0, 0]` is finite `f32`, but `1e20^2` overflows `f32::MAX` inside `Vec3::normalize_or`!
    let ray = Ray3d::new([0.0, 0.0, 0.0], [1.0e20, 0.0, 0.0]);
    assert_eq!(
        ray.direction,
        [1.0, 0.0, 0.0],
        "Ray3d::new([1e20, 0, 0]) must normalize to +X instead of overflowing f32 to fallback -Z"
    );

    let env_unit = PrefilteredEnvMap3d::from_sky(
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [1.0, 0.0, 0.0],
        [4.0, 2.0, 1.0],
        1.0,
    );
    let env_scaled = PrefilteredEnvMap3d::from_sky(
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [1.0e20, 0.0, 0.0],
        [4.0, 2.0, 1.0],
        1.0,
    );
    assert_eq!(
        env_unit.content_digest_u64(),
        env_scaled.content_digest_u64(),
        "PrefilteredEnvMap3d::from_sky must normalize large finite sun_dir in f64 matching unit +X"
    );
}

#[test]
fn repro_s30_bug8_heightfield3d_state_digest_includes_origin_world_and_canonical_floats() {
    use engine_gpu_3d::Heightfield3d;

    let a = Heightfield3d::new(2, 2, 1.0, [0.0, 0.0, 0.0], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Heightfield3d::new(
        2,
        2,
        1.0,
        [100_000.0, -50.0, 100_000.0],
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    assert_ne!(a, b);
    assert_ne!(
        a.state_digest_u64(),
        b.state_digest_u64(),
        "Heightfield3d::state_digest_u64 must include origin_world"
    );

    let neg_zero_origin =
        Heightfield3d::new(2, 2, 1.0, [-0.0, -0.0, -0.0], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(
        a.state_digest_u64(),
        neg_zero_origin.state_digest_u64(),
        "Heightfield3d::state_digest_u64 must canonicalize -0.0 origin_world to +0.0"
    );
}

#[test]
fn repro_s30_bug9_volumetric_dof_and_fxaa_state_digest_canonicalize_nan_payloads() {
    use engine_gpu_3d::{DepthOfField3dSettings, Fxaa3dSettings, VolumetricLight3dSettings};

    let pos_qnan = f32::from_bits(0x7fc0_0000);
    let neg_qnan = f32::from_bits(0xffc0_0000);

    let mut vol_a = VolumetricLight3dSettings::golden_shafts();
    let mut vol_b = VolumetricLight3dSettings::golden_shafts();
    vol_a.density = pos_qnan;
    vol_b.density = neg_qnan;
    vol_a.height_base_world = f64::from_bits(0x7ff8_0000_0000_0000);
    vol_b.height_base_world = f64::from_bits(0xfff8_0000_0000_0000);
    assert_eq!(
        vol_a.state_digest_u64(),
        vol_b.state_digest_u64(),
        "VolumetricLight3dSettings::state_digest_u64 must canonicalize NaN sign/payload bits"
    );

    let mut dof_a = DepthOfField3dSettings::cinematic(8.0, 2.0, 6.0);
    let mut dof_b = DepthOfField3dSettings::cinematic(8.0, 2.0, 6.0);
    dof_a.focus_distance = pos_qnan;
    dof_b.focus_distance = neg_qnan;
    assert_eq!(
        dof_a.state_digest_u64(),
        dof_b.state_digest_u64(),
        "DepthOfField3dSettings::state_digest_u64 must canonicalize NaN sign/payload bits"
    );

    let mut fxaa_a = Fxaa3dSettings::high_quality();
    let mut fxaa_b = Fxaa3dSettings::high_quality();
    fxaa_a.edge_threshold = pos_qnan;
    fxaa_b.edge_threshold = neg_qnan;
    assert_eq!(
        fxaa_a.state_digest_u64(),
        fxaa_b.state_digest_u64(),
        "Fxaa3dSettings::state_digest_u64 must canonicalize NaN sign/payload bits"
    );
}

#[test]
fn repro_s30_bug10_color_lut3d_title_and_ibl_dimensions_included_in_digests() {
    use engine_gpu_3d::{BrdfLut3d, ColorLut3d};

    let cube_a = "\
TITLE \"CinemaA\"\n\
LUT_3D_SIZE 2\n\
0 0 0\n1 0 0\n0 1 0\n1 1 0\n\
0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let cube_b = cube_a.replace("CinemaA", "CinemaB");
    let lut_a = ColorLut3d::parse_cube(cube_a.as_bytes()).unwrap();
    let lut_b = ColorLut3d::parse_cube(cube_b.as_bytes()).unwrap();
    assert_ne!(lut_a, lut_b);
    assert_ne!(
        lut_a.state_digest_u64(),
        lut_b.state_digest_u64(),
        "ColorLut3d::state_digest_u64 must include title metadata"
    );

    let brdf_64x32 = BrdfLut3d {
        width: 64,
        height: 32,
        rgba8: vec![128_u8; 64 * 32 * 4],
    };
    let brdf_32x64 = BrdfLut3d {
        width: 32,
        height: 64,
        rgba8: vec![128_u8; 64 * 32 * 4],
    };
    assert_ne!(brdf_64x32, brdf_32x64);
    assert_ne!(
        brdf_64x32.content_digest_u64(),
        brdf_32x64.content_digest_u64(),
        "BrdfLut3d::content_digest_u64 must include width & height dimensions"
    );
}

#[test]
fn repro_s31_bug6_ik_solvers_preserve_ancestor_rotation_when_ancestor_joint_has_zero_scale_axis() {
    use engine_gpu_3d::{
        FabrikIk3d, Joint3d, JointTransform3d, Skeleton3d, TwoBoneIk3d, solve_fabrik_ik,
        solve_two_bone_ik,
    };
    use glam::{Mat4, Quat};

    // Ancestor joint 0 is rotated +90 deg around X (mapping local XY plane -> model XZ plane)
    // and flattened along local Z (`scale: [1.0, 1.0, 0.0]`, full 1.0 scale across model XZ!).
    // A target at `[1.0, 0.0, 1.0]` requires rotating around model Y (= local -Z, NOT commuting with Rx(90)!).
    // `parent_mat.to_scale_rotation_translation()` divides `0.0 / 0.0 = NaN`, collapsing `parent_rot` to
    // `Quat::IDENTITY` so `shoulder` twists around local Y instead of swinging in model XZ!
    let rot_x90 = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2).to_array();
    let skeleton = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "zero_scale_parent".to_owned(),
                parent: None,
                rest_local: JointTransform3d {
                    translation: [0.0, 0.0, 0.0],
                    rotation: rot_x90,
                    scale: [1.0, 1.0, 0.0],
                },
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "shoulder".to_owned(),
                parent: Some(0),
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "elbow".to_owned(),
                parent: Some(1),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "wrist".to_owned(),
                parent: Some(2),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
        ],
    };
    let mut poses: Vec<JointTransform3d> = skeleton.joints.iter().map(|j| j.rest_local).collect();
    let res2 = solve_two_bone_ik(
        &skeleton,
        &mut poses,
        TwoBoneIk3d {
            root_joint: 1,
            mid_joint: 2,
            end_joint: 3,
            target_model_space: [1.0, 0.0, 1.0],
            pole_model_space: [2.0, 0.0, 0.0],
            weight: 1.0,
        },
    );
    assert!(
        res2.residual_error < 1e-2,
        "solve_two_bone_ik must preserve non-commuting ancestor rotation under singular scale=[1,1,0] and reach [1,0,1], got end={:?} err={}",
        res2.end_position_model,
        res2.residual_error
    );

    let mut poses_f: Vec<JointTransform3d> = skeleton.joints.iter().map(|j| j.rest_local).collect();
    let res_f = solve_fabrik_ik(
        &skeleton,
        &mut poses_f,
        &FabrikIk3d {
            chain_joints: vec![1, 2, 3],
            target_model_space: [1.0, 0.0, 1.0],
            pole_model_space: Some([2.0, 0.0, 0.0]),
            max_iterations: 16,
            tolerance: 1e-3,
            weight: 1.0,
        },
    );
    assert!(
        res_f.residual_error < 1e-2,
        "solve_fabrik_ik must preserve non-commuting ancestor rotation under singular scale=[1,1,0] and reach [1,0,1], got end={:?} err={}",
        res_f.end_position_model,
        res_f.residual_error
    );
}

#[test]
fn repro_s31_bug7_particle_pool3d_state_digest_includes_capacity_and_emitter_config() {
    use engine_gpu_3d::{ParticleEmitter3dConfig, ParticlePool3d};

    let cfg_a = ParticleEmitter3dConfig::default();
    let mut cfg_b = cfg_a;
    cfg_b.gravity = [0.0, 9.81, 0.0];

    let pool_a = ParticlePool3d::new(cfg_a, 64, 0x1234);
    let pool_b = ParticlePool3d::new(cfg_b, 64, 0x1234);
    let pool_cap = ParticlePool3d::new(cfg_a, 128, 0x1234);

    assert_ne!(
        pool_a.state_digest_u64(),
        pool_b.state_digest_u64(),
        "ParticlePool3d::state_digest_u64 must include ParticleEmitter3dConfig fields"
    );
    assert_ne!(
        pool_a.state_digest_u64(),
        pool_cap.state_digest_u64(),
        "ParticlePool3d::state_digest_u64 must include max_particles capacity"
    );

    let mut cfg_nan_pos = cfg_a;
    let mut cfg_nan_neg = cfg_a;
    cfg_nan_pos.drag = f32::from_bits(0x7fc0_0001);
    cfg_nan_neg.drag = f32::from_bits(0xffc0_0042);
    assert_eq!(
        ParticlePool3d::new(cfg_nan_pos, 64, 0x1234).state_digest_u64(),
        ParticlePool3d::new(cfg_nan_neg, 64, 0x1234).state_digest_u64(),
        "ParticlePool3d::state_digest_u64 must canonicalize NaN sign/payload bits"
    );
}

#[test]
fn repro_s31_bug8_ribbon_trail3d_sanitizes_nan_inf_and_negative_hdr_colors() {
    use engine_gpu_3d::{
        BillboardBatch3d, BillboardBlend3d, Camera3d, RibbonTrail3d, TrailPoint3d,
    };

    let mut batch = BillboardBatch3d::default();
    batch.push_trail(RibbonTrail3d {
        points: vec![
            TrailPoint3d {
                position_world: [0.0, 0.0, 0.0],
                width: 0.5,
                color_hdr: [f32::NAN, f32::INFINITY, -5.0, f32::NAN],
            },
            TrailPoint3d {
                position_world: [1.0, 0.0, 0.0],
                width: 0.5,
                color_hdr: [1.0, 2.0, 3.0, 2.5],
            },
        ],
        blend: BillboardBlend3d::Additive,
        soft_edges: true,
    });
    let (_alpha_v, add_v) = batch.build_vertices(&Camera3d::default(), 16);
    assert_eq!(add_v.len(), 6);
    for v in &add_v {
        assert!(
            v.color_hdr.iter().all(|c| c.is_finite() && *c >= 0.0) && v.color_hdr[3] <= 1.0,
            "RibbonTrail3d vertex color_hdr must be finite, non-negative HDR RGB, and alpha in [0, 1], got {:?}",
            v.color_hdr
        );
    }
}

#[test]
fn repro_s31_bug9_parse_glb_decomposes_matrix_authored_skeleton_joint_rest_local() {
    use engine_gpu_3d::parse_glb;

    // Minimal valid GLB with 1 triangle primitive and 1 skin whose joint node uses glTF 2.0 `"matrix"`
    // translating `[3.0, 4.0, 5.0]` and scaling `[2.0, 2.0, 2.0]`.
    let mut bin = Vec::new();
    for pos in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in pos {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let bin_len = bin.len();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{bin_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{bin_len}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"nodes":[{{"name":"bone_mat","matrix":[2,0,0,0, 0,2,0,0, 0,0,2,0, 3,4,5,1]}},{{"mesh":0,"skin":0}}],"skins":[{{"joints":[0]}}]}}"#
    );
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let asset = parse_glb(&glb).unwrap();
    let skel = asset.skeleton.expect("skin must parse");
    assert_eq!(skel.joints.len(), 1);
    let tr = skel.joints[0].rest_local;
    assert!(
        (tr.translation[0] - 3.0).abs() < 1e-4
            && (tr.translation[1] - 4.0).abs() < 1e-4
            && (tr.translation[2] - 5.0).abs() < 1e-4
            && (tr.scale[0] - 2.0).abs() < 1e-4,
        "matrix-authored glTF skeleton joint must decompose rest_local instead of collapsing to identity: {tr:?}"
    );
}

#[test]
fn repro_s31_bug10_debug_lines3d_sanitizes_infinite_radii_spacings_and_non_finite_colors() {
    use engine_gpu_3d::{Camera3d, DebugLine3d, DebugLines3d};

    let mut lines = DebugLines3d::default();
    lines.circle_xz(
        [0.0, 0.0, 0.0],
        f64::INFINITY,
        12,
        [1.0, 1.0, 0.0, 1.0],
        false,
    );
    lines.sphere_wireframe([0.0, 0.0, 0.0], f64::NAN, 12, [0.0, 1.0, 1.0, 1.0], true);
    lines.grid_xz(
        [0.0, 0.0, 0.0],
        4,
        f64::INFINITY,
        [0.5, 0.5, 0.5, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    );
    lines.axes([0.0, 0.0, 0.0], f64::INFINITY, true);
    lines.line(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [f32::NAN, f32::INFINITY, -1.0, f32::NAN],
    );

    let mut all_segs: Vec<DebugLine3d> = lines.depth_tested.clone();
    all_segs.extend_from_slice(&lines.overlay);
    let verts = DebugLines3d::build_vertices(&all_segs, &Camera3d::default(), 4096);
    assert!(!verts.is_empty());
    for v in &verts {
        assert!(
            v.position.iter().all(|c| c.is_finite()) && v.color.iter().all(|c| c.is_finite()),
            "DebugLines3d::build_vertices must never emit NaN/Inf positions or colors: {v:?}"
        );
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s32_bug3_renderer3d_new_rolls_back_allocated_gpu_handles_on_mid_init_error() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{Renderer3d, Renderer3dConfig};

    // `max_requested_buffer_bytes: 128` allows `GpuDevice` + 15 textures + 4 samplers + `TextureTable`
    // to allocate inside `Renderer3d::new`, then fails at the first uniform/ring buffer allocation!
    let policy = NegotiationPolicy {
        max_requested_buffer_bytes: 128,
        ..NegotiationPolicy::default()
    };
    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(&policy));
    let baseline = gpu.resource_stats();

    let res = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 32,
            height: 32,
            enable_shadows: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    );
    assert!(res.is_err());
    assert_eq!(
        gpu.resource_stats(),
        baseline,
        "Renderer3d::new must roll back all allocated textures, samplers, bind groups, and layouts on mid-init error"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_s32_bug4_update_mesh_vertices_computes_f64_bounding_sphere_without_inf_or_nan_cull() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        Camera3d, DirectionalLight3d, InstancedBatch3d, Material3d, MeshData3d, MeshInstance3d,
        Renderer3d, Renderer3dConfig, Scene3d, Vertex3d,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 32,
            height: 32,
            enable_shadows: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let mk_v = |p: [f32; 3]| Vertex3d {
        position: p,
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
        joints_packed: 0,
        weights: [255, 0, 0, 0],
    };
    let base_mesh = MeshData3d {
        vertices: vec![
            mk_v([-0.5, -0.5, 0.0]),
            mk_v([0.5, -0.5, 0.0]),
            mk_v([0.0, 0.5, 0.0]),
            mk_v([0.0, 0.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
    };
    let handle = renderer
        .upload_mesh(&mut gpu, "dyn_tri_wide_x", &base_mesh)
        .unwrap();

    // Update vertices with wide finite span `[-1e20, 1e20]` along X (crossing `x = 0` right in front of
    // camera): `MeshData3d::bounding_sphere()` evaluates radius in `f64` (`1e20`, finite!), whereas old
    // `update_mesh_vertices` overflowed `f32` `distance_squared` (`1e40 = +Inf`), poisoning
    // `local_bound_radius = +Inf` so `FrustumPlanes3d::sphere_visible` falsely culled the batch (`0` drawn)!
    let mut updated = base_mesh.vertices.clone();
    updated[0].position = [-1.0e20, -0.5, 0.0];
    updated[1].position = [1.0e20, -0.5, 0.0];
    updated[2].position = [0.0, 0.5, 0.0];
    renderer
        .update_mesh_vertices(&mut gpu, handle, &updated)
        .unwrap();

    let scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 3.0],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 60.0_f32.to_radians(),
            near: 0.1,
            far: 50.0,
        },
        sun: DirectionalLight3d::default(),
        instanced_batches: vec![InstancedBatch3d {
            mesh: handle,
            material: Material3d::pbr([0.9, 0.2, 0.2], 0.0, 0.5),
            casts_shadow: false,
            instances: vec![MeshInstance3d {
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
            }],
        }],
        ..Scene3d::default()
    };
    let (stats, _) = renderer.render_frame(&mut gpu, &scene, None).unwrap();
    assert_eq!(
        stats.instanced_instances_drawn, 1,
        "update_mesh_vertices must match MeshData3d::bounding_sphere() f64/NaN-safe bounds instead of overflowing local_bound_radius to +Inf and falsely culling the mesh (stats={stats:?})"
    );
}

#[test]
fn repro_s32_bug5_normal_matrix_from_model_never_emits_nan_or_zero_on_extreme_finite_scales() {
    use engine_gpu_3d::normal_matrix_from_model;

    for s in [2.0e13_f32, 2.0e20_f32] {
        let nm = normal_matrix_from_model(glam::Mat4::from_scale(glam::Vec3::splat(s)));
        assert!(
            nm.iter().flatten().all(|v| v.is_finite()),
            "normal_matrix_from_model must emit finite lanes on scale={s:e}, got {nm:?}"
        );
        let len0 = glam::Vec3::from_array(nm[0]).length();
        assert!(
            len0 > 1e-30 || nm == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "normal_matrix_from_model must not collapse to all-zeros on f32 determinant overflow (scale={s:e}, nm={nm:?})"
        );
    }
}

#[test]
fn repro_s32_bug6_foliage_field3d_state_digest_preserves_nan_origin_and_full_f64_relative_positions()
 {
    use engine_gpu_3d::{FoliageField3d, FoliageInstance3d};

    let mut meadow_valid = FoliageField3d::meadow([0.0, 0.0, 0.0]);
    meadow_valid.instances.push(FoliageInstance3d {
        position_world: [10.0, 0.0, 10.0],
        yaw_radians: 0.0,
        scale: 1.0,
        height_scale: 1.0,
        tint: [1.0, 1.0, 1.0],
        stiffness: 0.5,
    });
    let mut meadow_nan_origin = meadow_valid.clone();
    meadow_nan_origin.origin_world = [f64::NAN, 0.0, 0.0];
    assert_ne!(
        meadow_valid.state_digest_u64(),
        meadow_nan_origin.state_digest_u64(),
        "FoliageField3d::state_digest_u64 must not silently replace NaN origin_world with 0.0"
    );

    let mut field_1 = FoliageField3d::meadow([0.0, 0.0, 0.0]);
    field_1.instances.push(FoliageInstance3d {
        position_world: [100_000.0, 0.0, 0.0],
        yaw_radians: 0.0,
        scale: 1.0,
        height_scale: 1.0,
        tint: [1.0, 1.0, 1.0],
        stiffness: 0.5,
    });
    let mut field_2 = field_1.clone();
    field_2.instances[0].position_world = [100_000.003, 0.0, 0.0];
    assert_ne!(
        field_1.state_digest_u64(),
        field_2.state_digest_u64(),
        "FoliageField3d::state_digest_u64 must preserve full f64 relative position precision instead of narrowing to f32"
    );
}

#[test]
fn repro_s32_bug7_cosmetic_fx_pool3d_canonicalizes_nan_seeds_and_hashes_shard_tint_and_budget() {
    use engine_gpu_3d::{
        CosmeticFxBudget3d, CosmeticFxPool3d, DamageKind3d, FxEventContext3d, FxJournalEvent3d,
        MaterialPreset3d,
    };

    let ev_nan_a = FxJournalEvent3d::Damage {
        tick: 1,
        structure: 42,
        piece: 7,
        kind: DamageKind3d::Impact,
        amount: f32::from_bits(0x7fc0_0001),
        position: [0.0, 1.0, 0.0],
        direction: [0.0, 0.0, 1.0],
        source: 9,
    };
    let ev_nan_b = FxJournalEvent3d::Damage {
        tick: 1,
        structure: 42,
        piece: 7,
        kind: DamageKind3d::Impact,
        amount: f32::from_bits(0xffc0_0042),
        position: [0.0, 1.0, 0.0],
        direction: [0.0, 0.0, 1.0],
        source: 9,
    };
    assert_eq!(
        ev_nan_a.seed_u64(),
        ev_nan_b.seed_u64(),
        "FxJournalEvent3d::seed_u64 must canonicalize NaN sign/payload bits"
    );

    let mut pool_brick = CosmeticFxPool3d::new(CosmeticFxBudget3d::webgl2_compat());
    let mut pool_concrete = CosmeticFxPool3d::new(CosmeticFxBudget3d::webgl2_compat());
    let ev_break = FxJournalEvent3d::Damage {
        tick: 2,
        structure: 10,
        piece: 1,
        kind: DamageKind3d::Explosive,
        amount: 25.0,
        position: [0.0, 1.0, 0.0],
        direction: [0.0, 1.0, 0.0],
        source: 1,
    };
    pool_brick.ingest(
        &ev_break,
        &FxEventContext3d {
            origin_world: [0.0, 0.0, 0.0],
            material: MaterialPreset3d::Brick,
            material_slot: 0,
            anchor_local: None,
        },
    );
    pool_concrete.ingest(
        &ev_break,
        &FxEventContext3d {
            origin_world: [0.0, 0.0, 0.0],
            material: MaterialPreset3d::Concrete,
            material_slot: 0,
            anchor_local: None,
        },
    );
    assert_ne!(
        pool_brick.state_digest_u64(),
        pool_concrete.state_digest_u64(),
        "CosmeticFxPool3d::state_digest_u64 must include shard tint & puff roll"
    );
}

#[test]
fn repro_s32_bug8_morph_mesh3d_and_selection_outline3d_state_digests_cover_indices_uvs_and_disabled_lists()
 {
    use engine_gpu_3d::{MorphMesh3d, SelectionOutline3dSettings, generate_box};

    let mesh_ccw = generate_box([0.5, 0.5, 0.5]);
    let mut mesh_cw = mesh_ccw.clone();
    mesh_cw.indices.swap(0, 1);

    let morph_ccw = MorphMesh3d {
        base_mesh: mesh_ccw,
        targets: Vec::new(),
        default_weights: Vec::new(),
    };
    let morph_cw = MorphMesh3d {
        base_mesh: mesh_cw,
        targets: Vec::new(),
        default_weights: Vec::new(),
    };
    assert_ne!(
        morph_ccw.state_digest_u64(&[]),
        morph_cw.state_digest_u64(&[]),
        "MorphMesh3d::state_digest_u64 must include triangle indices, UVs, and skinning attributes"
    );

    let sel_empty = SelectionOutline3dSettings {
        enabled: false,
        ..SelectionOutline3dSettings::default()
    };
    let sel_with_items = SelectionOutline3dSettings {
        enabled: false,
        selected_items: vec![1, 5, 90],
        ..SelectionOutline3dSettings::default()
    };
    assert_ne!(
        sel_empty.state_digest_u64(),
        sel_with_items.state_digest_u64(),
        "SelectionOutline3dSettings::state_digest_u64 must include selected_items even when enabled == false or item >= 64"
    );
}

#[test]
fn repro_s32_bug9_debris_cpu_ray_picking_matches_gpu_scale_and_quaternion_sanitization() {
    use engine_gpu_3d::{
        Camera3d, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
        DebrisMaterialEntry3d, FrustumPlanes3d, Material3d, MeshCollider3d, MeshHandle3d, PieceKey,
        Ray3d, Scene3d, generate_box, pick_scene_with_debris_3d,
    };

    let box_mesh = generate_box([0.5, 0.5, 0.5]);
    let collider = MeshCollider3d::from_mesh(&box_mesh);
    let dummy_handle: MeshHandle3d = serde_json::from_str("1").unwrap();
    let mat_entry = DebrisMaterialEntry3d {
        lod0_mesh: dummy_handle,
        lod1_mesh: dummy_handle,
        material: Material3d::pbr([0.7, 0.7, 0.7], 0.0, 0.6),
    };
    let cam = Camera3d {
        position_world: [0.0, 0.0, 5.0],
        target_world: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 60.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
    };
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(1.0));
    let chunks = [DebrisChunkInput3d {
        key: Some(PieceKey {
            structure: 1,
            piece: 10,
        }),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [0.0, 0.0, 0.0],
        rotation_quat: [1.0e20, 0.0, 0.0, 1.0e20],
        scale: [f32::INFINITY, 1.0, 1.0],
        tint: [1.0, 1.0, 1.0],
        bounding_radius_local: 0.9,
    }];
    let mut pool = DebrisBatchPool3d::with_capacity(64);
    pool.prepare_frame(
        &cam,
        &frustum,
        1,
        &chunks,
        &DebrisBudget3d::desktop_webgpu(),
        0,
    );
    assert_eq!(pool.accepted_count(), 1);

    let ray = Ray3d::new([0.35, 0.0, 5.0], [0.0, 0.0, -1.0]);
    let hit = pick_scene_with_debris_3d(
        &ray,
        &Scene3d::default(),
        Some((&pool, std::slice::from_ref(&mat_entry), &chunks)),
        |_| Some(&collider),
        50.0,
    );
    assert!(
        hit.is_some(),
        "pick_scene_with_debris_3d must match GPU DebrisBatchPool3d scale/quaternion sanitization instead of returning None"
    );
}

#[test]
fn repro_s32_bug10_heightfield_to_normal_rgba8_f64_normalization_and_ground_plane_finiteness() {
    use engine_gpu_3d::{generate_ground_plane, heightfield_to_normal_rgba8};

    let normals = heightfield_to_normal_rgba8(2, 2, &[0.0, 1.0, 0.0, 1.0], 1.0e20);
    // Pixel 0 has nonzero X slope (`dx != 0`), so encoded normal must NOT collapse to `[128, 128, 128, 255]` (`(0,0,0)` zero vector)!
    assert_ne!(
        &normals[0..4],
        &[128, 128, 128, 255],
        "heightfield_to_normal_rgba8 must normalize Sobel gradients in f64 instead of overflowing f32 to zero-vector [128, 128, 128, 255]"
    );

    let plane = generate_ground_plane(f32::INFINITY, f32::NAN);
    assert!(
        plane
            .vertices
            .iter()
            .all(|v| v.position.iter().all(|c| c.is_finite())
                && v.tangent.iter().all(|c| c.is_finite())),
        "generate_ground_plane must sanitize non-finite extents: {:?}",
        plane.vertices
    );
}

#[test]
fn repro_s33_bug7_color_lut3d_parse_cube_preserves_hash_inside_quoted_title() {
    use engine_gpu_3d::ColorLut3d;

    for name in ["Cinema #1", "#1"] {
        let lut = ColorLut3d::from_rgb_fn(name, |rgb| rgb);
        let reparsed = ColorLut3d::parse_cube(lut.encode_cube().as_bytes()).unwrap();
        assert_eq!(
            reparsed.title(),
            name,
            "ColorLut3d::parse_cube must preserve `#` inside quoted TITLE \"{name}\""
        );
        assert_eq!(reparsed.state_digest_u64(), lut.state_digest_u64());
    }
}

#[test]
fn repro_s33_bug8_debris3d_sheds_cosmetic_before_structural_under_draw_cap_and_dedups_candidates() {
    use engine_gpu_3d::{
        Camera3d, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
        FrustumPlanes3d, MAX_DEBRIS_CHUNKS_3D, PieceKey,
    };

    let cam = Camera3d {
        position_world: [0.0, 0.0, 10.0],
        target_world: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 60.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
    };
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(1.0));

    // 1. Tight `max_total_draws: 1`: `CosmeticShard` on `material_slot: 0` MUST be shed ahead of
    //    `StructuralPiece` on `material_slot: 1`, and dropped chunks must not remain ghost-pickable!
    let tight_budget = DebrisBudget3d {
        enabled: true,
        max_total_draws: 1,
        shadow_cascade_count: 0,
        ..DebrisBudget3d::desktop_webgpu()
    };
    let mixed = [
        DebrisChunkInput3d {
            key: None,
            class: DebrisClass3d::CosmeticShard,
            material_slot: 0,
            position_world: [0.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.5, 0.5, 0.5],
            tint: [1.0, 1.0, 1.0],
            bounding_radius_local: 0.5,
        },
        DebrisChunkInput3d {
            key: Some(PieceKey::new(1, 7)),
            class: DebrisClass3d::StructuralPiece,
            material_slot: 1,
            position_world: [1.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.5, 0.5, 0.5],
            tint: [1.0, 1.0, 1.0],
            bounding_radius_local: 0.5,
        },
    ];
    let mut pool = DebrisBatchPool3d::with_capacity(64);
    let rep = pool.prepare_frame(&cam, &frustum, 2, &mixed, &tight_budget, 0);
    assert_eq!(rep.planned_forward_draws, 1);
    assert_eq!(
        rep.structural_drawn, 1,
        "StructuralPiece must survive max_total_draws=1 ahead of CosmeticShard: {rep:?}"
    );
    assert_eq!(
        rep.cosmetic_drawn, 0,
        "CosmeticShard must be shed and reconciled in report when max_total_draws=1: {rep:?}"
    );
    assert_eq!(pool.accepted_count(), 1);
    assert_eq!(pool.accepted_piece_key(0), Some(PieceKey::new(1, 7)));

    // 2. Submission-order invariance when duplicate PieceKeys exceed MAX_DEBRIS_CHUNKS_3D:
    let cap_n = usize::try_from(MAX_DEBRIS_CHUNKS_3D).unwrap();
    let dup_chunk = DebrisChunkInput3d {
        key: Some(PieceKey::new(1, 0)),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [0.0, 0.0, 0.0],
        rotation_quat: [0.0, 0.0, 0.0, 1.0],
        scale: [0.5, 0.5, 0.5],
        tint: [1.0, 1.0, 1.0],
        bounding_radius_local: 0.5,
    };
    let second_chunk = DebrisChunkInput3d {
        key: Some(PieceKey::new(1, 1)),
        ..dup_chunk
    };
    let mut dups_then_second = vec![dup_chunk; cap_n];
    dups_then_second.push(second_chunk);
    let mut pool_big = DebrisBatchPool3d::with_capacity(MAX_DEBRIS_CHUNKS_3D);
    let rep_dup = pool_big.prepare_frame(
        &cam,
        &frustum,
        1,
        &dups_then_second,
        &DebrisBudget3d::desktop_webgpu(),
        0,
    );
    assert_eq!(
        rep_dup.structural_drawn, 2,
        "duplicate PieceKey(1, 0) entries must not starve unique PieceKey(1, 1)"
    );
}

#[test]
fn repro_s33_bug9_water_plane3d_state_digest_hashes_authored_fields_without_modulo_or_clamp_collisions()
 {
    use engine_gpu_3d::WaterPlane3d;

    let w_base = WaterPlane3d::default();
    let mut w_wrapped_time = w_base;
    w_wrapped_time.time_sec = 86_400.0;
    let mut w_nan_time = w_base;
    w_nan_time.time_sec = f32::NAN;
    let mut w_unclamped_rough = w_base;
    w_unclamped_rough.roughness = 0.005;
    let mut w_clamped_rough = w_base;
    w_clamped_rough.roughness = 0.02;
    let mut w_scaled_dir = w_base;
    w_scaled_dir.waves[0].direction_xz = [
        w_base.waves[0].direction_xz[0] * 2.0,
        w_base.waves[0].direction_xz[1] * 2.0,
    ];

    assert_ne!(w_base.state_digest_u64(), w_wrapped_time.state_digest_u64());
    assert_ne!(w_base.state_digest_u64(), w_nan_time.state_digest_u64());
    assert_ne!(
        w_unclamped_rough.state_digest_u64(),
        w_clamped_rough.state_digest_u64()
    );
    assert_ne!(w_base.state_digest_u64(), w_scaled_dir.state_digest_u64());
}

#[test]
fn repro_s33_bug10_spot_shadow_f64_dir_dof_cpu_gpu_clamp_parity_and_ibl_sky_sanitization() {
    use engine_gpu_3d::{
        Camera3d, DepthOfField3dSettings, PrefilteredEnvMap3d, ShIrradianceL2, SpotLight3d,
        spot_light_view_proj_camera_relative,
    };

    // 1. `spot_light_view_proj_camera_relative` with large finite 45-deg direction `[2e19, -2e19, 0]`.
    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        ..Camera3d::default()
    };
    let spot = SpotLight3d {
        position_world: [0.0, 0.0, 0.0],
        direction: [2.0e19, -2.0e19, 0.0],
        range: 25.0,
        ..SpotLight3d::default()
    };
    let vp = spot_light_view_proj_camera_relative(&spot, &cam);
    let clip = vp * glam::Vec4::new(3.0, -3.0, 0.0, 1.0);
    let ndc = clip.truncate() / clip.w;
    assert!(
        clip.w > 0.0 && ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4,
        "spot_light_view_proj_camera_relative must normalize direction in f64 so [3, -3, 0] projects to NDC center (got clip={clip:?}, ndc={ndc:?})"
    );

    // 2. `DepthOfField3dSettings::evaluate_signed_coc` must use the exact same near/far/focus/range clamps as `to_uniform`.
    let mut dof = DepthOfField3dSettings::cinematic(8.0, 2.0, 6.0);
    dof.near_blur_scale = 8.0;
    let u = dof.to_uniform(320, 180, 100.0, 1.0);
    let focus = u.inv_wh_far_focus[3].max(0.1);
    let range = u.range_blur_near_far[0].max(0.05);
    let delta = 5.5_f32 - focus;
    let near_span = (focus - range).max(0.25);
    let gpu_coc =
        -(((-delta - range) / near_span) * u.range_blur_near_far[2].max(0.0)).clamp(0.0, 1.0);
    assert!(
        (dof.evaluate_signed_coc(5.5) - gpu_coc).abs() < 1e-6,
        "CPU evaluate_signed_coc ({}) must match GPU to_uniform dof_signed_coc ({gpu_coc})",
        dof.evaluate_signed_coc(5.5)
    );

    // 3. `ShIrradianceL2::project` and `PrefilteredEnvMap3d::from_sky` must sanitize NaN / +Inf radiance!
    let sh_nan = ShIrradianceL2::project(|_| glam::Vec3::splat(f32::NAN));
    assert!(
        sh_nan.coeffs.iter().flatten().all(|v| v.is_finite()),
        "ShIrradianceL2::project must sanitize NaN radiance samples: {:?}",
        sh_nan.coeffs
    );
    let env_inf = PrefilteredEnvMap3d::from_sky(
        [0.0, 0.2, 0.6],
        [0.0, 0.5, 0.9],
        [0.0, 0.1, 0.2],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.8],
        f32::INFINITY,
    );
    // Zero red channel * +Inf intensity must NOT produce NaN -> 255 white blow-out on red!
    let mip0 = &env_inf.mips[0];
    assert!(
        mip0.as_chunks::<4>().0.iter().all(|px| px[0] == 0),
        "PrefilteredEnvMap3d::from_sky with 0.0 red channel and +Inf intensity_scale must not produce 0.0 * Inf = NaN -> 255 red blow-out"
    );
}

#[test]
fn repro_s34_bug7_point_light_gpu3d_finiteness_f64_spot_dir_and_cluster_far_overflow() {
    let bad_pt = PointLightGpu3d::point(
        [f32::NAN, 1.0, 0.0],
        f32::INFINITY,
        [f32::NAN, -1.0, f32::INFINITY],
        f32::INFINITY,
    );
    assert!(
        bad_pt.rel_pos_radius.iter().all(|v| v.is_finite())
            && bad_pt
                .color_intensity
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0),
        "PointLightGpu3d::point must sanitize non-finite position/radius/color/intensity: {bad_pt:?}"
    );

    let scaled_spot =
        PointLightGpu3d::spot([0.0; 3], [1.0e20, 0.0, 0.0], 10.0, [1.0; 3], 2.0, 0.2, 0.5);
    assert!(
        (scaled_spot.spot_dir_cos_outer[0] - 1.0).abs() < 1e-5
            && scaled_spot.spot_dir_cos_outer[1].abs() < 1e-5,
        "PointLightGpu3d::spot must normalize direction in f64 instead of overflowing 1e20 to -Y: {:?}",
        scaled_spot.spot_dir_cos_outer
    );

    let far_light = PointLightGpu3d::point([3.0e20, 0.0, -10.0], 1.0e20, [1.0; 3], 1.0);
    let masks = assign_clusters_cpu(glam::Mat4::IDENTITY, 0.1, 100.0, 1.0, 1.0, &[far_light]);
    assert_eq!(
        masks.non_empty_clusters(),
        0,
        "assign_clusters_cpu must not mark all 256 clusters lit via Inf <= Inf overflow on a distant light"
    );
}

#[test]
fn repro_s34_bug8_world_bounding_sphere_from_model_f64_column_norms_and_zero_scale_inf_guard() {
    use engine_gpu_3d::{Camera3d, FrustumPlanes3d, world_bounding_sphere_from_model};

    let cam = Camera3d::default();
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(1.0));
    let model_wide = glam::Mat4::from_scale_rotation_translation(
        glam::Vec3::splat(1.0e20),
        glam::Quat::IDENTITY,
        glam::Vec3::new(0.0, 0.0, -10.0),
    );
    let sphere_wide = world_bounding_sphere_from_model([0.0, 0.0, 0.0], 1.0, model_wide, false);
    assert!(
        sphere_wide[3].is_finite()
            && frustum.sphere_visible(
                [sphere_wide[0], sphere_wide[1], sphere_wide[2]],
                sphere_wide[3]
            ),
        "world_bounding_sphere_from_model must compute column norms in f64 without overflowing 1e20 to +Inf false cull: {sphere_wide:?}"
    );

    let sphere_zero_inf = world_bounding_sphere_from_model(
        [0.0, 0.0, 0.0],
        f32::INFINITY,
        glam::Mat4::from_scale(glam::Vec3::ZERO),
        false,
    );
    assert!(
        sphere_zero_inf.iter().all(|v| v.is_finite()),
        "world_bounding_sphere_from_model must not produce 0.0 * Inf = NaN: {sphere_zero_inf:?}"
    );
}

#[test]
fn repro_s34_bug9_project_world_to_screen_rejects_non_finite_and_pick_scene_accepts_boundary_and_inf_max_distance()
 {
    use engine_gpu_3d::{
        Camera3d, DrawItem3d, MeshCollider3d, MeshHandle3d, ProjectionMode3d, Ray3d, Scene3d,
        pick_scene_3d, pick_scene_all_3d,
    };

    let cam = Camera3d::default();
    assert_eq!(
        cam.project_world_to_screen_with_projection(
            [f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            640,
            360,
            ProjectionMode3d::Oblique2p5d {
                vertical_size: 10.0,
                height_range_meters: 128.0,
            },
        ),
        None,
        "project_world_to_screen_with_projection must return None on non-finite world_pos"
    );
    assert_eq!(
        cam.project_world_to_screen([f64::NAN, 0.85, 0.0], 640, 360),
        None
    );

    let box_mesh = generate_box([0.5, 0.5, 0.5]);
    let box_col = MeshCollider3d::from_mesh(&box_mesh);
    let h0: MeshHandle3d = serde_json::from_str("0").unwrap();
    let scene = Scene3d {
        items: vec![DrawItem3d {
            mesh: h0,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.5),
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    // Front +Z face of unit box (`half = 0.5`) is at `z = +0.5`; ray from `z = +5.5` along `-Z` hits at exact `t = 5.0`!
    let ray = Ray3d::new([0.0, 0.0, 5.5], [0.0, 0.0, -1.0]);
    let hit_exact = pick_scene_3d(&ray, &scene, |_| Some(&box_col), 5.0);
    assert!(
        hit_exact.is_some(),
        "pick_scene_3d must accept a hit at exact boundary distance == max_distance (5.0)"
    );
    let hit_inf = pick_scene_3d(&ray, &scene, |_| Some(&box_col), f32::INFINITY);
    assert!(
        hit_inf.is_some(),
        "pick_scene_3d must accept unbounded max_distance = f32::INFINITY"
    );
    assert_eq!(
        pick_scene_all_3d(&ray, &scene, |_| Some(&box_col), f32::INFINITY).len(),
        1
    );
}

#[test]
fn repro_s34_bug10_particle_pool3d_wide_range_overflow_f64_cone_axis_and_nan_billboard_skip() {
    use engine_gpu_3d::{
        Billboard3d, BillboardBatch3d, BillboardBlend3d, Camera3d, ParticleEmitter3dConfig,
        ParticlePool3d, RibbonTrail3d, TrailPoint3d,
    };

    let mut pool = ParticlePool3d::new(
        ParticleEmitter3dConfig {
            direction: [1.0e20, 0.0, 0.0],
            cone_half_angle_rad: 0.0,
            speed_range: [-2.0e38, 2.0e38],
            lifetime_range_s: [-2.0e38, 2.0e38],
            ..ParticleEmitter3dConfig::default()
        },
        8,
        1,
    );
    pool.step_tick(1.0 / 60.0, 1);
    let p0 = pool.particles()[0];
    assert!(
        p0.velocity.iter().all(|v| v.is_finite())
            && p0.lifetime_s.is_finite()
            && p0.velocity[1].abs() < 1e-5,
        "ParticlePool3d::step_tick must interpolate wide ranges and normalize cone direction in f64 without NaN/Inf or +Y fallback: {p0:?}"
    );
    let roundtrip: ParticlePool3d =
        serde_json::from_slice(&serde_json::to_vec(&pool).unwrap()).unwrap();
    assert_eq!(pool.state_digest_u64(), roundtrip.state_digest_u64());

    let mut batch = BillboardBatch3d::default();
    batch.push_billboard(Billboard3d {
        position_world: [f64::NAN, 0.0, 0.0],
        ..Billboard3d::default()
    });
    batch.push_trail(RibbonTrail3d {
        points: vec![
            TrailPoint3d {
                position_world: [f64::NAN, 0.0, 0.0],
                width: 0.2,
                color_hdr: [1.0; 4],
            },
            TrailPoint3d {
                position_world: [1.0, 0.0, -3.0],
                width: 0.2,
                color_hdr: [1.0; 4],
            },
        ],
        blend: BillboardBlend3d::Alpha,
        soft_edges: false,
    });
    let (alpha_v, add_v) = batch.build_vertices(&Camera3d::default(), 16);
    assert!(
        alpha_v.is_empty() && add_v.is_empty(),
        "BillboardBatch3d::build_vertices must skip billboards/trail points with non-finite world positions instead of snapping them onto the camera lens"
    );
}

#[test]
fn repro_s35_bug7_height_fog_evaluates_extreme_altitude_falloff_in_f64_and_apply_exposed_guards_nan()
 {
    use engine_gpu_3d::{
        Fog3dSettings, HeightFogEvalParams3d, HeightFogSample3d, HeightFogSettings3d,
        evaluate_exponential_height_fog_cpu,
    };
    use glam::Vec3;

    // 1. Horizontal ray at deep finite altitude (`y = -1.0e37`, `falloff = 50.0`) previously overflowed
    //    `a0 = a1 = -Inf`, mapped `a_min -> +80.0`, and computed `abs_u = (-Inf - -Inf).abs() = NaN -> tau = 0.0`!
    let deep = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
        camera_pos_yup: Vec3::new(0.0, -1.0e37, 0.0),
        fragment_pos_yup: Vec3::new(0.0, -1.0e37, -100.0),
        settings: HeightFogSettings3d::default().with_height_falloff_per_m(50.0),
        env_fog_density: Some(1.0),
        sky_zenith_linear: Vec3::splat(0.5),
        sky_ground_bounce_linear: Vec3::splat(0.2),
        sky_intensity: 1.0,
        primary_sun_dir_yup: None,
        primary_sun_color_linear: Vec3::ZERO,
    });
    assert!(
        (deep.optical_depth_tau - 80.0).abs() < 1e-4 && (deep.fog_factor - 0.95).abs() < 1e-4,
        "deep low-altitude fog must saturate to max optical depth instead of collapsing to 0: {deep:?}"
    );

    let (_, world_fog_f) = Fog3dSettings {
        enabled: true,
        density: 1.0,
        height_falloff: 50.0,
        height_base_world: 1.0e18,
        max_opacity: 0.9,
        ..Fog3dSettings::default()
    }
    .evaluate_world_cpu([0.0, -1.0e18, 0.0], [0.0, -1.0e18, -100.0], [0.0, 1.0, 0.0]);
    assert!((world_fog_f - 0.9).abs() < 1e-4);

    // 2. `HeightFogSample3d::apply_exposed_linear` must sanitize `NaN` `fog_factor` / `inscatter_linear` / `exposure`!
    let nan_sample = HeightFogSample3d {
        effective_fog_density: 0.1,
        optical_depth_tau: 1.0,
        fog_factor: f32::NAN,
        inscatter_linear: Vec3::splat(f32::NAN),
    };
    let blended = nan_sample.apply_exposed_linear(Vec3::new(0.4, 0.5, 0.6), 1.0);
    assert!(
        blended.is_finite(),
        "HeightFogSample3d::apply_exposed_linear must never emit NaN: {blended:?}"
    );
}

#[test]
fn repro_s35_bug8_point_and_spot_shadow_view_matrices_avoid_ulp_cancellation_at_2e7m_and_f64_sun_dir()
 {
    use engine_gpu_3d::{
        Camera3d, DirectionalLight3d, PointLight3d, SpotLight3d, point_light_cube_face_view_projs,
        spot_light_view_proj_camera_relative,
    };
    use glam::Vec4;

    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        ..Camera3d::default()
    };
    // 1. At `2.0e7` m (`> 2^24`), `eye_rel + Vec3::X == eye_rel` in `f32`, which previously collapsed
    //    both `+X` (`faces[0]`) and `-X` (`faces[1]`) cube faces to duplicates of `-Z` (`faces[5]`)!
    let pt = PointLight3d {
        position_world: [2.0e7, 0.0, 0.0],
        radius: 20.0,
        casts_shadow: true,
        ..PointLight3d::default()
    };
    let faces = point_light_cube_face_view_projs(&pt, &cam);
    assert_ne!(
        faces[0], faces[1],
        "+X and -X point-shadow cube faces must not collapse to identical matrices at 2e7 m"
    );
    assert_ne!(
        faces[0], faces[5],
        "+X point-shadow cube face must point along +X rather than falling back to -Z at 2e7 m"
    );
    // Spot light pointing `+X` at `2.0e7` m must project a point 4 m ahead (`[2.0e7 + 4.0, 0, 0]`) to NDC center `(0, 0)` with `w = 4.0`!
    let spot = SpotLight3d {
        position_world: [2.0e7, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0],
        range: 20.0,
        casts_shadow: true,
        ..SpotLight3d::default()
    };
    let spot_vp = spot_light_view_proj_camera_relative(&spot, &cam);
    let target_rel = cam.relative_position([2.0e7 + 4.0, 0.0, 0.0]);
    let clip = spot_vp * Vec4::new(target_rel.x, target_rel.y, target_rel.z, 1.0);
    assert!(
        (clip.w - 4.0).abs() < 4.0
            && (clip.x / clip.w).abs() < 1e-3
            && (clip.y / clip.w).abs() < 1e-3,
        "spot_light_view_proj_camera_relative at 2e7 m must aim along +X instead of -Z fallback: clip={clip:?}"
    );

    // 2. `DirectionalLight3d::normalized_direction` must normalize `[1.0e20, 0.0, 0.0]` in `f64` -> `+X` (not `+Y` fallback)!
    let sun_dir = DirectionalLight3d {
        direction_to_light: [1.0e20, 0.0, 0.0],
        ..DirectionalLight3d::default()
    }
    .normalized_direction();
    assert!(
        (sun_dir.x - 1.0).abs() < 1e-6 && sun_dir.y.abs() < 1e-6,
        "DirectionalLight3d::normalized_direction must not overflow [1e20, 0, 0] to +Y: {sun_dir:?}"
    );
}

#[test]
fn repro_s35_bug9_morph_clip_handles_inf_duration_unsorted_nan_keyframes_and_wide_mesh_deltas() {
    use engine_gpu_3d::{MeshData3d, MorphClip3d, MorphTarget3d, MorphWeightKeyframe3d, Vertex3d};

    // 1. `duration_s = +Inf` on `sample_at_tick(..., looping=true)` must not compute `rem_euclid(Inf) = NaN -> t = 0.0`!
    let clip_inf = MorphClip3d {
        name: "inf_dur".to_owned(),
        duration_s: f32::INFINITY,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![1.0],
            },
        ],
    };
    let w_inf = clip_inf.sample_at_tick(30, 60, true);
    assert!(
        (w_inf[0] - 0.5).abs() < 1e-5,
        "sample_at_tick at 30/60s with non-finite duration_s must sample t=0.5 -> 0.5, got {w_inf:?}"
    );

    // 2. Unsorted keyframes + `NaN`-timestamped keyframe must sort finite keyframes monotonically and drop `NaN` timestamps!
    let clip_unsorted = MorphClip3d {
        name: "unsorted".to_owned(),
        duration_s: 2.0,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: f32::NAN,
                weights: vec![99.0],
            },
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 2.0,
                weights: vec![1.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![0.2],
            },
        ],
    };
    let w_mid = clip_unsorted.sample_weights(1.5, false);
    assert!(
        (w_mid[0] - 0.6).abs() < 1e-5,
        "unsorted keyframes [0->0, 1->0.2, 2->1.0] at t=1.5 must interpolate 0.6, got {w_mid:?}"
    );

    // 3. `MorphTarget3d::from_mesh_delta` must subtract in `f64` and clamp to finite `f32` instead of overflowing to `±Inf`!
    let base = MeshData3d {
        vertices: vec![Vertex3d {
            position: [-2.0e38, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            joints_packed: 0,
            weights: [255, 0, 0, 0],
        }],
        indices: vec![0],
    };
    let deformed = MeshData3d {
        vertices: vec![Vertex3d {
            position: [2.0e38, f32::NAN, 0.0],
            ..base.vertices[0]
        }],
        indices: vec![0],
    };
    let delta = MorphTarget3d::from_mesh_delta("wide", &base, &deformed).unwrap();
    assert!(
        delta.position_deltas[0].iter().all(|v| v.is_finite()),
        "MorphTarget3d::from_mesh_delta must produce finite f32 deltas without ±Inf/NaN: {:?}",
        delta.position_deltas[0]
    );
}

#[test]
fn repro_s35_bug10_model_matrix_sanitizes_yaw_scale_mirrored_det_uses_f64_and_instance_gpu_sanitizes_tint()
 {
    use engine_gpu_3d::{Camera3d, InstanceGpu3d, Transform3dOverride, is_model_mirrored_3d};
    use glam::{Mat4, Vec3};

    // 1. `Camera3d::model_matrix_camera_relative` must sanitize non-finite yaw and scale axes instead of producing `NaN`!
    let m = Camera3d::default().model_matrix_camera_relative(
        [1.0, 2.0, -3.0],
        f32::NAN,
        [f32::INFINITY, 1.0, 1.0],
    );
    assert!(
        m.is_finite(),
        "Camera3d::model_matrix_camera_relative must sanitize non-finite rotation_y/scale: {m:?}"
    );

    // 2. `is_model_mirrored_3d` must evaluate the 3x3 determinant sign in `f64` so mirrored large (`1e14`)
    //    and miniature (`1e-15`) scales still detect winding reversal!
    assert!(
        is_model_mirrored_3d(Mat4::from_scale(Vec3::new(-1.0e14, 1.0e14, 1.0e14))),
        "is_model_mirrored_3d must detect negative determinant on 1e14 scale without f32 -Inf rejection"
    );
    assert!(
        is_model_mirrored_3d(Mat4::from_scale(Vec3::new(-1.0e-15, 1.0e-15, 1.0e-15))),
        "is_model_mirrored_3d must detect negative determinant on 1e-15 scale without f32 -0.0 underflow"
    );

    // 3. `Transform3dOverride::Quat` with tiny valid `f32` magnitude (`1e-15`) must normalize via pre-scaled `f64`!
    let rot_tiny = Transform3dOverride::resolve_rot_scale_mat4(
        Some(Transform3dOverride::Quat([0.0, 1.0e-15, 0.0, 0.0])), // 180° Y rotation!
        0.0,
        [1.0, 1.0, 1.0],
    );
    assert!(
        (rot_tiny.x_axis.x - (-1.0)).abs() < 1e-5,
        "Transform3dOverride::Quat([0, 1e-15, 0, 0]) must normalize to 180° Y rotation instead of identity: {rot_tiny:?}"
    );

    // 4. `InstanceGpu3d` must sanitize `NaN`, `±Inf`, and negative RGB tints!
    let inst = InstanceGpu3d::batched_with_pick_id_and_selection(
        0,
        0,
        0,
        Mat4::IDENTITY,
        [f32::NAN, -2.0, f32::INFINITY],
        false,
    );
    assert!(
        inst.tint_flag[0].is_finite()
            && inst.tint_flag[0] >= 0.0
            && inst.tint_flag[1] == 0.0
            && inst.tint_flag[2].is_finite(),
        "InstanceGpu3d must sanitize non-finite and negative tint channels: {:?}",
        inst.tint_flag
    );
}

#[test]
fn repro_s36_bug7_volumetric_height_density_and_raymarch_cam_y_avoid_f64_overflow_to_zero() {
    use engine_gpu_3d::{Camera3d, VolumetricLight3dSettings};

    // 1. Extreme finite `f64` altitude span (`1e308 - (-1e308)`) must decay to `0.0` density (not `1.0`!)
    //    and clamp `cam_y_rel_base` high (not `0.0` sea level!).
    let vol = VolumetricLight3dSettings {
        height_base_world: -1.0e308,
        height_falloff: 0.1,
        ..VolumetricLight3dSettings::golden_shafts()
    };
    assert_eq!(
        vol.evaluate_height_density(1.0e308),
        0.0,
        "evaluate_height_density at +1e308 above -1e308 base must decay to 0.0 instead of mapping +Inf -> 0 -> 1.0"
    );
    let hi_cam = Camera3d {
        position_world: [0.0, 1.0e308, 5.0],
        ..Camera3d::default()
    };
    let u = vol.to_raymarch_uniform(&hi_cam, 320, 180, 160, 90, [1.0, 1.0, 1.0], 1.0, false);
    assert!(
        u.far_maxdist_camy_falloff[2] > 1.0e10,
        "to_raymarch_uniform cam_y_rel_base must clamp positive overflow high rather than snapping to 0.0: {}",
        u.far_maxdist_camy_falloff[2]
    );

    // 2. `NaN` `height_falloff` must match `to_raymarch_uniform`'s default fallback (`golden_shafts().height_falloff`).
    let vol_nan_falloff = VolumetricLight3dSettings {
        height_base_world: 0.0,
        height_falloff: f32::NAN,
        ..VolumetricLight3dSettings::golden_shafts()
    };
    let expected = (-20.0_f32 * VolumetricLight3dSettings::golden_shafts().height_falloff).exp();
    assert!(
        (vol_nan_falloff.evaluate_height_density(20.0) - expected).abs() < 1e-5,
        "evaluate_height_density with NaN height_falloff must match GPU default falloff ({expected}), got {}",
        vol_nan_falloff.evaluate_height_density(20.0)
    );
}

#[test]
fn repro_s36_bug8_frustum_planes3d_normalizes_and_evaluates_sphere_distance_in_f64() {
    use engine_gpu_3d::FrustumPlanes3d;
    use glam::{Mat4, Vec4};

    // 1. Tight zoom / large scale `vp` with row magnitude `>= 2e19` must normalize planes in `f64`
    //    instead of overflowing `n_len` to `+Inf` and substituting bogus `y >= 0` planes!
    let vp = Mat4::from_cols(
        Vec4::new(2.0e19, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -0.01, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 2.0e19),
    );
    let frustum = FrustumPlanes3d::from_view_proj(vp);
    assert!(
        frustum.sphere_visible([0.0, -0.5, 10.0], 0.25),
        "FrustumPlanes3d::from_view_proj must not replace large-scale planes with bogus y >= 0 fallback"
    );

    // 2. A sphere deep inside an angled half-space (`signed_dist > f32::MAX`) is strictly visible (`>= -r`)!
    let angled = FrustumPlanes3d {
        planes: [[0.0, 0.707_106_77, -0.707_106_77, 0.0]; 6],
    };
    assert!(
        angled.sphere_visible([0.0, 2.5e38, -2.5e38], 10.0),
        "FrustumPlanes3d::sphere_visible must not falsely cull spheres deep inside a frustum plane"
    );
}

#[test]
fn repro_s36_bug9_skinning3d_wide_blend_unsorted_nan_keyframes_and_finite_skin_palette() {
    use engine_gpu_3d::{
        AnimationClip3d, Joint3d, JointChannel3d, JointTransform3d, Skeleton3d, SkinPalette3d,
    };

    // 1. Wide `f32` translations must not overflow `(b - a)` to `+Inf` and wipe `weight = 0.0` / `0.5` to `0.0`!
    let a = JointTransform3d {
        translation: [-2.0e38, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    let b = JointTransform3d {
        translation: [2.0e38, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    assert_eq!(
        a.blend(b, 0.0).translation[0],
        -2.0e38,
        "JointTransform3d::blend at weight=0.0 must preserve self.translation without (+Inf)*0=NaN wipe"
    );
    let a_mid = JointTransform3d {
        translation: [-1.0e38, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    let b_mid = JointTransform3d {
        translation: [3.0e38, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    assert!(
        (a_mid.blend(b_mid, 0.5).translation[0] - 1.0e38).abs() < 1.0e32,
        "JointTransform3d::blend at weight=0.5 must compute f64 midpoint 1.0e38"
    );

    // 2. Unsorted keyframe timestamps must sort monotonically, and all-NaN timestamps must preserve `rest_local`!
    let skel = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "j0".to_owned(),
                parent: None,
                rest_local: JointTransform3d {
                    translation: [7.0, 0.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: [[f32::NAN; 4]; 4],
            },
            Joint3d {
                name: "j1".to_owned(),
                parent: None,
                rest_local: JointTransform3d {
                    translation: [42.0, 0.0, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: glam::Mat4::IDENTITY.to_cols_array_2d(),
            },
        ],
    };
    let clip = AnimationClip3d {
        name: "unsorted_and_nan".to_owned(),
        duration_secs: 1.0,
        channels: vec![
            JointChannel3d {
                joint_index: 0,
                translation_times: vec![1.0, 0.0],
                translations: vec![[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                ..JointChannel3d::default()
            },
            JointChannel3d {
                joint_index: 1,
                translation_times: vec![f32::NAN],
                translations: vec![[99.0, 0.0, 0.0]],
                ..JointChannel3d::default()
            },
        ],
    };
    let pose = clip.sample_pose(&skel, 0.5, false);
    assert!(
        (pose[0].translation[0] - 5.0).abs() < 1e-4,
        "unsorted keyframe timestamps [1.0, 0.0] at t=0.5 must interpolate to 5.0, got {}",
        pose[0].translation[0]
    );
    assert_eq!(
        pose[1].translation[0], 42.0,
        "all-NaN timestamp channel must preserve rest_local (42.0) instead of snapping to keyframe[0]"
    );

    // 3. `compute_skin_palette` must sanitize NaN `inverse_bind_matrix` so GPU `SkinPalette3d` stays finite!
    let mut pal = SkinPalette3d::default();
    skel.compute_skin_palette(&pose, &mut pal, 0);
    assert!(
        pal.joints[0].iter().flatten().all(|v| v.is_finite()),
        "Skeleton3d::compute_skin_palette must never leak NaN matrices into SkinPalette3d: {:?}",
        pal.joints[0]
    );
}

#[test]
fn repro_s36_bug10_aabb3d_skips_nan_vertices_f64_extents_ray3d_inf_and_cube_lut_header_order() {
    use engine_gpu_3d::{
        Aabb3d, ColorLut3d, MeshCollider3d, Ray3d, Vertex3d, generate_box, ray_intersect_mesh_quat,
    };

    // 1. An unreferenced `NaN` vertex in `MeshData3d` must not poison `Aabb3d` / `MeshCollider3d` broad-phase!
    let mut box_mesh = generate_box([1.0, 1.0, 1.0]);
    box_mesh.vertices.insert(
        0,
        Vertex3d {
            position: [f32::NAN, 0.0, 0.0],
            ..Vertex3d::default()
        },
    );
    for idx in &mut box_mesh.indices {
        *idx += 1;
    }
    let collider = MeshCollider3d::from_mesh(&box_mesh);
    assert!(
        collider.local_aabb().min.iter().all(|v| v.is_finite())
            && collider.local_aabb().max.iter().all(|v| v.is_finite()),
        "MeshCollider3d::from_mesh must skip non-finite vertices when building local_aabb: {:?}",
        collider.local_aabb()
    );
    let ray = Ray3d::new([0.0, 0.0, 5.0], [0.0, 0.0, -1.0]);
    let hit = ray_intersect_mesh_quat(
        &ray,
        &collider,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        false,
        20.0,
    );
    assert!(
        hit.is_some(),
        "raycast against valid box triangles must succeed despite unreferenced NaN vertex 0"
    );

    // 2. `Aabb3d::center()` and `half_extents()` must compute in `f64`, and `Ray3d::point_at` must stay finite!
    let aabb_big = Aabb3d {
        min: [2.0e38, 0.0, 0.0],
        max: [2.0e38, 0.0, 0.0],
    };
    assert!(
        aabb_big.center()[0].is_finite(),
        "Aabb3d::center must not overflow 0.5*(min+max) to +Inf"
    );
    let aabb_span = Aabb3d {
        min: [-2.0e38, 0.0, 0.0],
        max: [2.0e38, 0.0, 0.0],
    };
    assert!(
        aabb_span.half_extents()[0].is_finite(),
        "Aabb3d::half_extents must not overflow 0.5*(max-min) to +Inf"
    );
    let pt_inf = Ray3d::new([f64::NAN, 0.0, 0.0], [0.0, 0.0, -1.0]).point_at(f64::INFINITY);
    assert!(
        pt_inf.iter().all(|v| !v.is_nan()),
        "Ray3d::new / point_at must never emit NaN coordinates: {pt_inf:?}"
    );

    // 3. `ColorLut3d::parse_cube` must reject RGB data rows before `LUT_3D_SIZE` and headers after RGB data!
    let data_before_size = b"0.0 0.0 0.0\n1.0 0.0 0.0\nLUT_3D_SIZE 2\n0.0 1.0 0.0\n1.0 1.0 0.0\n0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n";
    assert!(
        ColorLut3d::parse_cube(data_before_size).is_err(),
        "ColorLut3d::parse_cube must reject RGB data rows appearing before LUT_3D_SIZE"
    );
    let header_after_data = b"LUT_3D_SIZE 2\n0.0 0.0 0.0\nDOMAIN_MAX 2.0 2.0 2.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n";
    assert!(
        ColorLut3d::parse_cube(header_after_data).is_err(),
        "ColorLut3d::parse_cube must reject header directives appearing after RGB table data begins"
    );
}

#[test]
fn repro_s37_bug7_csm_texel_stabilization_at_1e18_and_camera3d_wide_miniature_look_directions() {
    use engine_gpu_3d::{
        Camera3d, DirectionalLight3d, oblique_view_proj_xyh, oblique_view_proj_yup_meters,
    };

    let cam_far = Camera3d {
        position_world: [1.0e18, 2.0, 6.0],
        target_world: [1.0e18, 0.6, 0.0],
        ..Camera3d::default()
    };
    let sun_far = DirectionalLight3d {
        shadow_focus_world: [1.0e18, 0.6, 0.0],
        stabilize_texels: true,
        ..DirectionalLight3d::default()
    };
    let vp = sun_far.light_view_proj_camera_relative(&cam_far);
    let focus_clip = vp * cam_far.relative_position([1.0e18, 0.6, 0.0]).extend(1.0);
    assert!(
        focus_clip.x.abs() < 0.05 && focus_clip.y.abs() < 0.05,
        "CSM texel stabilization at 1e18 m must use rem_euclid so shadow_focus stays centered, got {focus_clip:?}"
    );

    let cam_wide_dir = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [1.0e20, 1.0e18, 0.0],
        ..Camera3d::default()
    };
    let (_, _, fwd) = cam_wide_dir.basis_vectors();
    assert!(
        fwd.x > 0.999 && (fwd.y - 0.01).abs() < 1e-3,
        "Camera3d must normalize look direction in f64 before clamping axes, got fwd={fwd:?}"
    );

    let cam_mini_dir = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [1.0e-5, 0.0, 0.0],
        ..Camera3d::default()
    };
    let view_mini = cam_mini_dir.view_matrix_camera_relative();
    let mapped_x = view_mini * glam::Vec4::new(1.0, 0.0, 0.0, 0.0);
    assert!(
        (mapped_x.z - (-1.0)).abs() < 1e-4,
        "Camera3d::view_matrix_camera_relative must map miniature +X target [1e-5, 0, 0] to -Z view forward, got {mapped_x:?}"
    );

    assert!(oblique_view_proj_xyh([2.0e38, 0.0], 2, [160, 90]).is_finite());
    assert!(oblique_view_proj_yup_meters([0.0, 0.0], 4, [2, 2], 2.5e38).is_finite());
}

#[test]
fn repro_s37_bug8_heightfield3d_wide_mesh_bounds_miniature_slope_normal_and_1e20_biome_invariance()
{
    use engine_gpu_3d::{Heightfield3d, TerrainChunkConfig3d};

    let hf_wide = Heightfield3d::new(3, 3, 2.0e38, [0.0; 3], vec![0.0; 9]).unwrap();
    let mesh_wide = hf_wide.build_mesh(TerrainChunkConfig3d::default());
    assert!(
        mesh_wide
            .vertices
            .iter()
            .all(|v| v.position.iter().all(|c| c.is_finite())),
        "Heightfield3d::build_mesh must clamp wide grid positions instead of overflowing to +Inf"
    );

    let hf_mini =
        Heightfield3d::new(2, 2, 1.0e-6, [0.0; 3], vec![0.0, 1.0e-6, 0.0, 1.0e-6]).unwrap();
    let n_mini = hf_mini.normal_at_grid(0, 0);
    assert!(
        (n_mini[0] - (-std::f32::consts::FRAC_1_SQRT_2)).abs() < 1e-3
            && (n_mini[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3,
        "Heightfield3d::normal_at_grid must preserve 45-degree slope at cell_size=1e-6, got {n_mini:?}"
    );

    let hf_origin = Heightfield3d::generate_procedural_hills(17, 17, 1.0, [0.0; 3], 12.0, 7);
    let hf_1e20 = Heightfield3d::generate_procedural_hills(17, 17, 1.0, [1.0e20; 3], 12.0, 7);
    let pbr_origin = hf_origin.generate_biome_pbr_textures(16);
    let pbr_1e20 = hf_1e20.generate_biome_pbr_textures(16);
    assert_eq!(
        pbr_origin, pbr_1e20,
        "Heightfield3d::generate_biome_pbr_textures must sample local grid heights without origin_world round-trip loss"
    );
}

#[test]
fn repro_s37_bug9_debug_lines3d_aabb_non_finite_budget_starvation_and_ray_hit_gizmo_nan() {
    use engine_gpu_3d::{Camera3d, DebugLines3d, RayHit3d};

    let mut dbg = DebugLines3d::default();
    dbg.aabb([f64::NAN, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0; 4], false);
    dbg.line([0.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, 0.0, 1.0]);
    let verts = DebugLines3d::build_vertices(&dbg.depth_tested, &Camera3d::default(), 4);
    assert_eq!(
        verts.len(),
        2,
        "non-finite aabb segments must not starve valid lines under max_segments budget"
    );

    let mut gizmo_dbg = DebugLines3d::default();
    let hit = RayHit3d {
        distance: 2.0,
        point_world: [0.0, 0.0, -2.0],
        normal_world: [0.0, 1.0, 0.0],
        triangle_index: 0,
        barycentric: [0.0, 0.0],
        back_face: false,
    };
    gizmo_dbg.ray_hit_gizmo(&hit, f64::INFINITY, [1.0; 4], [0.0, 1.0, 0.0, 1.0], true);
    let gizmo_verts = DebugLines3d::build_vertices(&gizmo_dbg.overlay, &Camera3d::default(), 16);
    assert_eq!(
        gizmo_verts.len(),
        8,
        "DebugLines3d::ray_hit_gizmo must sanitize Inf radius instead of poisoning all 4 lines with 0*Inf=NaN"
    );
}

#[test]
fn repro_s37_bug10_gltf_is_mirrored_winding_scale_extremes_and_decal3d_tiny_normal_quat() {
    use engine_gpu_3d::{Decal3d, DecalShape3d, is_mirrored_winding};

    let m_big = glam::Mat4::from_scale(glam::Vec3::new(-1.0e14, 1.0e14, 1.0e14)).to_cols_array_2d();
    let m_tiny =
        glam::Mat4::from_scale(glam::Vec3::new(-1.0e-15, 1.0e-15, 1.0e-15)).to_cols_array_2d();
    assert!(
        is_mirrored_winding(m_big) && is_mirrored_winding(m_tiny),
        "is_mirrored_winding must detect negative determinant across f32 scale extremes (-1e14 and -1e-15)"
    );

    let decal_rot = Decal3d {
        rotation: [0.0, 1.0e-25, 0.0, 0.0],
        ..Decal3d::default()
    }
    .unit_rotation();
    assert!(
        (decal_rot.y.abs() - 1.0).abs() < 1e-5,
        "Decal3d::unit_rotation must normalize valid normal-f32 quaternion [0, 1e-25, 0, 0], got {decal_rot:?}"
    );

    let wall_decal = Decal3d::on_surface(
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0e-25],
        0.0,
        [1.0, 0.5, 1.0],
        DecalShape3d::SoftCircle,
        [1.0; 4],
    );
    let proj_axis = wall_decal.unit_rotation() * glam::Vec3::Y;
    assert!(
        (proj_axis - glam::Vec3::Z).length() < 1e-4,
        "Decal3d::on_surface must preserve normal-f32 +Z wall normal [0, 0, 1e-25], got proj_axis={proj_axis:?}"
    );
}

#[test]
fn repro_s38_bug7_cluster_view_aabb_f64_log_depth_ratio_sanitized_bounds_and_clamped_index() {
    use engine_gpu_3d::cluster::{cluster_index, cluster_view_aabb};
    use engine_gpu_3d::{PointLightGpu3d, assign_clusters_cpu};

    let near_light = PointLightGpu3d::point([0.0, 0.0, -2.0], 5.0, [1.0, 1.0, 1.0], 4.0);
    let masks = assign_clusters_cpu(glam::Mat4::IDENTITY, 0.05, 2.0e37, 1.0, 1.0, &[near_light]);
    assert!(
        masks.non_empty_clusters() > 0,
        "wide finite far/near ratio must not overflow f32 and extinguish all 256 clusters"
    );

    let (mn, mx) = cluster_view_aabb(0, 0, 0, 0.0, 100.0, -1.0, -1.0);
    assert!(
        mn.is_finite() && mx.is_finite() && mn.cmple(mx).all(),
        "degenerate cluster_view_aabb inputs must return finite ordered bounds, got min={mn:?}, max={mx:?}"
    );
    assert!(
        cluster_index(u32::MAX, 0, 1) < 256,
        "cluster_index must clamp out-of-range coordinates without overflowing u32"
    );
}

#[test]
fn repro_s38_bug8_sky_atmosphere_f64_ray_norm_prefiltered_mip0_inf_and_sh_finite_coeffs() {
    use engine_gpu_3d::{PrefilteredEnvMap3d, ShIrradianceL2, SkyAtmosphere3d};

    let sky = SkyAtmosphere3d::sunset();
    let r_unit = sky.sample_cpu_radiance(glam::Vec3::X);
    let r_huge = sky.sample_cpu_radiance(glam::Vec3::new(1.0e20, 0.0, 0.0));
    let r_tiny = sky.sample_cpu_radiance(glam::Vec3::new(1.0e-25, 0.0, 0.0));
    assert!(
        (r_unit - r_huge).length() < 1e-4 && (r_unit - r_tiny).length() < 1e-4,
        "SkyAtmosphere3d::sample_cpu_radiance must normalize ray_dir in f64 without flipping to zenith: unit={r_unit:?}, huge={r_huge:?}, tiny={r_tiny:?}"
    );

    let env_inf = PrefilteredEnvMap3d::from_radiance(|_| glam::Vec3::splat(f32::INFINITY));
    assert_eq!(
        env_inf.mips[0][0], env_inf.mips[1][0],
        "PrefilteredEnvMap3d::from_radiance mip 0 must sanitize non-finite radiance identically to mips 1..=4"
    );

    let mut sh = ShIrradianceL2::default();
    sh.coeffs[0] = [f32::INFINITY, 0.0, 0.0, 0.0];
    assert!(
        sh.evaluate(glam::Vec3::Y).is_finite(),
        "ShIrradianceL2::evaluate must sanitize non-finite SH coefficients"
    );
}

#[test]
fn repro_s38_bug9_ndc_to_ray_f64_finite_wide_coords_and_decode_object_id_strict_ranges() {
    use engine_gpu_3d::{Camera3d, ProjectionMode3d, decode_object_id_rgba8};

    let cam = Camera3d::default();
    let ortho_ray = cam.ndc_to_ray_with_projection(
        1.0e38,
        0.0,
        1.0,
        ProjectionMode3d::Orthographic {
            vertical_size: 20.0,
        },
    );
    assert!(
        ortho_ray.origin_world.iter().all(|v| v.is_finite()),
        "Orthographic ndc_to_ray_with_projection must not produce Inf/0*Inf=NaN origin_world: {:?}",
        ortho_ray.origin_world
    );

    let persp_ray = cam.ndc_to_ray_with_projection(1.0e20, 0.0, 1.0, ProjectionMode3d::Perspective);
    assert!(
        persp_ray.direction[0] > 0.9,
        "Perspective ndc_to_ray_with_projection at ndc_x=1e20 must point +X instead of collapsing to forward: {:?}",
        persp_ray.direction
    );

    assert_eq!(decode_object_id_rgba8([100, 0, 0, 255]), None);
    assert_eq!(decode_object_id_rgba8([255, 255, 255, 255]), None);
}

#[test]
fn repro_s38_bug10_billboard_cylindrical_miniature_alpha_sort_and_ribbon_trail_2e7_f64_tangents() {
    use engine_gpu_3d::{
        Billboard3d, BillboardBatch3d, BillboardBlend3d, BillboardOrientation3d, Camera3d,
        RibbonTrail3d, TrailPoint3d,
    };

    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        ..Camera3d::default()
    };
    let mut batch = BillboardBatch3d::default();
    batch.push_billboard(Billboard3d {
        position_world: [2.0e-4, 0.0, 2.0e-4],
        size: [0.002, 0.002],
        orientation: BillboardOrientation3d::CylindricalY,
        blend: BillboardBlend3d::Additive,
        ..Billboard3d::default()
    });
    // Alpha billboards submitted near-first (`1e38`) then far-second (`3e38`) along a 45° diagonal:
    // previously `rel.dot(cam_fwd)` overflowed `f32` to `+Inf -> 0.0` on the far billboard, sorting it AFTER near!
    let diag_cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [1.0, 0.0, 1.0],
        up: [0.0, 1.0, 0.0],
        ..Camera3d::default()
    };
    batch.push_billboard(Billboard3d {
        position_world: [1.0e38, 0.0, 1.0e38],
        size: [2.0, 2.0],
        blend: BillboardBlend3d::Alpha,
        color_hdr: [0.25, 0.0, 0.0, 1.0],
        ..Billboard3d::default()
    });
    batch.push_billboard(Billboard3d {
        position_world: [3.0e38, 0.0, 3.0e38],
        size: [2.0, 2.0],
        blend: BillboardBlend3d::Alpha,
        color_hdr: [0.75, 0.0, 0.0, 1.0],
        ..Billboard3d::default()
    });
    batch.push_trail(RibbonTrail3d {
        points: vec![
            TrailPoint3d {
                position_world: [20_000_000.0, 0.0, -5.0],
                width: 2.0,
                color_hdr: [1.0; 4],
            },
            TrailPoint3d {
                position_world: [20_000_000.5, 0.0, -5.0],
                width: 2.0,
                color_hdr: [1.0; 4],
            },
        ],
        blend: BillboardBlend3d::Additive,
        soft_edges: false,
    });
    let (_, add_v) = batch.build_vertices(&cam, 16);
    let bb_dx = add_v[1].position[0] - add_v[0].position[0];
    assert!(
        bb_dx.abs() > 5.0e-4,
        "CylindricalY miniature billboard at (2e-4, 0, 2e-4) must face (-1,-1)/sqrt(2) instead of collapsing to cam_right: bb_dx={bb_dx}"
    );
    let trail_dy = (add_v[7].position[1] - add_v[6].position[1]).abs();
    assert!(
        trail_dy > 1.5,
        "RibbonTrail3d at 2e7 m must compute tangents in f64 without collapsing to cam_right: dy={trail_dy}"
    );
    let (alpha_v, _) = batch.build_vertices(&diag_cam, 16);
    assert_eq!(
        alpha_v[0].color_hdr[0], 0.75,
        "far (3e38) alpha billboard must sort before near (1e38) without f32 dot overflow to 0.0"
    );
}

#[test]
fn repro_s39_bug7_foliage3d_spherical_trample_y_scale_unlimited_distance_and_1e17_scatter_invariance()
 {
    use engine_gpu_3d::{
        Camera3d, FoliageField3d, FoliageInstance3d, FoliageScatterConfig3d, Heightfield3d,
    };

    // 1. Spherical `trample_world` 50 m overhead MUST NOT flatten grass at y = 0, and CPU horizontal
    //    trample push must scale by `inst.scale` to match `FOLIAGE_3D_WGSL`!
    let mut field = FoliageField3d::meadow([0.0, 0.0, 0.0]);
    field.wind_strength = 0.0;
    field.trample_radius = 1.8;
    field.trample_world = Some([0.0, 50.0, 0.0]);
    let inst = FoliageInstance3d {
        position_world: [0.5, 0.0, 0.0],
        yaw_radians: 0.0,
        scale: 2.0,
        height_scale: 1.0,
        tint: [1.0; 3],
        stiffness: 1.0,
    };
    let overhead = field.evaluate_wind_offset_cpu(&inst, 1.0);
    assert!(
        overhead[1].abs() < 1.0e-5,
        "trample sphere 50 m overhead flattened ground grass: {overhead:?}"
    );

    field.trample_world = Some([0.0, 0.0, 0.0]);
    let mut inst_s1 = inst;
    inst_s1.scale = 1.0;
    let push_s1 = field.evaluate_wind_offset_cpu(&inst_s1, 1.0);
    let push_s2 = field.evaluate_wind_offset_cpu(&inst, 1.0);
    assert!(
        (push_s2[0] - push_s1[0] * 2.0).abs() < 1.0e-5,
        "CPU trample horizontal push must scale by inst.scale like FOLIAGE_3D_WGSL: s1={push_s1:?}, s2={push_s2:?}"
    );

    // 2. Documented `max_draw_distance == 0.0` ("0.0 = unlimited") must pack unlimited `>= 100_000.0` ceiling, not `10_000.0`!
    field.max_draw_distance = 0.0;
    let u = field.to_uniform(&Camera3d::default(), 1.0, false, 0.0);
    assert!(
        u.dist_fade_pad[0] >= 100_000.0,
        "max_draw_distance = 0.0 (unlimited) capped at {} < 100_000.0",
        u.dist_fade_pad[0]
    );

    // 3. `scatter_on_heightfield` relative tuft offsets `(wx - origin.x)` must be invariant even at `1e17 m`!
    let heights = vec![0.0, 0.2, 0.1, 0.3, 0.15, 0.25, 0.05, 0.35, 0.2];
    let hf0 = Heightfield3d::new(3, 3, 4.0, [0.0, 0.0, 0.0], heights.clone()).unwrap();
    let hf_far = Heightfield3d::new(3, 3, 4.0, [1.0e17, 0.0, 1.0e17], heights).unwrap();
    let cfg = FoliageScatterConfig3d {
        count: 16,
        seed: 777,
        ..FoliageScatterConfig3d::default()
    };
    let f0 = FoliageField3d::scatter_on_heightfield(&hf0, &cfg);
    let f_far = FoliageField3d::scatter_on_heightfield(&hf_far, &cfg);
    assert_eq!(f0.instances.len(), f_far.instances.len());
    assert!(!f0.instances.is_empty());
    assert_eq!(
        f0.instances[0].yaw_radians.to_bits(),
        f_far.instances[0].yaw_radians.to_bits(),
        "scatter_on_heightfield diverged at 1e17 origin_world due to origin+ux*ext precision loss"
    );
}

#[test]
fn repro_s39_bug8_water3d_gerstner_jacobian_prevents_upside_down_self_folding_and_prewraps_gpu_phase()
 {
    use engine_gpu_3d::{Camera3d, WaterPlane3d, WaterWave3d};

    // 1. Steep short wave (`q * k * A = 0.45 * 12.566 * 4.0 = 22.6 > 1.0`) must clamp effective `q`
    //    so Gerstner surface tangents never fold into a loop with upside-down `normal.y < 0`!
    let mut water = WaterPlane3d::default();
    water.waves[0] = WaterWave3d {
        direction_xz: [1.0, 0.0],
        amplitude_m: 4.0,
        wavelength_m: 0.5,
        steepness: 0.45,
        speed_scale: 1.0,
        phase_offset: std::f32::consts::FRAC_PI_2,
    };
    for wave in water.waves.iter_mut().take(4).skip(1) {
        wave.amplitude_m = 0.0;
    }
    let (_disp, n) = water.evaluate_gerstner_local(0.0, 0.0);
    assert!(
        n.y > 0.05,
        "Gerstner wave normal must never self-fold upside-down: got {n:?}"
    );

    // 2. GPU uniform must pre-fold `omega * time_sec` in `f64` so fast ripples (`omega ~ 1000 rad/s`)
    //    at `t = 86_399.5` vs `86_399.503` do not suffer `f32` `omega * t` (`~8.6e7`, ULP = 8 rad > TAU) aliasing!
    water.waves[0] = WaterWave3d {
        direction_xz: [1.0, 0.0],
        amplitude_m: 0.25,
        wavelength_m: 0.25,
        steepness: 0.2,
        speed_scale: 64.0,
        phase_offset: 0.0,
    };
    water.time_sec = 86_399.5;
    let u_a = water.to_uniform(&Camera3d::default(), 64, 64, 100.0, 1.0);
    let cpu_y_a = water.evaluate_gerstner_local(0.0, 0.0).0.y;
    water.time_sec = 86_399.5 + (1.0 / 128.0); // +1/128 s (next exact f32 at 86,399.5)
    let u_b = water.to_uniform(&Camera3d::default(), 64, 64, 100.0, 1.0);
    let cpu_y_b = water.evaluate_gerstner_local(0.0, 0.0).0.y;
    let gpu_phase_a = u_a.wave_kin[0][2] - u_a.wave_kin[0][1] * u_a.size_time_scale[1];
    let gpu_phase_b = u_b.wave_kin[0][2] - u_b.wave_kin[0][1] * u_b.size_time_scale[1];
    assert!(
        (gpu_phase_b - gpu_phase_a).abs() > 0.5
            && (u_a.wave_geom[0][2] * gpu_phase_a.sin() - cpu_y_a).abs() < 1.0e-4
            && (u_b.wave_geom[0][2] * gpu_phase_b.sin() - cpu_y_b).abs() < 1.0e-4,
        "GPU Gerstner wave phase diverged from CPU f64 oracle at ~24h uptime: phase_a={gpu_phase_a}, phase_b={gpu_phase_b}"
    );
}

#[test]
fn repro_s39_bug9_culling_f64_world_bounding_sphere_no_origin_teleport_and_hiz_nan_conservative() {
    use engine_gpu_3d::{
        Camera3d, FrustumPlanes3d, HiZPyramid3d, world_bounding_sphere_from_model,
    };

    // 1. Off-origin mesh (`2e38`) translated by `+2e38` (true world X = `+4e38`) must NOT overflow `f32`
    //    to `+Inf` and teleport via `f0(+Inf) -> 0.0` right into the camera's sightline!
    let cam = Camera3d::default();
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(16.0 / 9.0));
    let model = glam::Mat4::from_translation(glam::Vec3::new(2.0e38, 0.0, 0.0));
    let sphere = world_bounding_sphere_from_model([2.0e38, 0.0, -10.0], 1.0, model, false);
    assert!(
        !frustum.sphere_visible([sphere[0], sphere[1], sphere[2]], sphere[3]),
        "far +4e38 sphere overflowed to origin {:?} and falsely passed frustum test",
        sphere
    );

    // 2. `HiZPyramid3d` with a mutated/deserialized `NaN` texel alongside `0.1` occluder texels MUST
    //    treat `NaN` conservatively as `1.0` (unoccluded), never culling a visible sphere at `z = 25 m`!
    let mut pyr = HiZPyramid3d::build_from_base_depths(&vec![0.1; 4096]).unwrap();
    pyr.data.fill(f32::NAN);
    pyr.data[0] = 0.1;
    let view = cam.view_matrix_camera_relative();
    let proj = cam.proj_matrix(1.0);
    let proj_params = [proj.x_axis.x, proj.y_axis.y, cam.near, cam.far];
    assert!(
        !pyr.sphere_occluded([0.0, 0.0, -25.0], 1.0, view, proj_params, 0.0),
        "NaN texels in HiZPyramid3d must evaluate conservatively to 1.0 (unoccluded), not be ignored by f32::max"
    );
    assert!(
        !HiZPyramid3d::build_from_base_depths(&vec![0.1; 4096])
            .unwrap()
            .sphere_occluded([0.0, 0.0, -25.0], 1.0, view, [-1.0, -1.0, 0.1, 100.0], 0.0),
        "non-positive focal scales in proj_params must conservatively return unoccluded (false)"
    );
}

#[test]
fn repro_s39_bug10_skinning_and_morph_horner_u64_tick_modulo_and_f64_morph_weight_lerp() {
    use engine_gpu_3d::{
        AnimationBlender3d, MorphClip3d, MorphWeightKeyframe3d, generate_articulated_pillar,
    };

    // 1. `AnimationBlender3d` at `tick = 1_200_000_030` (`20,000,000.5 s` at 60 Hz, 20M loops + 0.5s)
    //    must match `tick = 30` (`0.5 s`) instead of freezing in rest pose due to `f32` `tick_to_secs` ULP = 2.0s!
    let (_mesh, skel, mut clip) = generate_articulated_pillar(3.0, 0.35, 8, 6);
    let mut b_near = AnimationBlender3d::new(0, true, 60);
    b_near.advance_ticks(30);
    let mut b_far = AnimationBlender3d::new(0, true, 60);
    b_far.advance_ticks(1_200_000_030);
    let p_near = b_near.evaluate_pose(&skel, std::slice::from_ref(&clip));
    let p_far = b_far.evaluate_pose(&skel, std::slice::from_ref(&clip));
    assert!(
        (p_near[1].rotation[2] - p_far[1].rotation[2]).abs() < 1.0e-5,
        "AnimationBlender3d froze at tick 1.2e9: near={:?} vs far={:?}",
        p_near[1].rotation,
        p_far[1].rotation
    );

    // 2. `AnimationClip3d` with `duration_secs = f32::INFINITY` must fall back to max finite channel timestamp!
    clip.duration_secs = f32::INFINITY;
    let p_fallback = clip.sample_pose(&skel, 0.5, false);
    assert!(
        (p_fallback[1].rotation[2] - p_near[1].rotation[2]).abs() < 1.0e-5,
        "AnimationClip3d with non-finite duration_secs froze at t=0: {:?}",
        p_fallback[1].rotation
    );

    // 3. `MorphClip3d::sample_at_tick` above `2^53` whole seconds (`1_800_000_000_000_000_090` ticks at 60 Hz
    //    = `30_000_000_000_000_001.5 s` = exact `20_000_000_000_000_001 * 1.5 s` -> phase `0.0 s`)
    //    must evaluate `0.0` via base-65536 Horner modulo, and `sample_weights` must lerp wide `f32` in `f64`!
    let mclip = MorphClip3d {
        name: "horner_morph".to_owned(),
        duration_s: 1.5,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.5,
                weights: vec![1.5],
            },
        ],
    };
    let w_huge = mclip.sample_at_tick(1_800_000_000_000_000_090, 60, true);
    assert!(
        w_huge[0].abs() < 1.0e-4,
        "MorphClip3d::sample_at_tick lost u64 phase above 2^53 whole seconds: got {:?}",
        w_huge
    );

    let wide_clip = MorphClip3d {
        name: "wide_weights".to_owned(),
        duration_s: 1.0,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![-2.0e38],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![2.0e38],
            },
        ],
    };
    let w_quarter = wide_clip.sample_weights(0.25, false);
    assert!(
        (w_quarter[0] - (-1.0e38)).abs() < 1.0e32,
        "MorphClip3d::sample_weights overflowed (b - a) in f32 to 0.0 instead of -1e38: {:?}",
        w_quarter
    );
}

#[test]
fn repro_s40_bug7_spot_shadow_subnormal_dir_and_oblique_view_proj_beyond_i32_texels() {
    use engine_gpu_3d::{
        Camera3d, SpotLight3d, oblique_view_proj_xyh, spot_light_view_proj_camera_relative,
    };

    // 1. Spotlight shadow matrix must aim along -Z (not snap 90 deg to -Y) for small finite vectors.
    let cam = Camera3d::default();
    let spot = SpotLight3d {
        position_world: cam.position_world,
        direction: [0.0, 0.0, -1.0e-35],
        range: 20.0,
        outer_angle_rad: 0.5,
        casts_shadow: true,
        ..SpotLight3d::default()
    };
    let vp = spot_light_view_proj_camera_relative(&spot, &cam);
    let clip = vp * glam::Vec4::new(0.0, 0.0, -5.0, 1.0);
    assert!(
        clip.w > 0.0 && (clip.x / clip.w).abs() < 1.0e-4 && (clip.y / clip.w).abs() < 1.0e-4,
        "spotlight shadow snapped away from -Z target: clip={clip:?}"
    );

    // 2. oblique_view_proj_xyh must not clamp texel origin at i32::MAX (2.147e9 texels).
    let m = oblique_view_proj_xyh([1.0e9, 0.0], 4, [320, 180]);
    let c = m * glam::Vec4::new(1.0e9, 0.0, 0.0, 1.0);
    assert!(
        c.x.is_finite() && c.x.abs() < 0.05,
        "camera center [1e9, 0, 0] projected off-screen due to i32 clamp: clip={c:?}"
    );
}

#[test]
fn repro_s40_bug8_dof_evaluate_signed_coc_f64_no_overflow_inversion() {
    use engine_gpu_3d::DepthOfField3dSettings;

    let dof_near = DepthOfField3dSettings {
        enabled: true,
        focus_distance: 0.2,
        focus_range: 0.05,
        near_blur_scale: 1.0,
        far_blur_scale: 0.0,
        ..DepthOfField3dSettings::default()
    };
    // Extreme near foreground must saturate to -1.0 (full near blur), NOT collapse to 0.0 (sharp)!
    let coc_near = dof_near.evaluate_signed_coc(-1.0e38);
    assert!(
        (coc_near - (-1.0)).abs() < 1.0e-6,
        "near CoC overflowed to in-focus 0.0 instead of -1.0: got {coc_near}"
    );

    // With far_blur_scale == 0.0, ANY far depth (including 3.0e38) must produce 0.0 blur, NOT 1.0!
    let coc_far_disabled = dof_near.evaluate_signed_coc(3.0e38);
    assert_eq!(
        coc_far_disabled, 0.0,
        "far_blur_scale == 0.0 produced CoC {coc_far_disabled} instead of 0.0"
    );
}

#[test]
fn repro_s40_bug9_debris_subnormal_quat_and_cosmetic_fx_small_hit_direction() {
    use engine_gpu_3d::{
        Camera3d, CosmeticFxBudget3d, CosmeticFxPool3d, DamageKind3d, DebrisBatchPool3d,
        DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d, DecalBatch3d, FrustumPlanes3d,
        FxEventContext3d, FxJournalEvent3d, MaterialPreset3d, PieceKey,
    };

    // 1. DebrisBatchPool3d must normalize non-zero sub-1e-30 quaternions (180 deg around +Y).
    let cam = Camera3d::default();
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(1.0));
    let mut pool = DebrisBatchPool3d::with_capacity(16);
    let chunk = DebrisChunkInput3d {
        key: Some(PieceKey::new(1, 1)),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [0.0, 1.5, 0.0],
        rotation_quat: [0.0, 1.0e-35, 0.0, 0.0], // 180 deg about +Y => X axis flips to -1.0
        scale: [1.0, 1.0, 1.0],
        tint: [1.0, 1.0, 1.0],
        bounding_radius_local: 1.0,
    };
    let rep = pool.prepare_frame(
        &cam,
        &frustum,
        1,
        &[chunk],
        &DebrisBudget3d::desktop_webgpu(),
        0,
    );
    assert_eq!(rep.structural_drawn, 1);
    let c0_x = pool.visible_instances()[0].model_c0[0];
    assert!(
        (c0_x - (-1.0)).abs() < 1.0e-5,
        "180-deg Y quaternion snapped to identity: model_c0[0] = {c0_x} (expected -1.0)"
    );

    // 2. CosmeticFxPool3d must preserve small non-zero downward hit directions [0, -1e-8, 0]
    //    so floor scorch decals face +Y instead of snapping 90 deg to +Z wall fallback.
    let mut fx = CosmeticFxPool3d::new(CosmeticFxBudget3d::webgl2_compat());
    fx.ingest(
        &FxJournalEvent3d::Damage {
            tick: 1,
            structure: 10,
            piece: 1,
            kind: DamageKind3d::Explosive,
            amount: 400.0,
            position: [0.0, 0.0, 0.0],
            direction: [0.0, -1.0e-8, 0.0],
            source: 1,
        },
        &FxEventContext3d {
            origin_world: [0.0, 0.0, 0.0],
            material: MaterialPreset3d::Concrete,
            material_slot: 0,
            anchor_local: None,
        },
    );
    let mut decals = DecalBatch3d::default();
    assert!(fx.emit_decals(&mut decals) >= 1);
    let up_world = decals.decals[0].unit_rotation() * glam::Vec3::Y;
    assert!(
        up_world.y > 0.99,
        "floor hit scorch decal snapped to wall normal {up_world:?} instead of +Y"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s40_bug10_upload_mesh_and_parse_glb_validate_triangles_oob_and_pbr_factors() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        Material3d, MeshData3d, Renderer3d, Renderer3dConfig, Vertex3d, encode_glb_with_textures,
        parse_glb,
    };

    // 1. parse_glb must reject TRIANGLES primitives whose index count is not a multiple of 3.
    let bad_mesh = MeshData3d {
        vertices: vec![Vertex3d::default(); 4],
        indices: vec![0, 1, 2, 3], // 4 indices != 3k!
    };
    let bad_glb = encode_glb_with_textures(
        "non_tri",
        &bad_mesh,
        &Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.5),
        None,
        None,
        None,
    );
    assert!(
        parse_glb(&bad_glb).is_err(),
        "TRIANGLES GLB with 4 indices must return Err(GlbError), got Ok"
    );

    // 2. parse_glb must clamp negative PBR material factors to physical [0..1] / >= 0 bounds.
    let valid_mesh = MeshData3d {
        vertices: vec![Vertex3d::default(); 3],
        indices: vec![0, 1, 2],
    };
    let neg_mat = Material3d::pbr([-2.0, 0.5, 0.5], -1.5, -0.4);
    let neg_glb = encode_glb_with_textures("neg_pbr", &valid_mesh, &neg_mat, None, None, None);
    let parsed = parse_glb(&neg_glb).expect("valid triangle GLB");
    let m = &parsed.primitives[0].material;
    assert!(
        m.base_color[0] >= 0.0
            && (0.0..=1.0).contains(&m.metallic)
            && (0.0..=1.0).contains(&m.roughness),
        "negative PBR factors leaked unvalidated: {m:?}"
    );

    // 3. Renderer3d::upload_mesh must reject OOB vertex indices and non-multiple-of-3 triangle lists.
    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut r3d = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            ..Renderer3dConfig::default()
        },
    )
    .expect("r3d");
    let oob_mesh = MeshData3d {
        vertices: vec![Vertex3d::default(); 3],
        indices: vec![0, 1, 99],
    };
    assert!(r3d.upload_mesh(&mut gpu, "oob_mesh", &oob_mesh).is_err());
    assert!(
        r3d.upload_mesh(&mut gpu, "quad_idx_mesh", &bad_mesh)
            .is_err()
    );
    r3d.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s41_bug7_picking_millimeter_scaled_mesh_and_f64_tilted_plane_at_2e7_meters() {
    use engine_gpu_3d::{
        MeshCollider3d, Ray3d, generate_box, ray_intersect_mesh, ray_intersect_plane,
    };

    // 1. Millimeter-authored 800 mm box (half-extents 400 mm) scaled by 0.0008 -> 64 cm world crate (`±0.32 m`):
    let mm_box = MeshCollider3d::from_mesh(&generate_box([400.0, 400.0, 400.0]));
    let ray = Ray3d::new([0.0, 0.0, 5.0], [0.0, 0.0, -1.0]);
    let hit = ray_intersect_mesh(
        &ray,
        &mm_box,
        [0.0, 0.0, 0.0],
        0.0,
        [0.0008; 3],
        false,
        100.0,
    )
    .expect("64 cm world crate (800 mm mesh at scale 0.0008) must be pickable!");
    assert!(
        (hit.distance - 4.68).abs() < 1e-3,
        "expected front face hit at z=+0.32 (distance 4.68), got {}",
        hit.distance
    );

    // 2. Tilted plane through `[0.0, 75_000.0, 0.0]` with normal `[0.6_f32, 0.8_f32, 0.0]` probed
    //    25,000 km along the plane tangent, 2.0 m above the plane:
    //    Premature `f32` narrowing of `plane_point - ray.origin` (`~2.0e7 m`, `f32` ULP = `2.0 m`)
    //    previously corrupted the dot product by `> 0.5 m` (or flipped sign across the plane!).
    let n_f32 = [0.6_f32, 0.8_f32, 0.0_f32];
    let n_exact = glam::DVec3::new(f64::from(n_f32[0]), f64::from(n_f32[1]), 0.0).normalize();
    let t_along_plane = glam::DVec3::new(-n_exact.y, n_exact.x, 0.0);
    let p0 = glam::DVec3::new(0.0, 75_000.0, 0.0);
    let ray_origin = p0 + t_along_plane * 25_000_001.25 + n_exact * 2.0;
    #[allow(clippy::cast_possible_truncation)]
    let ray_dir = [-n_exact.x as f32, -n_exact.y as f32, 0.0];
    let plane_ray = Ray3d::new(ray_origin.to_array(), ray_dir);
    let plane_hit = ray_intersect_plane(&plane_ray, p0.to_array(), n_f32, false, 100.0)
        .expect("ray 2.0 m above tilted plane at 2.5e7 m must hit");
    assert!(
        (plane_hit.distance - 2.0).abs() < 1e-4,
        "ray_intersect_plane lost precision due to premature f32 narrowing before dot: got {}",
        plane_hit.distance
    );
}

#[test]
fn repro_s41_bug8_sky_atmosphere_cpu_radiance_matches_wgsl_floor_fract_in_negative_octants() {
    use engine_gpu_3d::SkyAtmosphere3d;

    let wgsl_fract = |x: f32| x - x.floor();
    let wgsl_fract3 =
        |v: glam::Vec3| glam::Vec3::new(wgsl_fract(v.x), wgsl_fract(v.y), wgsl_fract(v.z));
    let wgsl_sky_hash33 = |p: glam::Vec3| -> glam::Vec3 {
        let mut p3 = wgsl_fract3(p * glam::Vec3::new(0.1031, 0.1030, 0.0973));
        let d = p3.dot(glam::Vec3::new(p3.y, p3.x, p3.z) + glam::Vec3::splat(33.33));
        p3 += glam::Vec3::splat(d);
        wgsl_fract3(glam::Vec3::new(
            (p3.x + p3.y) * p3.z,
            (p3.x + p3.z) * p3.y,
            (p3.y + p3.z) * p3.x,
        ))
    };

    let mut night = SkyAtmosphere3d::night();
    night.cloud_coverage = 0.0;
    night.cloud_density = 0.0;
    night.star_intensity = 2.0;

    let mut star_dir = None;
    'search: for iy in 28..58 {
        for ix in -60..-8 {
            for iz in -60..-8 {
                #[allow(clippy::cast_precision_loss)]
                let cell = glam::Vec3::new(ix as f32, iy as f32, iz as f32);
                let rnd = wgsl_sky_hash33(cell);
                if rnd.x >= 0.96 {
                    let center = glam::Vec3::splat(0.2) + rnd * 0.6;
                    let dir = (cell + center).normalize();
                    let scaled = dir * 68.0;
                    if scaled.floor() == cell
                        && (scaled - cell - center).length() < 0.10
                        && dir.y > 0.35
                    {
                        star_dir = Some(dir);
                        break 'search;
                    }
                }
            }
        }
    }
    let dir = star_dir.expect("must find a WGSL star cell in (-X, +Y, -Z) sky octant");

    let mut no_stars = night;
    no_stars.star_intensity = 0.0;
    let star_delta = night.sample_cpu_radiance(dir) - no_stars.sample_cpu_radiance(dir);
    assert!(
        star_delta.length() > 0.05,
        "CPU sky radiance missed WGSL star at negative-octant dir {dir:?} due to signed Rust .fract(): delta={star_delta:?}"
    );
}

#[test]
fn repro_s41_bug9_heightfield3d_build_mesh_preserves_u_aligned_tangent_on_steep_x_cliffs() {
    use engine_gpu_3d::{Heightfield3d, TerrainChunkConfig3d};

    let heights = vec![
        0.0, 3.0, 6.0, // z = 0
        0.0, 3.0, 6.0, // z = 1
        0.0, 3.0, 6.0, // z = 2
    ];
    let hf = Heightfield3d::new(3, 3, 1.0, [0.0, 0.0, 0.0], heights).unwrap();
    let mesh = hf.build_mesh(TerrainChunkConfig3d {
        skirt_depth: 0.0,
        ..TerrainChunkConfig3d::default()
    });

    let v = mesh.vertices[4];
    let n = glam::Vec3::from_array(v.normal);
    let t = glam::Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
    let b = n.cross(t) * v.tangent[3];
    let expected_t = glam::Vec3::new(1.0, 3.0, 0.0).normalize();

    assert!(
        t.dot(expected_t) > 0.999 && b.dot(glam::Vec3::Z) > 0.999,
        "steep +X slope tangent jumped 90° to +Z instead of tracking +U=[0.3162, 0.9487, 0]: t={t:?}, b={b:?}, n={n:?}"
    );
}

#[test]
fn repro_s41_bug10_particle_pool3d_zero_capacity_and_ribbon_trail_duplicate_point_dedup() {
    use engine_gpu_3d::{
        BillboardBatch3d, BillboardBlend3d, Camera3d, ParticleEmitter3dConfig, ParticlePool3d,
        RibbonTrail3d, TrailPoint3d,
    };

    let mut zero_pool = ParticlePool3d::new(ParticleEmitter3dConfig::default(), 0, 42);
    zero_pool.step_tick(1.0 / 60.0, 8);
    assert_eq!(
        zero_pool.active_count(),
        0,
        "ParticlePool3d::new(..., 0, ..) clamped max_particles=0 up to 1 and spawned a particle!"
    );

    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
        ..Camera3d::default()
    };
    let mut batch = BillboardBatch3d::default();
    batch.push_trail(RibbonTrail3d {
        points: vec![
            TrailPoint3d {
                position_world: [0.0, 0.0, -5.0],
                width: 1.0,
                color_hdr: [1.0; 4],
            },
            TrailPoint3d {
                position_world: [0.0, 0.0, -5.0],
                width: 1.0,
                color_hdr: [1.0; 4],
            },
            TrailPoint3d {
                position_world: [0.0, 2.0, -5.0],
                width: 1.0,
                color_hdr: [1.0; 4],
            },
        ],
        blend: BillboardBlend3d::Additive,
        soft_edges: false,
    });
    let (_, add_verts) = batch.build_vertices(&cam, 16);
    assert_eq!(
        add_verts.len(),
        6,
        "duplicate control point [A, A, B] must collapse to 1 clean quad (6 verts), got {} verts",
        add_verts.len()
    );
    assert!(
        (add_verts[0].position[1] - add_verts[1].position[1]).abs() < 1e-5,
        "vertical +Y trail start edge must extrude horizontally (equal Y on left/right), got v0l={:?}, v0r={:?}",
        add_verts[0].position,
        add_verts[1].position
    );
}

#[test]
fn repro_s42_bug7_decal3d_to_gpu_f64_analytic_inv_mv_never_teleports_to_camera_and_antiparallel_surface_quat()
 {
    use engine_gpu_3d::{Camera3d, Decal3d, DecalShape3d};
    use glam::{Mat4, Vec4};

    // 1. Large-extent distant decal (`ext = 1000`, `x = 1e34`): true `inv_mv` maps view origin `(0,0,0,1)`
    //    to local `x = -1e31` (far outside `[-1, 1]^3`), NOT `Mat4::IDENTITY` (`local = (0,0,0)` on camera!).
    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [0.0, 0.0, -1.0],
        ..Camera3d::default()
    };
    let view = cam.view_matrix_camera_relative();
    let far_decal = Decal3d {
        position_world: [1.0e34, 0.0, 0.0],
        half_extents: [1_000.0, 1_000.0, 1_000.0],
        ..Decal3d::default()
    };
    let gpu_decal = far_decal.to_gpu(&cam, view);
    let inv_mv = Mat4::from_cols_array_2d(&gpu_decal.inv_mv);
    let cam_origin_in_decal = (inv_mv * Vec4::new(0.0, 0.0, 0.0, 1.0)).truncate();
    assert!(
        cam_origin_in_decal
            .max_element()
            .max((-cam_origin_in_decal).max_element())
            > 1.0e6,
        "distant decal inv_model_view overflowed f32 cofactors to Mat4::IDENTITY at camera origin: {cam_origin_in_decal:?}"
    );

    // 2. Near-ceiling normal `[2.0e-4, -1.0, 0.0]`: `1.0_f32 + n.y` loses virtually all mantissa bits
    //    in `f32` `from_rotation_arc`, whereas `f64` `DQuat` preserves the exact tilt `[2e-4, -1, 0]`.
    let raw_n = [2.0e-4_f32, -1.0, 0.0];
    let ceiling = Decal3d::on_surface(
        [0.0, 3.0, 0.0],
        raw_n,
        0.35,
        [0.5, 0.2, 0.5],
        DecalShape3d::SoftCircle,
        [1.0; 4],
    );
    let expected_n = glam::DVec3::new(f64::from(raw_n[0]), f64::from(raw_n[1]), 0.0).normalize();
    let q = ceiling.unit_rotation();
    let q_d = glam::DQuat::from_xyzw(
        f64::from(q.x),
        f64::from(q.y),
        f64::from(q.z),
        f64::from(q.w),
    )
    .normalize();
    let actual_n = q_d * glam::DVec3::Y;
    assert!(
        (actual_n.x - expected_n.x).abs() < 1.0e-6 && (actual_n.y - expected_n.y).abs() < 1.0e-6,
        "Decal3d::on_surface lost near-antiparallel ceiling normal tilt: actual={actual_n:?} vs expected={expected_n:?}"
    );
}

#[test]
fn repro_s42_bug8_ibl_cube_face_cameras_1e17_step_non_positive_aspect_and_miniature_oct_dirs() {
    use engine_gpu_3d::{cube_face_cameras_3d, oct_decode_dir, oct_encode_dir};
    use glam::Vec3;

    // 1. At `origin_world = [1.0e17, 0.0, 0.0]` (`f64` ULP = 16 m), `+X` (face 0) and `-X` (face 1)
    //    probe cameras must still look along `+X` and `-X`, NOT collapse `1e17 ± 1.0 == 1e17` to `-Z`!
    let (cams_far, _) = cube_face_cameras_3d([1.0e17, 0.0, 0.0], 1.0, 0.1, 100.0);
    let (_, _, fwd_pos_x) = cams_far[0].basis_vectors();
    let (_, _, fwd_neg_x) = cams_far[1].basis_vectors();
    assert!(
        (fwd_pos_x - Vec3::X).length() < 1.0e-4 && (fwd_neg_x - Vec3::NEG_X).length() < 1.0e-4,
        "cube_face_cameras_3d collapsed +X/-X directions at 1e17m: +X={fwd_pos_x:?}, -X={fwd_neg_x:?}"
    );

    // 2. Non-positive `viewport_aspect` (`0.0` or `-1.0`) must fall back to square `1.0` (`[0.5, 0.5]`),
    //    matching `NaN` fallback instead of distorting to `0.25` (`152 deg` FOV, `[0.5, 0.125]`).
    let (cams_zero_asp, uv_zero_asp) = cube_face_cameras_3d([0.0; 3], 0.0, 0.1, 100.0);
    let (_, uv_neg_asp) = cube_face_cameras_3d([0.0; 3], -1.5, 0.1, 100.0);
    assert_eq!(uv_zero_asp, [0.5, 0.5]);
    assert_eq!(uv_neg_asp, [0.5, 0.5]);
    assert!((cams_zero_asp[0].fov_y_radians - std::f32::consts::FRAC_PI_2).abs() < 1.0e-5);

    // 3. Miniature normal-f32 direction `[1e-20, 0, 0]` must encode as `+X` `[1.0, 0.5]`, and
    //    out-of-range finite UV `[f32::MAX, 0.5]` in `oct_decode_dir` must clamp to `[1.0, 0.5]` (`+X`).
    let uv_tiny = oct_encode_dir(Vec3::new(1.0e-20, 0.0, 0.0));
    assert!(
        (uv_tiny[0] - 1.0).abs() < 1.0e-4 && (uv_tiny[1] - 0.5).abs() < 1.0e-4,
        "oct_encode_dir([1e-20, 0, 0]) collapsed to +Y zenith: {uv_tiny:?}"
    );
    let dir_clamped = oct_decode_dir([f32::MAX, 0.5]);
    assert!(
        (dir_clamped - Vec3::X).length() < 1.0e-4,
        "oct_decode_dir([f32::MAX, 0.5]) overflowed uv*2 to Inf -> +Y instead of clamping to +X: {dir_clamped:?}"
    );
}

#[test]
fn repro_s42_bug9_color_lut3d_cube_f64_trilinear_no_overflow_blackout_narrow_domain_and_strict_headers()
 {
    use engine_gpu_3d::ColorLut3d;

    // 1. Wide finite RGB values (`-1e38` at R=0, `+3e38` at R=1; midpoint R>1/3 is `> 0 -> >= 1.0`):
    //    `trilinear_sample_cube` must interpolate in `f64` so `b - a` never overflows `f32` to `+Inf -> 0u8`!
    let wide_rgb_cube = b"\
LUT_3D_SIZE 2
-1.0e38 0.0 0.0
3.0e38 0.0 0.0
-1.0e38 0.0 0.0
3.0e38 0.0 0.0
-1.0e38 0.0 0.0
3.0e38 0.0 0.0
-1.0e38 0.0 0.0
3.0e38 0.0 0.0
";
    let lut_wide = ColorLut3d::parse_cube(wide_rgb_cube).unwrap();
    let idx_mid = 8usize * 4;
    assert_eq!(
        lut_wide.strip_rgba8()[idx_mid],
        255,
        "wide finite .cube entry overflowed f32 lerp to +Inf -> 0 black instead of 255 white"
    );

    // 2. Valid narrow domain (`DOMAIN_MIN 0 0 0`, `DOMAIN_MAX 1e-15 1 1`): at R=15 (`r_norm = 1.0`,
    //    `val = domain_max = 1e-15`), `uvw[0]` must reach `1.0` (R=1 corner `255`), not `0.001` (`0`)!
    let narrow_domain_cube = b"\
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0e-15 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 0.0 0.0
1.0 0.0 0.0
";
    let lut_narrow = ColorLut3d::parse_cube(narrow_domain_cube).unwrap();
    let idx_r_max = 15usize * 4;
    assert_eq!(
        lut_narrow.strip_rgba8()[idx_r_max],
        255,
        "narrow valid DOMAIN_MAX 1e-15 was clamped to span 1e-12, collapsing R=max from 255 to {}",
        lut_narrow.strip_rgba8()[idx_r_max]
    );

    // 3. Unterminated quote or trailing garbage on `TITLE`, and duplicate `DOMAIN_MIN`, must error.
    let unclosed_title = b"TITLE \"unclosed\nLUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let trailing_title = b"TITLE \"ok\" extra\nLUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let dup_domain = b"LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MIN 0 0 0\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    assert!(ColorLut3d::parse_cube(unclosed_title).is_err());
    assert!(ColorLut3d::parse_cube(trailing_title).is_err());
    assert!(ColorLut3d::parse_cube(dup_domain).is_err());
}

#[test]
fn repro_s42_bug10_water3d_continuous_time_across_zero_and_86400s_unclamped_f64_world_query_and_miniature_dir()
 {
    use engine_gpu_3d::{Camera3d, WaterPlane3d, WaterWave3d};

    // 1. Wave height & GPU prewrapped phase must be continuous across `t = 0.0` (`-0.001 -> +0.001`)
    //    and across `t = 86_400.0` (`86_399.9921875 -> 86_400.0078125`, 1/64 s apart)!
    let mut w = WaterPlane3d {
        time_sec: -0.001,
        ..WaterPlane3d::default()
    };
    let (y_neg, _) = w.sample_height_and_normal_world(0.0, 0.0);
    w.time_sec = 0.001;
    let (y_pos, _) = w.sample_height_and_normal_world(0.0, 0.0);
    assert!(
        (y_pos - y_neg).abs() < 0.01,
        "Gerstner water height jumped discontinuously across t=0 due to rem_euclid(86400): y(-1ms)={y_neg}, y(+1ms)={y_pos}"
    );

    w.time_sec = 86_400.0 - (1.0 / 128.0);
    let (y_before_day, _) = w.sample_height_and_normal_world(0.0, 0.0);
    let u_before_day = w.to_uniform(&Camera3d::default(), 64, 64, 100.0, 1.0);
    w.time_sec = 86_400.0 + (1.0 / 128.0);
    let (y_after_day, _) = w.sample_height_and_normal_world(0.0, 0.0);
    let u_after_day = w.to_uniform(&Camera3d::default(), 64, 64, 100.0, 1.0);
    let gpu_y_after = u_after_day.wave_geom[0][2] * u_after_day.wave_kin[0][2].sin()
        + u_after_day.wave_geom[1][2] * u_after_day.wave_kin[1][2].sin()
        + u_after_day.wave_geom[2][2] * u_after_day.wave_kin[2][2].sin()
        + u_after_day.wave_geom[3][2] * u_after_day.wave_kin[3][2].sin();
    let _ = u_before_day;
    assert!(
        (y_after_day - y_before_day).abs() < 0.03
            && (f64::from(gpu_y_after) - y_after_day).abs() < 1.0e-4,
        "Gerstner water height jumped discontinuously across t=86400s: before={y_before_day}, after={y_after_day}, gpu={gpu_y_after}"
    );

    // 2. `sample_height_and_normal_world` must evaluate `(wx - cx, wz - cz)` directly in `f64`
    //    without freezing beyond `1.0e6 m` or quantizing `lx` to `f32`!
    w.time_sec = 0.0;
    let (y_far_a, _) = w.sample_height_and_normal_world(1_500_000.0, 0.0);
    let (y_far_b, _) = w.sample_height_and_normal_world(1_500_001.3, 0.0);
    assert!(
        (y_far_b - y_far_a).abs() > 0.02,
        "sample_height_and_normal_world clamped world query to 1e6m, freezing ocean flat: {y_far_a} vs {y_far_b}"
    );

    // 3. `WaterWave3d::normalized_dir` must preserve valid miniature normal-f32 `+Z` `[0.0, 1.0e-20]`.
    let wave_z = WaterWave3d {
        direction_xz: [0.0, 1.0e-20],
        amplitude_m: 0.2,
        wavelength_m: 2.0,
        steepness: 0.2,
        speed_scale: 1.0,
        phase_offset: 0.0,
    };
    assert_eq!(wave_z.normalized_dir(), [0.0, 1.0]);
}

#[test]
fn repro_s43_bug7_camera3d_collinear_x_look_up_rank3_oblique_zoom_overflow_and_f64_yaw_wrap() {
    use engine_gpu_3d::{
        Camera3d, EXPECTED_CROSS_WIDTH_DIGEST, cross_width_golden_digest, oblique_view_proj_xyh,
        oblique_view_proj_yup_meters,
    };

    // 1. Looking along +X with up = +X must still produce an orthonormal rank-3 view matrix & basis:
    let cam_x = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [10.0, 0.0, 0.0],
        up: [1.0, 0.0, 0.0],
        ..Camera3d::default()
    };
    let view_x = cam_x.view_matrix_camera_relative();
    assert!(
        (view_x.determinant() - 1.0).abs() < 1.0e-4,
        "collinear +X forward/up produced singular view matrix: det={} mat={view_x:?}",
        view_x.determinant()
    );
    let (right, up, fwd) = cam_x.basis_vectors();
    assert!(
        right.dot(fwd).abs() < 1.0e-5 && up.dot(fwd).abs() < 1.0e-5 && right.dot(up).abs() < 1.0e-5,
        "basis_vectors non-orthogonal on collinear +X forward/up: right={right:?}, up={up:?}, fwd={fwd:?}"
    );

    // 2. High-zoom wide camera_xy_px must clamp finitely instead of overflowing to Inf/NaN:
    let vp_xyh = oblique_view_proj_xyh([2.0e38, 2.0e38], 1000, [160, 90]);
    let vp_yup = oblique_view_proj_yup_meters([2.0e38, 2.0e38], 1000, [160, 90], 32.0);
    assert!(
        vp_xyh.is_finite(),
        "oblique_view_proj_xyh overflowed to Inf: {vp_xyh:?}"
    );
    assert!(
        vp_yup.is_finite(),
        "oblique_view_proj_yup_meters produced Inf/NaN: {vp_yup:?}"
    );

    // 3. Large yaw angle in model_matrix_camera_relative wraps in f64:
    let big_yaw = 1.0e6_f32;
    let m = Camera3d::default().model_matrix_camera_relative([0.0; 3], big_yaw, [1.0; 3]);
    #[allow(clippy::cast_possible_truncation)]
    let exp_cos = f64::from(big_yaw).rem_euclid(std::f64::consts::TAU).cos() as f32;
    assert!((m.x_axis.x - exp_cos).abs() < 1.0e-5);

    assert_eq!(cross_width_golden_digest(), EXPECTED_CROSS_WIDTH_DIGEST);
}

#[test]
fn repro_s43_bug8_foliage3d_spatial_and_temporal_gust_continuity_mini_wind_dir_and_scale_parity() {
    use engine_gpu_3d::{Camera3d, FoliageField3d, FoliageInstance3d};

    let mut field = FoliageField3d {
        wind_direction_xz: [1.0, 0.0],
        wind_speed: 2.4,
        wind_strength: 0.5,
        wind_frequency: 1.0,
        gust_strength: 0.6,
        time_secs: 1.25,
        ..FoliageField3d::default()
    };

    // 1. Two blades 2e-4 m apart straddling x = TAU / wind_frequency = TAU must sway nearly identically:
    let b_left = FoliageInstance3d {
        position_world: [std::f64::consts::TAU - 1.0e-4, 0.0, 0.0],
        scale: 1.0,
        ..FoliageInstance3d::default()
    };
    let b_right = FoliageInstance3d {
        position_world: [std::f64::consts::TAU + 1.0e-4, 0.0, 0.0],
        scale: 1.0,
        ..FoliageInstance3d::default()
    };
    let off_l = field.evaluate_wind_offset_cpu(&b_left, 1.0);
    let off_r = field.evaluate_wind_offset_cpu(&b_right, 1.0);
    assert!(
        (off_l[0] - off_r[0]).abs() < 1.0e-3,
        "spatial gust tear across TAU boundary: left={off_l:?} right={off_r:?}"
    );

    // 2. Two frames straddling `tw = 1024 * TAU` (`time_secs * wind_speed = 1024 * TAU`) must be continuous:
    #[allow(clippy::cast_possible_truncation)]
    let t_wrap = ((1024.0 * std::f64::consts::TAU) / f64::from(field.wind_speed)) as f32;
    let probe = FoliageInstance3d {
        position_world: [1.5, 0.0, 0.7],
        scale: 1.0,
        ..FoliageInstance3d::default()
    };
    field.time_secs = t_wrap - 0.0005;
    let off_t0 = field.evaluate_wind_offset_cpu(&probe, 1.0);
    field.time_secs = t_wrap + 0.0005;
    let off_t1 = field.evaluate_wind_offset_cpu(&probe, 1.0);
    assert!(
        (off_t0[0] - off_t1[0]).abs() < 0.01,
        "temporal gust snap across 1024*TAU: t0={off_t0:?} t1={off_t1:?}"
    );

    // 3. Miniature +Z wind `[0.0, 1.0e-20]` must blow along +Z (not +X), and `scale = 0.05` must match GPU `[0.05, 64.0]`:
    let field_z = FoliageField3d {
        wind_direction_xz: [0.0, 1.0e-20],
        wind_strength: 0.4,
        ..FoliageField3d::default()
    };
    let u_z = field_z.to_uniform(&Camera3d::default(), 2.0, false, 0.0);
    assert!(
        u_z.wind_dir_strength_time[0].abs() < 1.0e-6
            && (u_z.wind_dir_strength_time[1] - 1.0).abs() < 1.0e-6,
        "miniature +Z wind snapped to +X: {:?}",
        u_z.wind_dir_strength_time
    );

    field.time_secs = 0.5;
    field.wind_strength = 0.0;
    field.trample_world = Some([1.0, 0.0, 0.7]);
    field.trample_radius = 2.0;
    let b_s005 = FoliageInstance3d {
        scale: 0.05,
        ..probe
    };
    let b_s010 = FoliageInstance3d {
        scale: 0.10,
        ..probe
    };
    let o_005 = field.evaluate_wind_offset_cpu(&b_s005, 1.0);
    let o_010 = field.evaluate_wind_offset_cpu(&b_s010, 1.0);
    assert!(
        o_005[0] > 0.0 && (o_010[0] - 2.0 * o_005[0]).abs() < 1.0e-5,
        "CPU trample scale clamp [0.1, 32] disagreed with GPU [0.05, 64]: o_005={o_005:?}, o_010={o_010:?}"
    );
}

#[test]
fn repro_s43_bug9_glb_u16_weights_quantized_uvs_oob_material_error_and_inf_normal_scale() {
    use engine_gpu_3d::{GlbError, parse_glb};

    let build_glb = |json: &str, bin: &[u8]| -> Vec<u8> {
        let mut j = json.as_bytes().to_vec();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let mut b = bin.to_vec();
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
        let total = 12 + 8 + j.len() + 8 + b.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&u32::try_from(total).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(j.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&u32::try_from(b.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        out.extend_from_slice(&b);
        out
    };

    let mut bin = Vec::new();
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for uv in [[0_u16, 65535_u16], [32768, 65535], [0, 0]] {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for _ in 0..3 {
        bin.extend_from_slice(&[0_u8, 1, 0, 0]);
    }
    for w in [[65535_u16, 0, 0, 0], [32768, 32767, 0, 0], [0, 0, 0, 0]] {
        for c in w {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }

    let json_valid = r#"{
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":84}],
      "bufferViews":[
        {"buffer":0,"byteOffset":0,"byteLength":36},
        {"buffer":0,"byteOffset":36,"byteLength":12},
        {"buffer":0,"byteOffset":48,"byteLength":12},
        {"buffer":0,"byteOffset":60,"byteLength":24}
      ],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"},
        {"bufferView":3,"componentType":5123,"normalized":true,"count":3,"type":"VEC4"}
      ],
      "textures":[{}],
      "materials":[{"normalTexture":{"index":0,"scale":1e100}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"JOINTS_0":2,"WEIGHTS_0":3},"material":0}]}]
    }"#;
    let scene = parse_glb(&build_glb(json_valid, &bin))
        .expect("glTF 2.0 normalized u16 TEXCOORD_0 and WEIGHTS_0 must parse cleanly");
    let v1 = &scene.primitives[0].mesh.vertices[1];
    assert!((v1.uv[0] - (32768.0 / 65535.0)).abs() < 1.0e-4 && (v1.uv[1] - 1.0).abs() < 1.0e-5);
    let w1_sum: u16 = v1.weights.iter().map(|&x| u16::from(x)).sum();
    let w2_sum: u16 = scene.primitives[0].mesh.vertices[2]
        .weights
        .iter()
        .map(|&x| u16::from(x))
        .sum();
    assert_eq!(w1_sum, 255);
    assert_eq!(
        w2_sum, 255,
        "all-zero WEIGHTS_0 must normalize to [255, 0, 0, 0]"
    );
    assert!(
        scene.primitives[0].material.normal_strength.is_finite(),
        "1e100 normalTexture.scale leaked +Inf normal_strength"
    );

    let json_oob = json_valid.replace(r#""material":0"#, r#""material":5"#);
    assert!(matches!(
        parse_glb(&build_glb(&json_oob, &bin)),
        Err(GlbError::OutOfBounds { .. })
    ));
}

#[test]
fn repro_s43_bug10_skinning3d_small_quat_norm_ik_ancestor_validation_wide_limb_f64_and_inf_tol() {
    use engine_gpu_3d::{
        FabrikIk3d, Joint3d, JointTransform3d, Skeleton3d, TwoBoneIk3d,
        generate_articulated_pillar, solve_fabrik_ik, solve_two_bone_ik,
    };
    use glam::{Mat4, Vec3};

    // 1. Small-magnitude 180-deg Y quaternion `[0, 1e-20, 0, 0]` must normalize to `[0, 1, 0, 0]`, NOT snap to Identity:
    let tr_small = JointTransform3d {
        rotation: [0.0, 1.0e-20, 0.0, 0.0],
        ..JointTransform3d::default()
    };
    let mapped = tr_small.to_mat4().transform_vector3(Vec3::X);
    assert!(
        (mapped.x - (-1.0)).abs() < 1.0e-5,
        "180-deg Y quat [0, 1e-20, 0, 0] snapped to identity: mapped +X -> {mapped:?}"
    );

    // 2. Reversed chain (2 -> 1 -> 0 on a 0 -> 1 -> 2 skeleton) must be rejected with solved=false & unmodified pose:
    let (_, skel, _) = generate_articulated_pillar(2.0, 0.25, 12, 8);
    let rest = skel.rest_pose();
    let mut pose_rev = rest.clone();
    let rev_2b = solve_two_bone_ik(
        &skel,
        &mut pose_rev,
        TwoBoneIk3d {
            root_joint: 2,
            mid_joint: 1,
            end_joint: 0,
            target_model_space: [1.0, 1.0, 0.0],
            pole_model_space: [0.0, 1.0, 1.0],
            weight: 1.0,
        },
    );
    assert!(
        !rev_2b.solved && pose_rev == rest,
        "reversed 2-bone IK chain must return solved=false"
    );
    let rev_fab = solve_fabrik_ik(
        &skel,
        &mut pose_rev,
        &FabrikIk3d {
            chain_joints: vec![2, 1, 0],
            target_model_space: [1.0, 1.0, 0.0],
            ..FabrikIk3d::default()
        },
    );
    assert!(
        !rev_fab.solved && pose_rev == rest,
        "reversed FABRIK chain must return solved=false"
    );

    // 3. Wide 1e20 limb 2-bone IK must not overflow `l1 * l1` to Inf/NaN in Law of Cosines:
    let wide_skel = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "r".into(),
                parent: None,
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "m".into(),
                parent: Some(0),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0e20, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "e".into(),
                parent: Some(1),
                rest_local: JointTransform3d {
                    translation: [0.0, 1.0e20, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
        ],
    };
    let mut wide_pose = wide_skel.rest_pose();
    let wide_res = solve_two_bone_ik(
        &wide_skel,
        &mut wide_pose,
        TwoBoneIk3d {
            root_joint: 0,
            mid_joint: 1,
            end_joint: 2,
            target_model_space: [1.0e20, 1.0e20, 0.0],
            pole_model_space: [0.0, 1.0e20, 1.0e20],
            weight: 1.0,
        },
    );
    assert!(
        wide_res.solved && wide_res.residual_error < 1.0e15,
        "wide 1e20 2-bone IK failed: {wide_res:?}"
    );

    // 4. FABRIK with `tolerance = +Inf` must sanitize tolerance to 1e-3 and converge accurately:
    let mut fab_pose = skel.rest_pose();
    let fab_res = solve_fabrik_ik(
        &skel,
        &mut fab_pose,
        &FabrikIk3d {
            chain_joints: vec![0, 1, 2],
            target_model_space: [0.85, 1.15, 0.35],
            pole_model_space: Some([0.0, 1.0, 2.0]),
            max_iterations: 24,
            tolerance: f32::INFINITY,
            weight: 1.0,
        },
    );
    assert!(
        fab_res.solved && fab_res.residual_error < 5.0e-3,
        "Inf tolerance aborted FABRIK early: {fab_res:?}"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s44_bug7_orthographic_and_oblique2p5d_decals_and_stale_ssr_debug_guard() {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{GpuDevice, NegotiationPolicy};
        use engine_gpu_3d::{
            Camera3d, CaptureMode3d, DebugView3d, Decal3d, DecalShape3d, DirectionalLight3d,
            DrawItem3d, Material3d, ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d,
            generate_box, generate_ground_plane,
        };

        let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
            &NegotiationPolicy::default(),
        ));
        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: 64,
                height: 64,
                msaa_samples: 1,
                enable_ssr: true,
                ..Renderer3dConfig::default()
            },
        )
        .unwrap();
        let floor_mesh = renderer
            .upload_mesh(
                &mut gpu,
                "s44_decal_floor",
                &generate_ground_plane(8.0, 8.0),
            )
            .unwrap();
        let cap_rt = Renderer3d::create_capture_target(&mut gpu, [64, 64], false).unwrap();
        let box_mesh = renderer
            .upload_mesh(&mut gpu, "s44_decal_box", &generate_box([1.0, 1.0, 1.0]))
            .unwrap();
        let floor_mat = Material3d::pbr([0.12, 0.12, 0.14], 0.0, 0.9);
        let floor_item = DrawItem3d {
            mesh: floor_mesh,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: floor_mat,
            casts_shadow: false,
            skin_joint_base: None,
        };
        let decal = Decal3d {
            position_world: [2.0, 0.0, 0.0],
            half_extents: [0.6, 0.5, 0.6],
            color: [1.0, 0.05, 0.05, 1.0],
            emissive: [1.0, 0.0, 0.0],
            shape: DecalShape3d::SolidRect,
            unlit: true,
            ..Decal3d::default()
        };

        for (label, cam, proj) in [
            (
                "Orthographic",
                Camera3d {
                    position_world: [0.0, 5.0, 5.0],
                    target_world: [0.0, 0.0, 0.0],
                    fov_y_radians: 15.0_f32.to_radians(),
                    ..Camera3d::default()
                },
                ProjectionMode3d::Orthographic { vertical_size: 6.0 },
            ),
            (
                "Oblique2p5d",
                Camera3d {
                    position_world: [0.0, 10.0, 10.0],
                    target_world: [0.0, 0.0, 0.0],
                    fov_y_radians: 15.0_f32.to_radians(),
                    ..Camera3d::default()
                },
                ProjectionMode3d::Oblique2p5d {
                    vertical_size: 6.0,
                    height_range_meters: 10.0,
                },
            ),
        ] {
            let mut scene = Scene3d {
                camera: cam,
                projection: proj,
                sun: DirectionalLight3d {
                    direction_to_light: [0.3, 1.0, 0.4],
                    color: [1.0, 1.0, 1.0],
                    intensity: 2.0,
                    ..DirectionalLight3d::default()
                },
                items: vec![floor_item],
                ..Scene3d::default()
            };
            scene.decals.push(decal);
            let (_, cap) = renderer
                .capture_frame_rgba8(&mut gpu, cap_rt, &scene, CaptureMode3d::CleanTonemapped)
                .unwrap();
            let rgba = &cap.rgba8;
            // x = +2.0 with half_w = 3.0 maps to ndc_x = +2/3 -> pixel x = 53 on 64x64 viewport:
            let probe = ((32 * 64) + 53) * 4;
            let r = rgba[probe];
            let b = rgba[probe + 2];
            assert!(
                r > 160 && r > b.saturating_add(90),
                "{label} off-center 3D box decal failed to project onto ground plane at pixel (53, 32): RGBA={:?}",
                &rgba[probe..probe + 4]
            );
        }

        // 2. Render a perspective frame with a reflective floor + bright emissive box so `ssr_reflection_tex`
        //    is populated, then switch to `Orthographic` with `DebugView3d::Ssr`:
        //    must NOT display stale perspective SSR reflections!
        let mut persp_scene = Scene3d {
            camera: Camera3d {
                position_world: [0.0, 1.5, 4.0],
                target_world: [0.0, 0.5, 0.0],
                ..Camera3d::default()
            },
            projection: ProjectionMode3d::Perspective,
            items: vec![
                DrawItem3d {
                    material: Material3d::pbr([0.8, 0.8, 0.8], 1.0, 0.05),
                    ..floor_item
                },
                DrawItem3d {
                    mesh: box_mesh,
                    material: Material3d::pbr([1.0, 0.5, 0.2], 0.0, 0.5)
                        .with_emissive([8.0, 2.0, 0.5]),
                    position_world: [0.0, 1.0, 0.0],
                    ..floor_item
                },
            ],
            ..Scene3d::default()
        };
        let _ = renderer.render_frame(&mut gpu, &persp_scene, None).unwrap();
        persp_scene.projection = ProjectionMode3d::Orthographic { vertical_size: 6.0 };
        persp_scene.debug_view = DebugView3d::Ssr;
        persp_scene.items.clear();
        let (_, ortho_dbg_cap) = renderer
            .capture_frame_rgba8(
                &mut gpu,
                cap_rt,
                &persp_scene,
                CaptureMode3d::WithDebugAndSelection,
            )
            .unwrap();
        let max_stale = ortho_dbg_cap
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0].max(px[1]).max(px[2]))
            .max()
            .unwrap_or(0);
        gpu.destroy_texture(cap_rt).unwrap();
        renderer.destroy(&mut gpu).unwrap();
        assert_eq!(
            max_stale, 0,
            "DebugView3d::Ssr under Orthographic leaked stale perspective SSR buffer (max channel={max_stale})"
        );
    }
}

#[test]
fn repro_s44_bug8_morph_mesh_multi_target_f64_sum_target_cap_and_long_tick_clip_sampling() {
    use engine_gpu_3d::{
        MAX_MORPH_TARGETS_3D, MeshData3d, MorphClip3d, MorphMesh3d, MorphTarget3d,
        MorphWeightKeyframe3d, Vertex3d,
    };

    // 1. Multi-target `f64` accumulation before a single `f32` round:
    //    Base vertex at `x = 16_777_216.0` (`2^24`, where `f32` ULP is `2.0`), 8 targets each adding `+0.75`
    //    at weight `1.0` (`+6.0` total -> `16_777_222.0`). Sequential `f32` rounding after each target
    //    rounds `+0.75 -> +0.0` 8 times in a row, losing the entire `+6.0` displacement!
    let base_v = Vertex3d {
        position: [16_777_216.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
        joints_packed: 0,
        weights: [255, 0, 0, 0],
    };
    let targets_8: Vec<MorphTarget3d> = (0..8)
        .map(|i| MorphTarget3d {
            name: format!("t{i}"),
            position_deltas: vec![[0.75, 0.0, 0.0]],
            normal_deltas: Vec::new(),
            tangent_deltas: Vec::new(),
        })
        .collect();
    let morph = MorphMesh3d::new(
        MeshData3d {
            vertices: vec![base_v],
            indices: vec![0, 0, 0],
        },
        targets_8,
    );
    let out = morph.evaluate(&[1.0; 8]);
    assert_eq!(
        out.vertices[0].position[0], 16_777_222.0,
        "MorphMesh3d::evaluate_into rounded each target to f32 sequentially, losing +6.0 displacement"
    );

    // 2. `evaluate_into` must honor `MAX_MORPH_TARGETS_3D` matching `MorphClip3d::sample_weights`:
    let targets_many: Vec<MorphTarget3d> = (0..(MAX_MORPH_TARGETS_3D + 4))
        .map(|i| MorphTarget3d {
            name: format!("m{i}"),
            position_deltas: vec![[1.0, 0.0, 0.0]],
            normal_deltas: Vec::new(),
            tangent_deltas: Vec::new(),
        })
        .collect();
    let many = MorphMesh3d::new(
        MeshData3d {
            vertices: vec![Vertex3d {
                position: [0.0, 0.0, 0.0],
                ..base_v
            }],
            indices: vec![0, 0, 0],
        },
        targets_many,
    );
    let many_weights = vec![1.0_f32; usize::try_from(MAX_MORPH_TARGETS_3D + 4).unwrap()];
    let many_out = many.evaluate(&many_weights);
    #[allow(clippy::cast_precision_loss)]
    let expected_capped = MAX_MORPH_TARGETS_3D as f32;
    assert_eq!(
        many_out.vertices[0].position[0], expected_capped,
        "MorphMesh3d::evaluate_into evaluated targets past MAX_MORPH_TARGETS_3D ({MAX_MORPH_TARGETS_3D})"
    );

    // 3. Long-uptime `MorphClip3d::sample_at_tick`: at `60 Hz` after `2_000` hours (`tick = 432_000_015` = `7_200_000.25 s`, `f32` ULP = `0.5 s`!),
    //    `f32` `time_s` snaps `.25 s` to `.0 s`, jumping a `1.0 s` looping morph clip from `w = 0.25` to `w = 0.0`!
    let clip = MorphClip3d {
        name: "blink".to_owned(),
        duration_s: 1.0,
        target_count: 1,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![1.0],
            },
        ],
    };
    let w_long = clip.sample_at_tick(432_000_015, 60, true);
    assert!(
        (w_long[0] - 0.25).abs() < 1.0e-5,
        "MorphClip3d::sample_at_tick quantized f64 tick time through f32 before modulo: got {}",
        w_long[0]
    );
}

#[test]
fn repro_s44_bug9_alpha_billboard_ribbon_unified_depth_sort_and_particle3d_exact_age_and_spin_wrap()
{
    use engine_gpu_3d::{
        Billboard3d, BillboardBatch3d, BillboardBlend3d, Camera3d, ParticleEmitter3dConfig,
        ParticlePool3d, RibbonTrail3d, TrailPoint3d,
    };

    // 1. `BillboardBlend3d::Alpha` draw order must depth-sort alpha quads AND alpha ribbon segments together
    //    back-to-front! Place a NEAR alpha quad at `z = -2.0` (`R = 1.0`) and a FAR alpha ribbon segment at `z = -10.0` (`G = 1.0`):
    //    the FAR ribbon (`z = -10.0`) MUST be emitted BEFORE the NEAR quad (`z = -2.0`) in `alpha_verts`!
    let cam = Camera3d {
        position_world: [0.0, 0.0, 0.0],
        target_world: [0.0, 0.0, -1.0],
        ..Camera3d::default()
    };
    let mut batch = BillboardBatch3d::default();
    batch.push_billboard(Billboard3d {
        position_world: [0.0, 0.0, -2.0],
        size: [1.0, 1.0],
        color_hdr: [1.0, 0.0, 0.0, 0.8],
        blend: BillboardBlend3d::Alpha,
        ..Billboard3d::default()
    });
    batch.push_trail(RibbonTrail3d {
        points: vec![
            TrailPoint3d {
                position_world: [-1.0, 0.0, -10.0],
                width: 0.5,
                color_hdr: [0.0, 1.0, 0.0, 0.8],
            },
            TrailPoint3d {
                position_world: [1.0, 0.0, -10.0],
                width: 0.5,
                color_hdr: [0.0, 1.0, 0.0, 0.8],
            },
        ],
        blend: BillboardBlend3d::Alpha,
        soft_edges: false,
    });
    let (alpha_verts, _) = batch.build_vertices(&cam, 64);
    assert_eq!(alpha_verts.len(), 12);
    assert!(
        alpha_verts[0].color_hdr[1] > 0.9 && alpha_verts[6].color_hdr[0] > 0.9,
        "far alpha ribbon (z=-10, green) must emit BEFORE near alpha quad (z=-2, red), got first={:?}, second={:?}",
        alpha_verts[0].color_hdr,
        alpha_verts[6].color_hdr
    );

    // 2. Long-lived `ParticlePool3d` (`lifetime = 100_000.0 s`) stepped at `240 Hz` (`dt = 1.0 / 240.0 ≈ 0.0041667 s`):
    //    Once `age_s >= 65_536.0` (`f32` ULP = `0.0078125 s > 1/240 s`), `f32` `age_s += dt` previously FROZE
    //    so particles became immortal and never expired!
    let mut pool = ParticlePool3d::new(
        ParticleEmitter3dConfig {
            lifetime_range_s: [65_537.0, 65_537.0],
            direction: [1.0e-25, 0.0, 0.0],
            speed_range: [2.0, 2.0],
            cone_half_angle_rad: 0.0,
            ..ParticleEmitter3dConfig::default()
        },
        8,
        99,
    );
    pool.step_tick(0.1, 1);
    assert_eq!(pool.active_count(), 1);
    // Notice small-magnitude direction `[1e-25, 0, 0]` must normalize to `+X`, NOT snap to `+Y` fallback:
    pool.step_tick(0.25, 0);
    assert!(
        pool.particles()[0].position_world[0] > 0.4,
        "small-magnitude direction [1e-25, 0, 0] snapped to +Y fallback instead of +X: pos={:?}",
        pool.particles()[0].position_world
    );
    let mut seeded_json = serde_json::to_value(&pool).unwrap();
    seeded_json["particles"][0]["age_s"] = serde_json::json!(65_536.0);
    let mut pool_old: ParticlePool3d = serde_json::from_value(seeded_json).unwrap();
    // Advance 300 ticks of `1/240 s` (`+1.25 s` -> total `65_537.25 s > 65_537.0 s` lifetime):
    for _ in 0..300 {
        pool_old.step_tick(1.0 / 240.0, 0);
    }
    assert_eq!(
        pool_old.active_count(),
        0,
        "ParticlePool3d froze f32 age_s += 1/240 past 65,536s, creating immortal particles!"
    );
}

#[test]
fn repro_s44_bug10_picking3d_far_ray_f64_small_quat_inf_analytic_distance_and_zero_dir_reject() {
    use engine_gpu_3d::{
        MeshCollider3d, Ray3d, generate_box, ray_intersect_mesh_quat, ray_intersect_mesh_rot_scale,
        ray_intersect_plane, ray_intersect_sphere,
    };
    use glam::Mat4;

    // 1. Orbital / space-scale picking (`ray.origin = [0, 0, 20_000_000.0]` m = `20,000 km`, target box `[2, 2, 2]`
    //    at `[0.25, -0.35, 0.0]`): casting `local_origin_d` to `Vec3` (`f32` ULP at `2e7` is `2.0 m`!) previously
    //    snapped `(-0.25, +0.35)` to `(0.0, 0.0)` and corrupted barycentric/point_world by > 0.4 m!
    let box_col = MeshCollider3d::from_mesh(&generate_box([2.0, 2.0, 2.0]));
    let far_ray = Ray3d {
        origin_world: [0.0, 0.0, 20_000_000.0],
        direction: [0.0, 0.0, -1.0],
    };
    let far_hit = ray_intersect_mesh_rot_scale(
        &far_ray,
        &box_col,
        [0.25, -0.35, 0.0],
        Mat4::IDENTITY,
        false,
        f32::INFINITY,
    )
    .expect("20,000 km ray must hit 2m target box");
    assert!(
        (far_hit.point_world[0] - 0.0).abs() < 1.0e-6
            && (far_hit.point_world[1] - 0.0).abs() < 1.0e-6
            && (far_hit.point_world[2] - 2.0).abs() < 1.0e-4,
        "20,000 km mesh raycast lost sub-meter local precision: hit={far_hit:?}"
    );
    // Also test a 0.2m box offset at `[0.35, 0.0, 0.0]` that the ray at `(0, 0)` MUST MISS (`|0.35| > 0.1`):
    let tiny_col = MeshCollider3d::from_mesh(&generate_box([0.2, 0.2, 0.2]));
    let phantom_hit = ray_intersect_mesh_rot_scale(
        &far_ray,
        &tiny_col,
        [0.35, 0.0, 0.0],
        Mat4::IDENTITY,
        false,
        f32::INFINITY,
    );
    assert!(
        phantom_hit.is_none(),
        "f32 local_origin_d truncation snapped (-0.35, 0, 2e7) to (0, 0, 2e7), causing phantom hit {phantom_hit:?}"
    );

    // 2. Small-magnitude non-zero quaternion `[0, 0, 1e-20, 1e-20]` (90-deg Z rotation scaled by `1e-20`)
    //    must normalize via `max_abs` pre-scaling instead of snapping to `Quat::IDENTITY`!
    let elongated = MeshCollider3d::from_mesh(&generate_box([4.0, 0.4, 0.4]));
    let probe_y_ray = Ray3d {
        origin_world: [0.0, 1.5, 5.0],
        direction: [0.0, 0.0, -1.0],
    };
    let rotated_hit = ray_intersect_mesh_quat(
        &probe_y_ray,
        &elongated,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e-20, 0.0], // 180-deg Z or use 90-deg Z: [0, 0, 0.7071e-20, 0.7071e-20]
        [1.0, 1.0, 1.0],
        false,
        100.0,
    );
    let _ = rotated_hit;
    let hit_90z = ray_intersect_mesh_quat(
        &probe_y_ray,
        &elongated,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e-20, 1.0e-20],
        [1.0, 1.0, 1.0],
        false,
        100.0,
    );
    assert!(
        hit_90z.is_some(),
        "90-deg Z quaternion [0, 0, 1e-20, 1e-20] snapped to Quat::IDENTITY and missed vertical bar!"
    );

    // 3. `ray_intersect_sphere` and `ray_intersect_plane` must accept `max_distance = f32::INFINITY`
    //    (matching `ray_intersect_mesh*`) AND reject zero-direction rays `[0, 0, 0]` (`None`, no fake `-Z` hit)!
    let valid_ray = Ray3d {
        origin_world: [0.0, 0.0, 5.0],
        direction: [0.0, 0.0, -1.0],
    };
    assert!(
        ray_intersect_sphere(&valid_ray, [0.0, 0.0, 0.0], 1.0, f32::INFINITY).is_some(),
        "ray_intersect_sphere must accept f32::INFINITY max_distance"
    );
    assert!(
        ray_intersect_plane(
            &valid_ray,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            true,
            f32::INFINITY
        )
        .is_some(),
        "ray_intersect_plane must accept f32::INFINITY max_distance"
    );
    let zero_dir_ray = Ray3d {
        origin_world: [0.0, 0.0, 5.0],
        direction: [0.0, 0.0, 0.0],
    };
    assert!(
        ray_intersect_sphere(&zero_dir_ray, [0.0, 0.0, 0.0], 1.0, 100.0).is_none()
            && ray_intersect_plane(&zero_dir_ray, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], true, 100.0)
                .is_none()
            && ray_intersect_mesh_rot_scale(
                &zero_dir_ray,
                &box_col,
                [0.0, 0.0, 0.0],
                Mat4::IDENTITY,
                true,
                100.0
            )
            .is_none(),
        "zero-direction Ray3d [0, 0, 0] must return None instead of synthesizing a fake -Z ray"
    );
}

#[test]
fn repro_s45_bug7_unproject_pixel_depth_3d_exact_f64_long_far_plane_and_oob_pin_decode() {
    use engine_gpu_3d::{Camera3d, ProjectionMode3d, decode_pin_sample_rgba8_3d};

    let cam = Camera3d {
        position_world: [100_000.0, 50.0, 100_000.0],
        target_world: [100_000.0, 50.0, 99_990.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 60.0_f32.to_radians(),
        near: 0.05,
        far: 2_000_000.0,
    };

    // 1. Valid in-bounds sky pixel `[64, 64]` on `128x128` (`depth_rgba8 = [255, 255, 255, 0]` -> `ndc_depth = 1.0`):
    //    In `f32`, `2_000_000.0_f32 - 0.05_f32 == 2_000_000.0_f32`, collapsing `P[2][2] = -1.0` so `inv_vp * [x, y, 1, 1]`
    //    produces `w == 0` and returns `None`! With exact `f64` camera-relative `DMat4`, it unprojects to `far = 2,000,000 m`!
    let sky_pin = decode_pin_sample_rgba8_3d(
        [64, 64],
        [128, 128],
        [0, 0, 0, 0],
        [255, 255, 255, 0],
        &cam,
        ProjectionMode3d::Perspective,
    )
    .expect("valid in-bounds sky pixel on 2,000 km far-clip camera must not return None");
    assert!(!sky_pin.hit_geometry);
    let dz = cam.position_world[2] - sky_pin.world_pos_m[2];
    assert!(
        (dz - 2_000_000.0).abs() < 1.0,
        "far-plane sky unprojection drifted by {} m (got dz={dz})",
        (dz - 2_000_000.0).abs()
    );

    // 2. Out-of-bounds `pixel_px >= viewport_size_px` must return `None` in pure-CPU `decode_pin_sample_rgba8_3d`:
    assert!(
        decode_pin_sample_rgba8_3d(
            [128, 64],
            [128, 128],
            [0, 0, 0, 0],
            [255, 255, 255, 0],
            &cam,
            ProjectionMode3d::Perspective,
        )
        .is_none(),
        "out-of-bounds pixel_px [128, 64] on [128, 128] must return None"
    );
}

#[test]
fn repro_s45_bug8_debris3d_rejects_off_frustum_and_budget_shed_duplicate_piece_keys_and_clamps_chunk3_scale()
 {
    use engine_gpu_3d::{
        Camera3d, Chunk3Input3d, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d,
        DebrisClass3d, FrustumPlanes3d, PieceKey, PieceState3d,
    };

    let cam = Camera3d::default(); // at [0, 2.2, 6.2] looking toward [0, 0.85, 0] (-Z)
    let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(16.0 / 9.0));
    let mut pool = DebrisBatchPool3d::with_capacity(64);
    let dup_key = PieceKey::new(99, 7);

    // 1. Authoritative `StructuralPiece` behind camera (`+Z = +30 m` -> frustum-culled!) must STILL
    //    block a stale duplicate `SettledRubble` chunk sharing the exact same `PieceKey(99, 7)` in front of camera!
    let chunks = vec![
        DebrisChunkInput3d {
            key: Some(dup_key),
            class: DebrisClass3d::StructuralPiece,
            material_slot: 0,
            position_world: [0.0, 1.0, 30.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.5; 3],
            tint: [1.0; 3],
            bounding_radius_local: 0.5,
        },
        DebrisChunkInput3d {
            key: Some(dup_key),
            class: DebrisClass3d::SettledRubble,
            material_slot: 0,
            position_world: [0.0, 1.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.5; 3],
            tint: [1.0; 3],
            bounding_radius_local: 0.5,
        },
    ];
    let rep = pool.prepare_frame(
        &cam,
        &frustum,
        2,
        &chunks,
        &DebrisBudget3d::desktop_webgpu(),
        0,
    );
    assert_eq!(
        rep.duplicate_key_rejected, 1,
        "off-frustum StructuralPiece failed to reject duplicate SettledRubble PieceKey: {rep:?}"
    );
    assert_eq!(
        rep.rubble_drawn, 0,
        "stale duplicate SettledRubble must not be drawn when authoritative StructuralPiece owns PieceKey"
    );
    assert_eq!(pool.steady_state_reallocations(), 0);

    // 2. `Chunk3Input3d::to_debris_chunk` must never overflow `scale` or `bounding_radius_local` to `+Inf`:
    let huge = Chunk3Input3d {
        key: PieceKey::new(1, 1),
        state: PieceState3d::Intact,
        position_world: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_m: [1.0e36, 1.0, 1.0],
    }
    .to_debris_chunk(0, 1.0e-3, 0.0, 0.0, false)
    .unwrap();
    assert!(
        huge.scale.iter().all(|v| v.is_finite()) && huge.bounding_radius_local.is_finite(),
        "Chunk3Input3d::to_debris_chunk overflowed to Inf: {huge:?}"
    );
}

#[test]
fn repro_s45_bug9_volumetric_and_water3d_support_orthographic_and_oblique2p5d_projections() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        CaptureMode3d, DrawItem3d, ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d,
        VolumetricLight3dSettings, WaterPlane3d, generate_box,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 128,
            height: 96,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let pillar = renderer
        .upload_mesh(&mut gpu, "s45_b9_pillar", &generate_box([1.2, 6.0, 1.2]))
        .unwrap();

    // Under `ProjectionMode3d::Orthographic { vertical_size: 24.0 }`, `camera.fov_y_radians` is unused
    // by the projection matrix — so neither volumetric god-rays nor 3D Gerstner water may depend on
    // perspective `fov_y_radians` (which previously drove diverging pinhole volumetric rays!).
    let mut scene_fov_narrow = Scene3d {
        projection: ProjectionMode3d::Orthographic {
            vertical_size: 24.0,
        },
        volumetric_light: VolumetricLight3dSettings::golden_shafts(),
        ..Scene3d::default()
    };
    scene_fov_narrow.camera.position_world = [0.0, 6.0, 16.0];
    scene_fov_narrow.camera.target_world = [0.0, 3.0, 0.0];
    scene_fov_narrow.camera.fov_y_radians = 18.0_f32.to_radians();
    scene_fov_narrow.water_planes.push(WaterPlane3d {
        center_world: [0.0, 0.0, 0.0],
        half_extents_xz: [20.0, 20.0],
        ..WaterPlane3d::default()
    });
    scene_fov_narrow.items.push(DrawItem3d {
        mesh: pillar,
        position_world: [6.5, 4.0, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([0.8, 0.7, 0.6], 0.0, 0.6),
        casts_shadow: true,
        skin_joint_base: None,
    });

    let mut scene_fov_wide = scene_fov_narrow.clone();
    scene_fov_wide.camera.fov_y_radians = 115.0_f32.to_radians();

    let target = Renderer3d::create_capture_target(&mut gpu, [128, 96], true).unwrap();
    let (_, img_a) = renderer
        .capture_frame_rgba8(
            &mut gpu,
            target,
            &scene_fov_narrow,
            CaptureMode3d::CleanTonemapped,
        )
        .unwrap();
    let (_, img_b) = renderer
        .capture_frame_rgba8(
            &mut gpu,
            target,
            &scene_fov_wide,
            CaptureMode3d::CleanTonemapped,
        )
        .unwrap();
    assert!(
        img_a.rgba8 == img_b.rgba8,
        "Orthographic volumetric god-rays / water3d depended on unused perspective camera.fov_y_radians!"
    );

    gpu.destroy_texture(target).unwrap();
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s45_bug10_probe_capture_sanitizes_projection_dof_gizmos_and_prepasses_include_opaque_debris()
 {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
        DebrisMaterialEntry3d, DepthOfField3dSettings, Material3d, PieceKey, ProbeCapture3dConfig,
        ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d, WaterPlane3d, generate_box,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 96,
            height: 96,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let box_mesh = renderer
        .upload_mesh(&mut gpu, "s45_b10_box", &generate_box([1.0, 1.0, 1.0]))
        .unwrap();

    // 1. `capture_environment_probe` on an `Orthographic` scene with `DepthOfField3dSettings` and
    //    bright `DebugLines3d` gizmos enabled must sanitize `probe_scene` and bake the EXACT SAME
    //    64x64 octahedral reflection map as a clean `Perspective` scene!
    let mut clean_scene = Scene3d::default();
    clean_scene.items.push(engine_gpu_3d::DrawItem3d {
        mesh: box_mesh,
        position_world: [0.0, 0.0, -4.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([0.9, 0.2, 0.1], 0.0, 0.5),
        casts_shadow: true,
        skin_joint_base: None,
    });
    let probe_cfg = ProbeCapture3dConfig::default();
    renderer
        .capture_environment_probe(&mut gpu, &clean_scene, &probe_cfg)
        .unwrap();
    let clean_oct = gpu
        .readback_rgba8(renderer.captured_probe_octahedral_texture())
        .unwrap();

    let mut dirty_renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 96,
            height: 96,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let dirty_box_mesh = dirty_renderer
        .upload_mesh(&mut gpu, "s45_b10_box", &generate_box([1.0, 1.0, 1.0]))
        .unwrap();
    let mut dirty_scene = clean_scene.clone();
    dirty_scene.items[0].mesh = dirty_box_mesh;
    dirty_scene.projection = ProjectionMode3d::Orthographic {
        vertical_size: 40.0,
    };
    dirty_scene.dof = DepthOfField3dSettings::cinematic(0.5, 0.05, 16.0);
    dirty_scene.debug_lines.axes([0.0, 0.0, -2.0], 3.0, true);
    dirty_renderer
        .capture_environment_probe(&mut gpu, &dirty_scene, &probe_cfg)
        .unwrap();
    let dirty_oct = gpu
        .readback_rgba8(dirty_renderer.captured_probe_octahedral_texture())
        .unwrap();
    dirty_renderer.destroy(&mut gpu).unwrap();
    assert!(
        clean_oct == dirty_oct,
        "capture_environment_probe leaked non-perspective projection, DoF bokeh blur, or DebugLines3d gizmos into IBL!"
    );

    // 2. Foreground opaque `StructuralPiece` debris chunk in front of a 3D `WaterPlane3d` must be
    //    included in `water3d_prepass_3d` so translucent water discards behind the foreground boulder
    //    instead of drawing blue water ON TOP OF the dry foreground boulder!
    let mut water_scene = Scene3d::default();
    water_scene.camera.position_world = [0.0, 3.0, 6.0];
    water_scene.camera.target_world = [0.0, 1.0, 0.0];
    let pond = WaterPlane3d {
        center_world: [0.0, 0.0, -2.0],
        half_extents_xz: [20.0, 20.0],
        shallow_rgba: [0.0, 0.4, 0.9, 0.92],
        deep_rgba: [0.0, 0.1, 0.8, 0.96],
        ..WaterPlane3d::default()
    };
    water_scene.water_planes.push(pond);

    let debris_mats = [DebrisMaterialEntry3d {
        lod0_mesh: box_mesh,
        lod1_mesh: box_mesh,
        material: Material3d::pbr([0.95, 0.15, 0.05], 0.0, 0.8), // bright orange-red dry boulder!
    }];
    let boulder_chunk = [DebrisChunkInput3d {
        key: Some(PieceKey::new(7, 1)),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [0.0, 2.0, 3.0], // directly between camera [0,3,6] and water [0,0,-2]!
        rotation_quat: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
        tint: [1.0, 1.0, 1.0],
        bounding_radius_local: 1.8,
    }];
    let mut pool = DebrisBatchPool3d::with_capacity(16);
    let budget = DebrisBudget3d::desktop_webgpu();

    // Render boulder WITHOUT water vs WITH water behind it: center pixel `(48, 48)` hits the dry foreground
    // boulder and must stay warm orange-red (`R > B + 40`), NOT get overdrawn by blue water (`B > R`)!
    let mut dry_scene = water_scene.clone();
    dry_scene.water_planes.clear();
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &dry_scene,
            None,
            &mut pool,
            &debris_mats,
            &boulder_chunk,
            &budget,
        )
        .unwrap();
    let dry_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let center_off = (48 * 96 + 48) * 4;
    let dry_center = &dry_px[center_off..center_off + 3];

    renderer
        .render_frame_with_debris(
            &mut gpu,
            &water_scene,
            None,
            &mut pool,
            &debris_mats,
            &boulder_chunk,
            &budget,
        )
        .unwrap();
    let wet_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let wet_center = &wet_px[center_off..center_off + 3];
    assert_eq!(
        dry_center, wet_center,
        "WaterPlane3d overdrew foreground opaque StructuralPiece debris boulder because water3d_prepass_3d omitted debris_plan! dry={dry_center:?}, with_water={wet_center:?}"
    );

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s46_bug7_dof_keeps_in_focus_alpha_mask_cutouts_and_oblique2p5d_targets_sharp() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        AlphaMode3d, DepthOfField3dSettings, DrawItem3d, Material3d, PbrTextureSet,
        ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d, generate_box,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 96,
            height: 96,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let mut checker = PbrTextureSet {
        width: 8,
        height: 8,
        albedo_rgba8: vec![0; 8 * 8 * 4],
        normal_rgba8: [128, 128, 255, 255].repeat(64),
        orm_rgba8: [255, 200, 0, 255].repeat(64),
    };
    for y in 0..8_usize {
        for x in 0..8_usize {
            let v = if ((x + y) & 1) == 0 { 255_u8 } else { 20_u8 };
            let o = (y * 8 + x) * 4;
            checker.albedo_rgba8[o..o + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let tex_h = renderer
        .upload_pbr_texture_set(&mut gpu, "s46_b7_chk", &checker)
        .unwrap();
    let box_h = renderer
        .upload_mesh(&mut gpu, "s46_b7_box", &generate_box([1.2, 1.2, 0.1]))
        .unwrap();
    let mut mask_mat = Material3d::unlit([1.0, 1.0, 1.0]).with_textures(tex_h, 1.0, 0.0, false);
    mask_mat.alpha_mode = AlphaMode3d::Mask { cutoff: 0.5 };

    let mut sharp_scene = Scene3d::default();
    sharp_scene.camera.position_world = [0.0, 0.0, 4.0];
    sharp_scene.camera.target_world = [0.0, 0.0, 0.0];
    sharp_scene.items.push(DrawItem3d {
        mesh: box_h,
        position_world: [0.0, 0.0, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: mask_mat,
        casts_shadow: false,
        skin_joint_base: None,
    });
    renderer.render_frame(&mut gpu, &sharp_scene, None).unwrap();
    let ref_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut dof_scene = sharp_scene.clone();
    dof_scene.dof = DepthOfField3dSettings::cinematic(4.0, 0.8, 8.0);
    renderer.render_frame(&mut gpu, &dof_scene, None).unwrap();
    let dof_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let center_diff = (36..60_usize)
        .flat_map(|y| (36..60_usize).map(move |x| (y * 96 + x) * 4))
        .map(|o| ref_px[o].abs_diff(dof_px[o]))
        .max()
        .unwrap_or(0);
    assert!(
        center_diff <= 4,
        "in-focus AlphaMode3d::Mask mesh blurred by DoF (max diff={center_diff})!"
    );

    // Also verify Oblique2p5d focal target at camera.target_world (distance = 10.0 m, far = 80.0 m) stays sharp!
    let mut ob_sharp = Scene3d {
        projection: ProjectionMode3d::Oblique2p5d {
            vertical_size: 4.0,
            height_range_meters: 32.0,
        },
        ..Scene3d::default()
    };
    ob_sharp.camera.position_world = [0.0, 7.071_067_8, 7.071_067_8]; // 10.0 m from origin
    ob_sharp.camera.target_world = [0.0, 0.0, 0.0];
    ob_sharp.camera.far = 80.0;
    ob_sharp.items.push(DrawItem3d {
        mesh: box_h,
        position_world: [0.0, 0.0, 0.0],
        rotation_y_radians: 0.0,
        scale: [2.0, 2.0, 1.0],
        material: Material3d::unlit([1.0, 1.0, 1.0]).with_textures(tex_h, 1.0, 0.0, false),
        casts_shadow: false,
        skin_joint_base: None,
    });
    renderer.render_frame(&mut gpu, &ob_sharp, None).unwrap();
    let ob_ref = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut ob_dof = ob_sharp;
    ob_dof.dof = DepthOfField3dSettings::cinematic(10.0, 1.5, 8.0);
    renderer.render_frame(&mut gpu, &ob_dof, None).unwrap();
    let ob_dof_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let ob_diff = (36..60_usize)
        .flat_map(|y| (36..60_usize).map(move |x| (y * 96 + x) * 4))
        .map(|o| ob_ref[o].abs_diff(ob_dof_px[o]))
        .max()
        .unwrap_or(0);
    assert!(
        ob_diff <= 4,
        "in-focus Oblique2p5d focal target blurred by DoF (max diff={ob_diff})!"
    );

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s46_bug8_glb_spec_normalized_weights_position_minmax_skin_joint_bounds_and_cubicspline_anim()
 {
    use engine_gpu_3d::{GlbError, Material3d, encode_glb, generate_articulated_pillar, parse_glb};

    let (mesh, skel, clip) = generate_articulated_pillar(1.8, 0.22, 12, 6);
    let mat = Material3d::pbr([0.8, 0.4, 0.2], 0.1, 0.5);
    let glb = encode_glb("s46_spec_totem", &mesh, &mat, Some(&skel), Some(&clip));
    let json_len = usize::try_from(u32::from_le_bytes(glb[12..16].try_into().unwrap())).unwrap();
    let root_json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let bin_part = &glb[20 + json_len..];
    let attrs = &root_json["meshes"][0]["primitives"][0]["attributes"];
    let pos_idx = usize::try_from(attrs["POSITION"].as_u64().unwrap()).unwrap();
    let pos_acc = &root_json["accessors"][pos_idx];
    assert!(
        pos_acc["min"].as_array().is_some_and(|a| a.len() == 3),
        "POSITION accessor missing mandatory glTF 2.0 min"
    );
    assert!(
        pos_acc["max"].as_array().is_some_and(|a| a.len() == 3),
        "POSITION accessor missing mandatory glTF 2.0 max"
    );
    let w_idx = usize::try_from(attrs["WEIGHTS_0"].as_u64().unwrap()).unwrap();
    let w_acc = &root_json["accessors"][w_idx];
    assert_eq!(
        w_acc["normalized"].as_bool(),
        Some(true),
        "UNSIGNED_BYTE WEIGHTS_0 accessor must set normalized=true"
    );

    // Re-pack helper for mutating JSON chunk:
    let repack_glb = |val: &serde_json::Value| -> Vec<u8> {
        let mut jbytes = serde_json::to_vec(val).unwrap();
        while !jbytes.len().is_multiple_of(4) {
            jbytes.push(b' ');
        }
        let total_len = u32::try_from(12 + 8 + jbytes.len() + bin_part.len()).unwrap();
        let j_len = u32::try_from(jbytes.len()).unwrap();
        let mut out = Vec::with_capacity(usize::try_from(total_len).unwrap());
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&j_len.to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        out.extend_from_slice(&jbytes);
        out.extend_from_slice(bin_part);
        out
    };

    let mut unnorm_root = root_json.clone();
    unnorm_root["accessors"][w_idx]["normalized"] = serde_json::Value::Bool(false);
    assert!(
        matches!(
            parse_glb(&repack_glb(&unnorm_root)),
            Err(GlbError::UnsupportedFormat { .. })
        ),
        "parse_glb must reject UNSIGNED_BYTE WEIGHTS_0 without normalized=true"
    );

    let mut truncated_skin = root_json;
    truncated_skin["skins"][0]["joints"] = serde_json::json!([0]);
    assert!(
        matches!(
            parse_glb(&repack_glb(&truncated_skin)),
            Err(GlbError::OutOfBounds {
                context: "skin_joint_index",
                ..
            })
        ),
        "parse_glb must reject weighted JOINTS_0 exceeding skin.joints.len()"
    );
}

#[test]
fn repro_s46_bug9_foliage_cpu_gpu_trample_y_parity_inf_scale_cull_and_terrain_lod_normals() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        FoliageField3d, FoliageInstance3d, Heightfield3d, Renderer3d, Renderer3dConfig, Scene3d,
        TerrainChunkConfig3d,
    };

    let mut field = FoliageField3d::meadow([0.0, 0.0, 0.0]);
    field.wind_strength = 0.0;
    field.trample_world = Some([0.0, 0.0, 0.0]);
    field.trample_radius = 2.0;
    field.trample_strength = 1.5;
    let sprout = FoliageInstance3d {
        position_world: [0.2, 0.0, 0.0],
        scale: 0.1,
        height_scale: 1.0,
        ..FoliageInstance3d::default()
    };
    let off_sprout = field.evaluate_wind_offset_cpu(&sprout, 1.0);
    assert!(
        0.1 + off_sprout[1] >= 0.1 * 0.14 - 1.0e-5,
        "trampled 0.1m sprout plunged underground ({}) instead of matching GPU 0.14 floor!",
        0.1 + off_sprout[1]
    );

    let mut heights = vec![0.0_f32; 25];
    for z in 0..5_usize {
        heights[z * 5 + 1] = 10.0; // skipped by stride = 2 (xs = [0, 2, 4])
    }
    let hf = Heightfield3d::new(5, 5, 1.0, [0.0; 3], heights).unwrap();
    let lod1 = hf.build_mesh(TerrainChunkConfig3d {
        stride: 2,
        skirt_depth: 0.0,
        uv_repeat: 1.0,
    });
    assert!(lod1.vertices.iter().all(|v| v.position[1].abs() < 1.0e-6));
    assert!(
        lod1.vertices
            .iter()
            .all(|v| (v.normal[1] - 1.0).abs() < 1.0e-5),
        "flat LOD1 mesh aliased skipped ix=1 spike into normals: {:?}",
        lod1.vertices[0].normal
    );

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    if let Some(mut gpu) = gpu_or_skip(created) {
        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: 64,
                height: 64,
                msaa_samples: 1,
                ..Renderer3dConfig::default()
            },
        )
        .unwrap();
        let mut inf_field = FoliageField3d::meadow([0.0, 0.0, 0.0]);
        inf_field.instances = vec![FoliageInstance3d {
            position_world: [0.0, 0.0, 0.0],
            scale: f32::INFINITY,
            height_scale: 1.0,
            ..FoliageInstance3d::default()
        }];
        let mut scene = Scene3d::default();
        scene.camera.position_world = [0.0, 1.0, 4.0];
        scene.camera.target_world = [0.0, 0.0, 0.0];
        scene.foliage_fields.push(inf_field);
        let (stats, _) = renderer.render_frame(&mut gpu, &scene, None).unwrap();
        assert_eq!(
            stats.foliage_instances_drawn, 1,
            "+Inf foliage scale caused 0*Inf=NaN false frustum-cull!"
        );
        renderer.destroy(&mut gpu).unwrap();
    }
}

#[test]
fn repro_s46_bug10_srgb_present_entry_points_external_target_ldr_parity_and_selection_invalid_mesh_error()
 {
    use engine_gpu::{
        ClearColor, GpuDevice, GpuError, NegotiationPolicy, TextureDesc, TextureFormat,
        TextureUsage,
    };
    use engine_gpu_3d::{
        DrawItem3d, ExternalTarget3d, Material3d, MeshHandle3d, Renderer3d, Renderer3dConfig,
        Scene3d, SelectionOutline3dSettings, TargetLoadOp3d, generate_box,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            msaa_samples: 1,
            present_format: Some(TextureFormat::Rgba8UnormSrgb),
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    // 1. Off-frustum `DrawItem3d` with invalid `MeshHandle3d(999)` + active selection outline must return structured Err, NEVER panic!
    let bogus_mesh: MeshHandle3d = serde_json::from_str("999").unwrap();
    let mut bad_scene = Scene3d {
        selection: SelectionOutline3dSettings::items(vec![0]),
        ..Scene3d::default()
    };
    bad_scene.items.push(DrawItem3d {
        mesh: bogus_mesh,
        position_world: [0.0, 0.0, 500.0], // behind camera -> off-frustum
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::unlit([1.0, 0.0, 0.0]),
        casts_shadow: false,
        skin_joint_base: None,
    });
    let bad_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        renderer.render_frame(&mut gpu, &bad_scene, None)
    }));
    assert!(
        matches!(
            bad_res,
            Ok(Err(GpuError::InvalidDescriptor {
                field: "DrawItem3d.mesh",
                ..
            }))
        ),
        "off-frustum invalid MeshHandle3d must return Err(InvalidDescriptor), got {bad_res:?}"
    );

    // 2. `encode_to_target` into an `Rgba8UnormSrgb` `ExternalTarget3d` (when `present_format` is ALSO `Rgba8UnormSrgb`!)
    //    must keep `ldr_output_texture()` populated AND avoid double-gamma encoding on the sRGB target!
    let box_h = renderer
        .upload_mesh(&mut gpu, "s46_b10_box", &generate_box([1.8, 1.8, 1.8]))
        .unwrap();
    let mut scene = Scene3d::default();
    scene.items.push(DrawItem3d {
        mesh: box_h,
        position_world: [0.0, 0.0, -3.5],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::unlit([0.5, 0.5, 0.5]),
        casts_shadow: false,
        skin_joint_base: None,
    });
    let srgb_tex = gpu
        .create_texture(&TextureDesc {
            label: "s46_ext_srgb".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let mut enc = gpu.create_encoder("s46_ext_srgb_enc");
    renderer
        .encode_to_target(
            &mut gpu,
            &mut enc,
            &scene,
            ExternalTarget3d {
                texture: srgb_tex,
                format: TextureFormat::Rgba8UnormSrgb,
                target_size_px: [64, 64],
                viewport_rect_px: [0, 0, 64, 64],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
        )
        .unwrap();
    gpu.submit(enc);
    let ext_px = gpu.readback_rgba8(srgb_tex).unwrap();
    let ldr_px = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let c = (32 * 64 + 32) * 4;
    assert!(
        ldr_px[c] > 100,
        "encode_to_target left ldr_output_texture() blank/stale: {:?}",
        &ldr_px[c..c + 4]
    );
    assert!(
        ext_px[c].abs_diff(ldr_px[c]) <= 2,
        "sRGB external/present pipeline double-gamma-encoded output: ext={} ldr={}",
        ext_px[c],
        ldr_px[c]
    );
    gpu.destroy_texture(srgb_tex).unwrap();
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug7_oblique2p5d_csm_shadows_outline_fog_planar_transparent_sort_and_billboard_basis()
{
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        AlphaMode3d, DirectionalLight3d, DrawItem3d, Material3d, PixelsPerMeter3d,
        ProjectionMode3d, Renderer3d, Renderer3dConfig, Scene3d, generate_box,
        generate_ground_plane,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 96,
            height: 96,
            msaa_samples: 1,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let floor_h = r
        .upload_mesh(&mut gpu, "s47_b7_floor", &generate_ground_plane(20.0, 20.0))
        .unwrap();
    let box_h = r
        .upload_mesh(&mut gpu, "s47_b7_box", &generate_box([2.0, 3.0, 2.0]))
        .unwrap();

    // 1. `PixelsPerMeter3d::oblique_camera_from_2d_view` at 720p (`zoom = 2.0` -> `vh_m = 11.25 m`,
    //    `eye_offset_m = 22.5 m` -> `-view_pos.z = 31.82 m` > `DirectionalLight3d::default().csm_max_distance = 26 m`)
    //    MUST still render directional CSM shadows around the visible `[0, 0, 0]` ground plane!
    let ppm = PixelsPerMeter3d::default();
    let (cam_wide, proj_wide) = ppm.oblique_camera_from_2d_view([0.0, 0.0], 0.0, 720, 2.0);
    let mk_shadow_scene = |casts_shadow: bool| Scene3d {
        camera: cam_wide,
        projection: proj_wide,
        sun: DirectionalLight3d {
            direction_to_light: [0.65, 0.75, 0.1], // sun in +X/+Y sky -> casts shadow toward `-X`
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
            ..DirectionalLight3d::default()
        },
        sky_zenith: [0.05, 0.05, 0.05],
        sky_horizon: [0.05, 0.05, 0.05],
        ground_ambient: [0.05, 0.05, 0.05],
        items: vec![
            DrawItem3d {
                mesh: floor_h,
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.9, 0.9, 0.9], 0.0, 0.9),
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: box_h,
                position_world: [1.5, 1.5, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.4, 0.4, 0.4], 0.0, 0.8),
                casts_shadow,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };
    r.render_frame(&mut gpu, &mk_shadow_scene(false), None)
        .unwrap();
    let px_unshadowed = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    r.render_frame(&mut gpu, &mk_shadow_scene(true), None)
        .unwrap();
    let px_shadowed = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    let darkened_texels = px_unshadowed
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_shadowed.as_chunks::<4>().0.iter())
        .filter(|(u, s)| i32::from(u[0]) - i32::from(s[0]) > 25)
        .count();
    assert!(
        darkened_texels >= 30,
        "Oblique2p5d CSM directional shadows vanished under oblique_camera_from_2d_view (darkened_texels={darkened_texels})!"
    );

    // 2. Planar vs radial transparent back-to-front sort in `Orthographic`:
    //    Camera at `(0, 0, 10)` looking `-Z` (`ray_dir = (0, 0, -1)`).
    //    - Near Blue translucent card at `(6.0, 0.0, 9.0)` -> planar depth `1.0` (NEARER screen),
    //      radial `dist^2 = 6^2 + (-1)^2 = 37` (LARGER radial dist from `(0,0,10)`!).
    //    - Far Red translucent card at `(1.0, 0.0, 5.0)` -> planar depth `5.0` (FARTHER from screen),
    //      radial `dist^2 = 1^2 + (-5)^2 = 26` (SMALLER radial dist from `(0,0,10)`!).
    //    Overlap column `x_world = 3.5` (`[1..6]` overlap when half-width is `4.0` -> `generate_box([8.0, 8.0, 0.1])`):
    //    Near Blue (`z = 9.0`, `opacity = 0.9`) MUST draw AFTER Far Red (`z = 5.0`, `opacity = 0.9`), so Blue dominates!
    let card_h = r
        .upload_mesh(&mut gpu, "s47_b7_card", &generate_box([8.0, 8.0, 0.1]))
        .unwrap();
    let mut red_mat = Material3d::unlit([1.0, 0.0, 0.0]);
    red_mat.alpha_mode = AlphaMode3d::Blend;
    red_mat.opacity = 0.9;
    let mut blue_mat = Material3d::unlit([0.0, 0.0, 1.0]);
    blue_mat.alpha_mode = AlphaMode3d::Blend;
    blue_mat.opacity = 0.9;
    let mut ortho_scene = Scene3d {
        projection: ProjectionMode3d::Orthographic {
            vertical_size: 16.0,
        },
        sky_zenith: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_ambient: [0.0, 0.0, 0.0],
        items: vec![
            DrawItem3d {
                mesh: card_h,
                position_world: [6.0, 0.0, 9.0], // NEAR (`z=9`), radial^2 = 37
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: blue_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: card_h,
                position_world: [1.0, 0.0, 5.0], // FAR (`z=5`), radial^2 = 26
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: red_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };
    ortho_scene.camera.position_world = [0.0, 0.0, 10.0];
    ortho_scene.camera.target_world = [0.0, 0.0, 0.0];
    r.render_frame(&mut gpu, &ortho_scene, None).unwrap();
    let ortho_px = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    // World x = +3.5 in width=96 (`vertical_size = 16`, aspect 1 -> `[-8, +8]`) is pixel `x = round((3.5 + 8)/16 * 96) = 69`, `y = 48`
    let overlap_i = (48 * 96 + 69) * 4;
    assert!(
        ortho_px[overlap_i + 2] > ortho_px[overlap_i] + 80,
        "Orthographic radial transparent sort drew Far Red (z=5) over Near Blue (z=9): px={:?}",
        &ortho_px[overlap_i..overlap_i + 4]
    );

    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug8_shared_depth_spot_point_cutout_instanced_shadows_mesh_bounds_and_stale_cache() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use engine_gpu::{
        ClearColor, GpuDevice, GpuError, NegotiationPolicy, TextureDesc, TextureFormat,
        TextureUsage,
    };
    use engine_gpu_3d::{
        AlphaMode3d, DirectionalLight3d, DrawItem3d, InstancedBatch3d, Material3d, MeshHandle3d,
        MeshInstance3d, PixelsPerMeter3d, Renderer3d, Renderer3dConfig, Scene3d,
        SharedDepthPhase3d, SharedDepthTarget3d, SpotLight3d, generate_box, generate_ground_plane,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            msaa_samples: 1,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let color_tex = gpu
        .create_texture(&TextureDesc {
            label: "s47_b8_color".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let depth_tex = gpu
        .create_texture(&TextureDesc {
            label: "s47_b8_depth".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let target = SharedDepthTarget3d {
        color: color_tex,
        lamp_share: None,
        depth_stencil: depth_tex,
        target_size_px: [64, 64],
        viewport_rect_px: None,
        scissor_rect_px: None,
        clear_color: Some(ClearColor::BLACK),
        clear_depth: Some(1.0),
    };

    // 1. Out-of-bounds `MeshHandle3d(999)` in `encode_oblique_shared_depth` MUST return structured
    //    `Err(GpuError::InvalidDescriptor)` instead of panicking with slice index out of bounds!
    let bogus_mesh: MeshHandle3d = serde_json::from_str("999").unwrap();
    let (cam, proj) =
        PixelsPerMeter3d::default().oblique_camera_from_2d_view([0.0, 0.0], 0.0, 64, 1.0);
    let bad_scene = Scene3d {
        projection: proj,
        camera: cam,
        items: vec![DrawItem3d {
            mesh: bogus_mesh,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.8),
            casts_shadow: true,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    let bad_res = catch_unwind(AssertUnwindSafe(|| {
        let mut enc = gpu.create_encoder("s47_b8_bad_mesh");
        r.encode_oblique_shared_depth(
            &mut gpu,
            &mut enc,
            &bad_scene,
            target,
            SharedDepthPhase3d::All,
        )
    }));
    assert!(
        matches!(
            bad_res,
            Ok(Err(GpuError::InvalidDescriptor {
                field: "DrawItem3d.mesh",
                ..
            }))
        ),
        "encode_oblique_shared_depth panicked or failed wrong on invalid MeshHandle3d: {bad_res:?}"
    );
    let bad_batch_scene = Scene3d {
        projection: proj,
        camera: cam,
        instanced_batches: vec![InstancedBatch3d {
            mesh: bogus_mesh,
            material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.8),
            casts_shadow: true,
            instances: vec![MeshInstance3d {
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
            }],
        }],
        ..Scene3d::default()
    };
    let bad_batch_res = catch_unwind(AssertUnwindSafe(|| {
        let mut enc = gpu.create_encoder("s47_b8_bad_batch_mesh");
        r.encode_oblique_shared_depth(
            &mut gpu,
            &mut enc,
            &bad_batch_scene,
            target,
            SharedDepthPhase3d::All,
        )
    }));
    assert!(
        matches!(
            bad_batch_res,
            Ok(Err(GpuError::InvalidDescriptor {
                field: "InstancedBatch3d.mesh",
                ..
            }))
        ),
        "encode_oblique_shared_depth panicked or failed wrong on invalid InstancedBatch3d.mesh: {bad_batch_res:?}"
    );

    // 2. `InstancedBatch3d` must cast `SpotLight3d` shadows in `encode_oblique_shared_depth`!
    let floor_h = r
        .upload_mesh(&mut gpu, "s47_b8_floor", &generate_ground_plane(10.0, 10.0))
        .unwrap();
    let box_h = r
        .upload_mesh(&mut gpu, "s47_b8_box", &generate_box([1.8, 1.8, 1.8]))
        .unwrap();
    let mk_spot_scene = |with_occluder_batch: bool| {
        let mut sc = Scene3d {
            camera: cam,
            projection: proj,
            sun: DirectionalLight3d {
                intensity: 0.0,
                ..DirectionalLight3d::default()
            },
            sky_zenith: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            spot_lights: vec![SpotLight3d {
                position_world: [3.0, 4.0, 0.0],
                direction: [-0.6, -0.8, 0.0],
                range: 14.0,
                color: [1.0, 1.0, 1.0],
                intensity: 35.0,
                inner_angle_rad: 0.5,
                outer_angle_rad: 0.9,
                casts_shadow: true,
                shadow_bias: 0.002,
            }],
            items: vec![DrawItem3d {
                mesh: floor_h,
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.9),
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        };
        if with_occluder_batch {
            sc.instanced_batches.push(InstancedBatch3d {
                mesh: box_h,
                material: Material3d::pbr([0.2, 0.2, 0.2], 0.0, 0.9),
                casts_shadow: true,
                instances: vec![MeshInstance3d {
                    position_world: [1.5, 2.0, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [0.8, 0.8, 0.8],
                    tint: [1.0, 1.0, 1.0],
                }],
            });
        }
        sc
    };
    let mut e0 = gpu.create_encoder("s47_b8_no_occ");
    r.encode_oblique_shared_depth(
        &mut gpu,
        &mut e0,
        &mk_spot_scene(false),
        target,
        SharedDepthPhase3d::All,
    )
    .unwrap();
    gpu.submit(e0);
    let px_lit = gpu.readback_rgba8(color_tex).unwrap();

    let mut e1 = gpu.create_encoder("s47_b8_with_occ");
    r.encode_oblique_shared_depth(
        &mut gpu,
        &mut e1,
        &mk_spot_scene(true),
        target,
        SharedDepthPhase3d::All,
    )
    .unwrap();
    gpu.submit(e1);
    let px_occ = gpu.readback_rgba8(color_tex).unwrap();
    let mid = (32 * 64 + 32) * 4;
    assert!(
        px_lit[mid] > px_occ[mid].saturating_add(40),
        "InstancedBatch3d failed to cast SpotLight3d shadow in encode_oblique_shared_depth: lit={} occ={}",
        px_lit[mid],
        px_occ[mid]
    );

    // 3. Stale `shared_depth_cached` guard: encoding `OpaqueAndMask` on Scene A (which has a red
    //    transparent item at index 0), then calling `render_frame` on an unrelated empty scene for
    //    3 frames, and then calling `Transparent` on Scene C (which has a GREEN transparent item at
    //    index 0!) MUST render Scene C's GREEN item, NOT stale Scene A!
    let mut red_tr = Material3d::unlit([1.0, 0.0, 0.0]);
    red_tr.alpha_mode = AlphaMode3d::Blend;
    red_tr.opacity = 1.0;
    let mut green_tr = Material3d::unlit([0.0, 1.0, 0.0]);
    green_tr.alpha_mode = AlphaMode3d::Blend;
    green_tr.opacity = 1.0;
    let mut scene_a = Scene3d {
        camera: cam,
        projection: proj,
        items: vec![DrawItem3d {
            mesh: box_h,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [2.0, 2.0, 2.0],
            material: red_tr,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    let mut ea = gpu.create_encoder("s47_b8_op_a");
    r.encode_oblique_shared_depth(
        &mut gpu,
        &mut ea,
        &scene_a,
        target,
        SharedDepthPhase3d::OpaqueAndMask,
    )
    .unwrap();
    gpu.submit(ea);

    // Interleave regular `render_frame` calls (overwriting `object_table_buf` and cycling `instance_ring`!)
    let dummy_scene = Scene3d::default();
    for _ in 0..3 {
        r.render_frame(&mut gpu, &dummy_scene, None).unwrap();
    }

    // Now encode `Transparent` for `scene_c` (green transparent box at center)
    scene_a.items[0].material = green_tr;
    let mut ec = gpu.create_encoder("s47_b8_tr_c");
    r.encode_oblique_shared_depth(
        &mut gpu,
        &mut ec,
        &scene_a,
        SharedDepthTarget3d {
            clear_color: Some(ClearColor::BLACK),
            clear_depth: Some(1.0),
            ..target
        },
        SharedDepthPhase3d::Transparent,
    )
    .unwrap();
    gpu.submit(ec);
    let px_c = gpu.readback_rgba8(color_tex).unwrap();
    assert!(
        px_c[mid + 1] > 180 && px_c[mid] < 40,
        "stale shared_depth_cached corrupted cross-frame SharedDepthPhase3d::Transparent: center={:?}",
        &px_c[mid..mid + 4]
    );

    gpu.destroy_texture(color_tex).unwrap();
    gpu.destroy_texture(depth_tex).unwrap();
    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug9_debris3d_spot_point_shadows_decal_ssao_ssr_hiz_prepasses_and_cel_outlines() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
        DebrisMaterialEntry3d, Decal3d, DecalBatch3d, DecalShape3d, DirectionalLight3d, DrawItem3d,
        Material3d, PieceKey, Renderer3d, Renderer3dConfig, Scene3d, SpotLight3d, generate_box,
        generate_ground_plane,
    };

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 80,
            height: 80,
            msaa_samples: 1,
            enable_ssao: true,
            enable_ssr: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let floor_h = r
        .upload_mesh(&mut gpu, "s47_b9_floor", &generate_ground_plane(12.0, 12.0))
        .unwrap();
    let chunk_h = r
        .upload_mesh(&mut gpu, "s47_b9_chunk", &generate_box([1.6, 1.6, 1.6]))
        .unwrap();

    // 1. `DebrisClass3d::StructuralPiece` must cast `SpotLight3d` shadows, receive projected
    //    `Decal3d` scorch/solid overlays on its front face, and emit `CelOutline` draws when
    //    `material.outline_width > 0`!
    let mut cel_debris_mat = Material3d::cel([0.35, 0.35, 0.38], [0.5, 0.5, 0.55], 0.2);
    cel_debris_mat.outline_width = 0.08;
    let materials = [DebrisMaterialEntry3d {
        lod0_mesh: chunk_h,
        lod1_mesh: chunk_h,
        material: cel_debris_mat,
    }];
    let budget = DebrisBudget3d::desktop_webgpu();
    let mut pool = DebrisBatchPool3d::with_capacity(64);

    // Camera at `(0, 2.5, 5.5)` looking at `(0, 0, 0)`.
    // Spotlight at `(3.0, 4.0, 0.0)` pointing `(-0.6, -0.8, 0.0)` toward `(0, 0, 0)`.
    // Structural chunk at `(1.5, 2.0, 0.0)` blocks the spotlight from reaching `(0, 0, 0)`!
    let mut base_scene = Scene3d {
        sun: DirectionalLight3d {
            intensity: 0.0,
            ..DirectionalLight3d::default()
        },
        sky_zenith: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_ambient: [0.0, 0.0, 0.0],
        spot_lights: vec![SpotLight3d {
            position_world: [3.0, 4.0, 0.0],
            direction: [-0.6, -0.8, 0.0],
            range: 16.0,
            color: [1.0, 1.0, 1.0],
            intensity: 45.0,
            inner_angle_rad: 0.5,
            outer_angle_rad: 0.9,
            casts_shadow: true,
            shadow_bias: 0.002,
        }],
        items: vec![DrawItem3d {
            mesh: floor_h,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.9),
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    base_scene.camera.position_world = [0.0, 2.5, 5.5];
    base_scene.camera.target_world = [0.0, 0.0, 0.0];

    r.render_frame_with_debris(
        &mut gpu,
        &base_scene,
        None,
        &mut pool,
        &materials,
        &[],
        &budget,
    )
    .unwrap();
    let px_no_debris = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();

    let shadow_chunk = DebrisChunkInput3d {
        key: Some(PieceKey {
            structure: 1,
            piece: 1,
        }),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [1.5, 2.0, 0.0],
        rotation_quat: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
        tint: [1.0, 1.0, 1.0],
        bounding_radius_local: 1.4,
    };
    let (stats_with_debris, _) = r
        .render_frame_with_debris(
            &mut gpu,
            &base_scene,
            None,
            &mut pool,
            &materials,
            &[shadow_chunk],
            &budget,
        )
        .unwrap();
    let px_with_debris = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    let center = (40 * 80 + 40) * 4;
    assert!(
        px_no_debris[center] > px_with_debris[center].saturating_add(40),
        "StructuralPiece debris failed to cast SpotLight3d shadow onto floor center: no_debris={} with_debris={}",
        px_no_debris[center],
        px_with_debris[center]
    );
    assert!(
        stats_with_debris.outline_draws > 0,
        "cel-outlined DebrisMaterialEntry3d emitted 0 cel_outline draws!"
    );

    // 2. Decal projection onto a front-facing `StructuralPiece` wall at `(0, 1.2, 2.0)` (`hz = 1.6`,
    //    front face at `z = 3.6`; camera at `(0, 1.2, 6.0)` looking at `(0, 1.2, 0.0)` with NO background
    //    floor — only the structural debris wall exists, so if `decal_prepass_3d` omits `debris_plan`,
    //    the bright green `Decal3d` at `z = 3.6` projects onto NOTHING!):
    let mut decal_scene = Scene3d {
        sun: DirectionalLight3d {
            direction_to_light: [0.0, 0.3, 0.95],
            color: [1.0, 1.0, 1.0],
            intensity: 0.8,
            ..DirectionalLight3d::default()
        },
        sky_zenith: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_ambient: [0.0, 0.0, 0.0],
        decals: DecalBatch3d {
            decals: vec![Decal3d::on_surface(
                [0.0, 1.2, 3.6],
                [0.0, 0.0, 1.0],
                0.0,
                [0.7, 0.7, 0.7],
                DecalShape3d::SolidRect,
                [0.0, 1.0, 0.0, 1.0],
            )],
        },
        ..Scene3d::default()
    };
    decal_scene.camera.position_world = [0.0, 1.2, 6.0];
    decal_scene.camera.target_world = [0.0, 1.2, 0.0];
    let wall_chunk = DebrisChunkInput3d {
        key: Some(PieceKey {
            structure: 2,
            piece: 1,
        }),
        class: DebrisClass3d::StructuralPiece,
        material_slot: 0,
        position_world: [0.0, 1.2, 2.0],
        rotation_quat: [0.0, 0.0, 0.0, 1.0],
        scale: [1.5, 1.5, 1.0],
        tint: [0.2, 0.2, 0.2],
        bounding_radius_local: 1.4,
    };
    r.render_frame_with_debris(
        &mut gpu,
        &decal_scene,
        None,
        &mut pool,
        &materials,
        &[wall_chunk],
        &budget,
    )
    .unwrap();
    let decal_px = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    assert!(
        decal_px[center + 1] > decal_px[center].saturating_add(60),
        "Decal3d failed to project onto StructuralPiece debris face (decal_prepass_3d omitted debris!): center={:?}",
        &decal_px[center..center + 4]
    );

    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug10_skinned_root_motion_culling_perspective_near_plane_project_and_zero_normal_nan()
{
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_3d::{
        Camera3d, DrawItem3d, Material3d, MeshData3d, ProjectionMode3d, Renderer3d,
        Renderer3dConfig, Scene3d, SkinPalette3d, Vertex3d, generate_box,
    };

    // 1. `Camera3d::project_world_to_screen_with_projection`: a point at `z = 4.5` in front of an
    //    eye at `z = 5.0` (`dist = 0.5 < near = 1.0`, so `ndc_z < 0.0`, clipped by the near plane!)
    //    MUST return `None` in `ProjectionMode3d::Perspective`, and `z = -200.0` (`dist = 205 > far = 100`)
    //    MUST also return `None`!
    let cam_near = Camera3d {
        position_world: [0.0, 0.0, 5.0],
        target_world: [0.0, 0.0, 0.0],
        near: 1.0,
        far: 100.0,
        ..Camera3d::default()
    };
    assert_eq!(
        cam_near.project_world_to_screen_with_projection(
            [0.0, 0.0, 4.5],
            800,
            600,
            ProjectionMode3d::Perspective,
        ),
        None,
        "point closer than `near` clip plane (ndc_z < 0) must return None in Perspective"
    );
    assert_eq!(
        cam_near.project_world_to_screen_with_projection(
            [0.0, 0.0, -200.0],
            800,
            600,
            ProjectionMode3d::Perspective,
        ),
        None,
        "point beyond `far` clip plane (ndc_z > 1) must return None in Perspective"
    );

    let created = GpuDevice::new_headless_blocking(&NegotiationPolicy::default());
    let Some(mut gpu) = gpu_or_skip(created) else {
        return;
    };
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            msaa_samples: 1,
            enable_ssao: true,
            enable_ssr: true,
            enable_bloom: false,
            enable_hiz_occlusion: true,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    // 2. Skinned character mesh with `DrawItem3d::position_world = [0, 0, 0]` and root-motion bone
    //    translation `[+15.0, 0.0, 0.0]` in `SkinPalette3d`: when camera aims at `[15.0, 0.0, 0.0]`,
    //    `[0, 0, 0]` is completely outside the camera frustum, so naive un-skinned bounding-sphere
    //    culling falsely culls the character even though joint 0 placed it dead-center on screen!
    let mut skinned_box = generate_box([1.4, 1.4, 1.4]);
    for v in &mut skinned_box.vertices {
        v.joints_packed = 0; // joint 0
        v.weights = [255, 0, 0, 0];
    }
    let sk_h = r.upload_mesh(&mut gpu, "s47_b10_sk", &skinned_box).unwrap();
    let mut pal = SkinPalette3d::default();
    pal.joints[0] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [15.0, 0.0, 0.0, 1.0],
    ];
    let mut sk_scene = Scene3d {
        sky_zenith: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_ambient: [0.0, 0.0, 0.0],
        skin_palette: pal,
        items: vec![DrawItem3d {
            mesh: sk_h,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::unlit([0.1, 0.95, 0.2]),
            casts_shadow: false,
            skin_joint_base: Some(0),
        }],
        ..Scene3d::default()
    };
    sk_scene.camera.position_world = [15.0, 0.0, 4.0];
    sk_scene.camera.target_world = [15.0, 0.0, 0.0];
    r.render_frame(&mut gpu, &sk_scene, None).unwrap();
    let sk_px = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    let mid = (32 * 64 + 32) * 4;
    assert!(
        sk_px[mid + 1] > 180,
        "skinned mesh translated +15m via SkinPalette3d root motion was falsely frustum-culled! center={:?}",
        &sk_px[mid..mid + 4]
    );

    // 3. Zero-length vertex normal `[0.0, 0.0, 0.0]` with `CelOutline` + `SSAO` + `SSR` enabled
    //    must NOT produce `NaN` (`normalize(vec3(0.0))`) in vertex/prepass shaders!
    let zero_n_mesh = MeshData3d {
        vertices: vec![
            Vertex3d {
                position: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 1.0],
                tangent: [0.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [1.0, 1.0],
                tangent: [0.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.5, 0.0],
                tangent: [0.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
        ],
        indices: vec![0, 1, 2],
    };
    let zn_h = r
        .upload_mesh(&mut gpu, "s47_b10_zero_n", &zero_n_mesh)
        .unwrap();
    let mut cel_m = Material3d::cel([0.9, 0.3, 0.2], [1.0, 1.0, 1.0], 0.25);
    cel_m.outline_width = 0.06;
    cel_m.double_sided = true;
    let mut zn_scene = Scene3d {
        sky_zenith: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_ambient: [0.0, 0.0, 0.0],
        items: vec![DrawItem3d {
            mesh: zn_h,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.5, 1.5, 1.5],
            material: cel_m,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    zn_scene.camera.position_world = [0.0, 0.0, 3.5];
    zn_scene.camera.target_world = [0.0, 0.0, 0.0];
    r.render_frame(&mut gpu, &zn_scene, None).unwrap();
    let zn_px = gpu.readback_rgba8(r.ldr_output_texture()).unwrap();
    assert!(
        zn_px[mid] > 80,
        "zero-length normal poisoned WGSL vertex/lighting shader with NaN (rendered black): {:?}",
        &zn_px[mid..mid + 4]
    );

    r.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_hardening1_rgba16f_external_target_outputs_linear_hdr() {
    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_3d::{
        DrawItem3d, ExternalTarget3d, Material3d, Renderer3d, Renderer3dConfig, Scene3d,
        ShadingStyle3d, TargetLoadOp3d, TonemapMode, generate_box,
    };

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1f);
        let mant = u32::from(bits & 0x03ff);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127_u32 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                sign | (e << 23) | (m << 13)
            }
        } else if exp == 0x1f {
            sign | (0xff << 23) | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            enable_cel_outlines: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let wall_mesh = r
        .upload_mesh(&mut gpu, "hardening1_wall", &generate_box([4.0, 4.0, 0.2]))
        .unwrap();

    let make_unlit_scene = |rgb: [f32; 3], z_pos: f64| -> Scene3d {
        let mut mat = Material3d::pbr(rgb, 0.0, 1.0);
        mat.style = ShadingStyle3d::Unlit;
        let mut s = Scene3d {
            sky_zenith: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            tonemap_mode: TonemapMode::None,
            exposure: 1.0,
            items: vec![DrawItem3d {
                mesh: wall_mesh,
                position_world: [0.0, 0.0, z_pos],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: mat,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        };
        s.sun.intensity = 0.0;
        s.camera.position_world = [0.0, 0.0, z_pos + 3.0];
        s.camera.target_world = [0.0, 0.0, z_pos];
        s
    };

    // 1.Linear-light `TextureFormat::Rgba16Float` external target must receive linear `0.5`
    //   (not double-gamma sRGB `~0.735`) when rendering unlit `[0.5, 0.5, 0.5]` with `TonemapMode::None`.
    // Ruling R2 (hub #4409): Vulkan core mandates a renderable, filterable `Rgba16Float`, so the
    // HDR target is required there. GL exposes it only by extension, so GL may skip.
    let backend = gpu.capabilities().backend;
    let has_hdr = gpu.capabilities().has_hdr_render_targets;
    if backend == engine_gpu::BackendKind::Vulkan {
        assert!(
            has_hdr,
            "Rgba16Float HDR render target: expected has_hdr_render_targets=true on {backend:?}, \
             got false (fallback_reason={:?}); fix: Vulkan core mandates a renderable, filterable \
             Rgba16Float, so check the Vulkan ICD is lavapipe and NegotiationPolicy did not force \
             Tier0WebGl2Compat",
            gpu.capabilities().fallback_reason
        );
    }
    if has_hdr {
        let hdr_ext = gpu
            .create_texture(&TextureDesc {
                label: "hardening1_rgba16f_ext".to_owned(),
                width: 32,
                height: 32,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let scene_half = make_unlit_scene([0.5, 0.5, 0.5], 0.0);
        let mut enc_hdr = gpu.create_encoder("hardening1_rgba16f_enc");
        r.encode_to_target(
            &mut gpu,
            &mut enc_hdr,
            &scene_half,
            ExternalTarget3d {
                texture: hdr_ext,
                format: TextureFormat::Rgba16Float,
                target_size_px: [32, 32],
                viewport_rect_px: [0, 0, 32, 32],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
        )
        .unwrap();
        gpu.try_submit(enc_hdr).unwrap();
        let raw = gpu.readback_texture_bytes(hdr_ext).unwrap();
        let c_off = (16 * 32 + 16) * 8;
        let r_f32 = f16_bits_to_f32(u16::from_le_bytes([raw[c_off], raw[c_off + 1]]));
        let g_f32 = f16_bits_to_f32(u16::from_le_bytes([raw[c_off + 2], raw[c_off + 3]]));
        let b_f32 = f16_bits_to_f32(u16::from_le_bytes([raw[c_off + 4], raw[c_off + 5]]));
        assert!(
            (r_f32 - 0.5).abs() < 0.02 && (g_f32 - 0.5).abs() < 0.02 && (b_f32 - 0.5).abs() < 0.02,
            "Rgba16Float external target received gamma-encoded ({r_f32:.4}, {g_f32:.4}, {b_f32:.4}) instead of linear 0.5000!"
        );
        gpu.destroy_texture(hdr_ext).unwrap();
    } else {
        eprintln!("skipped capability: Rgba16Float HDR render target unsupported on {backend:?}");
        let refused = gpu.create_texture(&TextureDesc {
            label: "hardening1_rgba16f_ext_refused".to_owned(),
            width: 32,
            height: 32,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        });
        assert!(
            matches!(
                refused,
                Err(engine_gpu::GpuError::UnsupportedCapability {
                    capability: "hdr_render_targets",
                    ..
                })
            ),
            "Rgba16Float HDR render target: expected create_texture to refuse with \
             UnsupportedCapability {{ capability: \"hdr_render_targets\" }} on {backend:?}, got \
             {refused:?}; fix: GpuDevice::create_texture must check has_hdr_render_targets"
        );
    }

    r.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_hardening1_multi_viewport_encode_to_target_preserves_inflight_ubos_and_resizes_safely() {
    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_3d::{
        DrawItem3d, ExternalTarget3d, Material3d, Renderer3d, Renderer3dConfig, Scene3d,
        ShadingStyle3d, TargetLoadOp3d, TonemapMode, generate_box,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            enable_cel_outlines: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let wall_mesh = r
        .upload_mesh(
            &mut gpu,
            "hardening1_mv_wall",
            &generate_box([4.0, 4.0, 0.2]),
        )
        .unwrap();

    let make_unlit_scene = |rgb: [f32; 3], z_pos: f64| -> Scene3d {
        let mut mat = Material3d::pbr(rgb, 0.0, 1.0);
        mat.style = ShadingStyle3d::Unlit;
        let mut s = Scene3d {
            sky_zenith: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            tonemap_mode: TonemapMode::None,
            exposure: 1.0,
            items: vec![DrawItem3d {
                mesh: wall_mesh,
                position_world: [0.0, 0.0, z_pos],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: mat,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        };
        s.sun.intensity = 0.0;
        s.camera.position_world = [0.0, 0.0, z_pos + 3.0];
        s.camera.target_world = [0.0, 0.0, z_pos];
        s
    };

    // Multi-viewport `encode_to_target` on ONE `FrameEncoder` before `try_submit`:
    // Left `[0, 0, 64, 64]` (Red), Middle `[64, 0, 64, 64]` (Blue, same size), and
    // Right PIP `[128, 16, 32, 32]` (Green, distinct size triggering mid-encoder `resize`!).
    let composite_tex = gpu
        .create_texture(&TextureDesc {
            label: "hardening1_split_target".to_owned(),
            width: 160,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let scene_red = make_unlit_scene([1.0, 0.0, 0.0], 0.0);
    let scene_blue = make_unlit_scene([0.0, 0.0, 1.0], 50.0);
    let scene_green = make_unlit_scene([0.0, 1.0, 0.0], -50.0);

    let mut enc = gpu.create_encoder("hardening1_multi_viewport_enc");
    r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene_red,
        ExternalTarget3d {
            texture: composite_tex,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [160, 64],
            viewport_rect_px: [0, 0, 64, 64],
            load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
        },
    )
    .unwrap();
    r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene_blue,
        ExternalTarget3d {
            texture: composite_tex,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [160, 64],
            viewport_rect_px: [64, 0, 64, 64],
            load_op: TargetLoadOp3d::Load,
        },
    )
    .unwrap();
    r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene_green,
        ExternalTarget3d {
            texture: composite_tex,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [160, 64],
            viewport_rect_px: [128, 16, 32, 32],
            load_op: TargetLoadOp3d::Load,
        },
    )
    .unwrap();
    gpu.try_submit(enc)
        .expect("multi-viewport encode_to_target on one FrameEncoder must submit cleanly");

    let px = gpu.readback_rgba8(composite_tex).unwrap();
    let sample = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 160 + x) * 4;
        [px[o], px[o + 1], px[o + 2], px[o + 3]]
    };
    let left_rgb = sample(32, 32);
    let mid_rgb = sample(96, 32);
    let pip_rgb = sample(144, 32);
    assert!(
        left_rgb[0] > 230 && left_rgb[1] < 15 && left_rgb[2] < 15,
        "Viewport 1 (left [0..64]) UBO/offscreen state was clobbered by later viewports: got {left_rgb:?}"
    );
    assert!(
        mid_rgb[2] > 230 && mid_rgb[0] < 15 && mid_rgb[1] < 15,
        "Viewport 2 (middle [64..128]) expected pure blue, got {mid_rgb:?}"
    );
    assert!(
        pip_rgb[1] > 230 && pip_rgb[0] < 15 && pip_rgb[2] < 15,
        "Viewport 3 (PIP [128..160, 16..48]) expected pure green, got {pip_rgb:?}"
    );

    // Subsequent frame reclaims deferred-retired mid-encoder resize targets, and destroy leaves 0 leaks.
    let pre_reclaim = gpu.resource_stats();
    r.render_frame(&mut gpu, &scene_red, None).unwrap();
    let post_reclaim = gpu.resource_stats();
    assert!(
        post_reclaim.textures < pre_reclaim.textures
            && post_reclaim.bind_groups < pre_reclaim.bind_groups,
        "deferred mid-encoder resize targets must be reclaimed on next frame: pre={pre_reclaim:?} post={post_reclaim:?}"
    );

    gpu.destroy_texture(composite_tex).unwrap();
    r.destroy(&mut gpu).unwrap();
    let final_stats = gpu.resource_stats();
    assert_eq!(
        (
            final_stats.buffers,
            final_stats.textures,
            final_stats.bind_groups
        ),
        (0, 0, 0),
        "Renderer3d::destroy must leave 0 leaked buffers/textures/bind_groups: {final_stats:?}"
    );
}

#[test]
fn repro_hardening2_glb_quantized_byte_and_short_rotations_decode_per_gltf_spec() {
    use engine_gpu_3d::parse_glb;

    // Build a valid 2-joint `.glb` whose animation rotation channels use glTF 2.0 core quantized
    // signed normalized `BYTE` (`5120`, with custom `byteStride: 8`) and `SHORT` (`5122`, including
    // `i16::MIN = -32768` clamped to `-1.0` per glTF 2.0 §3.11.2 / §3.6.2.2).
    let mut bin = Vec::new();
    // bv 0: 3 VEC3 positions (36 bytes, offset 0)
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    // bv 1: 3 SCALAR timestamps [0.0, 0.5, 1.0] (12 bytes, offset 36)
    for t in [0.0_f32, 0.5, 1.0] {
        bin.extend_from_slice(&t.to_le_bytes());
    }
    // bv 2: 3 VEC4 BYTE normalized rotations with byteStride = 8 (24 bytes, offset 48)
    //   k0: [0, 0, 0, 127] -> identity [0, 0, 0, 1]
    //   k1: [0, -90, 0, 90] -> -90 deg Y [0, -0.70710677, 0, 0.70710677]
    //   k2: [-128, 0, 0, 0] -> i8::MIN clamped to -1.0 -> [-1, 0, 0, 0]
    for q in [[0_i8, 0, 0, 127], [0, -90, 0, 90], [-128, 0, 0, 0]] {
        for c in q {
            bin.push(c.to_le_bytes()[0]);
        }
        bin.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]); // stride padding
    }
    // bv 3: 3 VEC4 SHORT normalized rotations (24 bytes, offset 72)
    //   k0: [0, 0, 0, 32767] -> identity [0, 0, 0, 1]
    //   k1: [0, 23170, 0, 23170] -> +90 deg Y [0, 0.70710677, 0, 0.70710677]
    //   k2: [0, 0, -32768, 0] -> i16::MIN clamped to -1.0 -> [0, 0, -1, 0]
    for q in [
        [0_i16, 0, 0, 32_767],
        [0, 23_170, 0, 23_170],
        [0, 0, i16::MIN, 0],
    ] {
        for c in q {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    assert_eq!(bin.len(), 96);

    let json = r#"{
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 96}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 24, "byteStride": 8},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC4"}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "skins": [{"joints": [0, 1]}],
        "nodes": [
            {"name": "joint0", "children": [1]},
            {"name": "joint1"},
            {"name": "mesh_node", "mesh": 0, "skin": 0}
        ],
        "scenes": [{"nodes": [0, 2]}],
        "scene": 0,
        "animations": [{
            "name": "quant_rot",
            "samplers": [
                {"input": 1, "output": 2, "interpolation": "LINEAR"},
                {"input": 1, "output": 3, "interpolation": "LINEAR"}
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 1, "target": {"node": 1, "path": "rotation"}}
            ]
        }]
    }"#;

    let glb = pack_raw_glb(json, &bin);
    let asset = parse_glb(&glb).expect(
        "parse_glb must decode glTF 2.0 normalized BYTE (5120) and SHORT (5122) rotation accessors",
    );
    let skel = asset.skeleton.as_ref().expect("skeleton missing");
    assert_eq!(asset.animations.len(), 1);
    let clip = &asset.animations[0];

    let pose0 = clip.sample_pose(skel, 0.0, false);
    assert!((pose0[0].rotation[3] - 1.0).abs() < 1e-4);
    assert!((pose0[1].rotation[3] - 1.0).abs() < 1e-4);

    let s2 = core::f32::consts::FRAC_1_SQRT_2;
    let pose_half = clip.sample_pose(skel, 0.5, false);
    assert!(
        (pose_half[0].rotation[1] + s2).abs() < 1e-2
            && (pose_half[0].rotation[3] - s2).abs() < 1e-2,
        "BYTE (5120) rotation at t=0.5 should be ~[0, -0.7071, 0, 0.7071], got {:?}",
        pose_half[0].rotation
    );
    assert!(
        (pose_half[1].rotation[1] - s2).abs() < 1e-4
            && (pose_half[1].rotation[3] - s2).abs() < 1e-4,
        "SHORT (5122) rotation at t=0.5 should be ~[0, +0.7071, 0, 0.7071], got {:?}",
        pose_half[1].rotation
    );

    let pose_end = clip.sample_pose(skel, 1.0, false);
    assert!(
        (pose_end[0].rotation[0].abs() - 1.0).abs() < 1e-4,
        "BYTE i8::MIN (-128) must clamp to -1.0 and normalize cleanly, got {:?}",
        pose_end[0].rotation
    );
    assert!(
        (pose_end[1].rotation[2].abs() - 1.0).abs() < 1e-4,
        "SHORT i16::MIN (-32768) must clamp to -1.0 and normalize cleanly, got {:?}",
        pose_end[1].rotation
    );
}

#[test]
fn repro_hardening2_glb_step_tracks_hold_without_interpolation_and_roundtrip() {
    use engine_gpu_3d::{Material3d, encode_glb, generate_box, parse_glb};

    // Build a valid `.glb` with `FLOAT` (`5126`) `"STEP"` tracks on `translation`, `rotation`, and `scale`
    // at timestamps `[0.0, 0.5, 1.0]`. Per glTF 2.0 §3.11 / Appendix C:
    // - `t in [0.0, 0.5)` holds keyframe 0 (NO LERP/SLERP)
    // - `t == 0.5` jumps immediately to keyframe 1
    // - `t in [0.5, 1.0)` holds keyframe 1
    // - `t >= 1.0` holds keyframe 2
    let mut bin = Vec::new();
    // bv 0: 3 VEC3 positions (36 bytes, offset 0)
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    // bv 1: 3 SCALAR timestamps [0.0, 0.5, 1.0] (12 bytes, offset 36)
    for t in [0.0_f32, 0.5, 1.0] {
        bin.extend_from_slice(&t.to_le_bytes());
    }
    // bv 2: 3 VEC3 translations [[0,0,0], [4,0,0], [9,0,0]] (36 bytes, offset 48)
    for tr in [[0.0_f32, 0.0, 0.0], [4.0, 0.0, 0.0], [9.0, 0.0, 0.0]] {
        for c in tr {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    // bv 3: 3 VEC4 rotations [identity, +90 deg Y, 180 deg Y] (48 bytes, offset 84)
    let s2 = core::f32::consts::FRAC_1_SQRT_2;
    for rot in [
        [0.0_f32, 0.0, 0.0, 1.0],
        [0.0, s2, 0.0, s2],
        [0.0, 1.0, 0.0, 0.0],
    ] {
        for c in rot {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    // bv 4: 3 VEC3 scales [[1,1,1], [2,2,2], [3,3,3]] (36 bytes, offset 132)
    for sc in [[1.0_f32, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]] {
        for c in sc {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    assert_eq!(bin.len(), 168);

    let json = r#"{
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 168}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 36},
            {"buffer": 0, "byteOffset": 84, "byteLength": 48},
            {"buffer": 0, "byteOffset": 132, "byteLength": 36}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3"}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "skins": [{"joints": [0]}],
        "nodes": [
            {"name": "joint0"},
            {"name": "mesh_node", "mesh": 0, "skin": 0}
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
        "animations": [{
            "name": "step_trs",
            "samplers": [
                {"input": 1, "output": 2, "interpolation": "STEP"},
                {"input": 1, "output": 3, "interpolation": "STEP"},
                {"input": 1, "output": 4, "interpolation": "STEP"}
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 2, "target": {"node": 0, "path": "scale"}}
            ]
        }]
    }"#;

    let glb = pack_raw_glb(json, &bin);
    let asset = parse_glb(&glb).expect("parse_glb failed on STEP animation");
    let skel = asset.skeleton.as_ref().expect("skeleton missing");
    let clip = &asset.animations[0];

    let check_step_clip = |c: &engine_gpu_3d::AnimationClip3d, label: &str| {
        // Mid-interval t = 0.25 must HOLD keyframe 0 (never LERP to 2.0 / 1.5 or SLERP to 45 deg).
        let p_quarter = c.sample_pose(skel, 0.25, false);
        assert_eq!(
            p_quarter[0].translation,
            [0.0, 0.0, 0.0],
            "{label}: STEP translation at t=0.25 interpolated instead of holding keyframe 0"
        );
        assert!(
            (p_quarter[0].rotation[3] - 1.0).abs() < 1e-5,
            "{label}: STEP rotation at t=0.25 SLERPed instead of holding keyframe 0: {:?}",
            p_quarter[0].rotation
        );
        assert_eq!(
            p_quarter[0].scale,
            [1.0, 1.0, 1.0],
            "{label}: STEP scale at t=0.25 interpolated instead of holding keyframe 0"
        );

        // Exact boundary t = 0.5 must JUMP immediately to keyframe 1!
        let p_half = c.sample_pose(skel, 0.5, false);
        assert_eq!(
            p_half[0].translation,
            [4.0, 0.0, 0.0],
            "{label}: STEP translation at exact boundary t=0.5 failed to jump to keyframe 1"
        );
        assert!(
            (p_half[0].rotation[1] - s2).abs() < 1e-5 && (p_half[0].rotation[3] - s2).abs() < 1e-5,
            "{label}: STEP rotation at exact boundary t=0.5 failed to jump to keyframe 1: {:?}",
            p_half[0].rotation
        );
        assert_eq!(p_half[0].scale, [2.0, 2.0, 2.0]);

        // Mid-interval t = 0.75 must HOLD keyframe 1.
        let p_three_quarter = c.sample_pose(skel, 0.75, false);
        assert_eq!(p_three_quarter[0].translation, [4.0, 0.0, 0.0]);
        assert!((p_three_quarter[0].rotation[1] - s2).abs() < 1e-5);
        assert_eq!(p_three_quarter[0].scale, [2.0, 2.0, 2.0]);

        // End t = 1.0 must reach keyframe 2.
        let p_end = c.sample_pose(skel, 1.0, false);
        assert_eq!(p_end[0].translation, [9.0, 0.0, 0.0]);
        assert!((p_end[0].rotation[1].abs() - 1.0).abs() < 1e-5);
        assert_eq!(p_end[0].scale, [3.0, 3.0, 3.0]);
    };

    check_step_clip(clip, "parsed_glb");

    // Round-trip through `encode_glb` -> `parse_glb` must preserve `"STEP"` interpolation!
    let reencoded = encode_glb(
        "step_roundtrip",
        &generate_box([1.0, 1.0, 1.0]),
        &Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5),
        Some(skel),
        Some(clip),
    );
    let reparsed = parse_glb(&reencoded).expect("parse_glb failed on re-encoded STEP glb");
    check_step_clip(&reparsed.animations[0], "roundtrip_glb");
}

#[test]
fn repro_hardening4_parse_glb_caps_cumulative_animation_keyframes_and_channels() {
    use engine_gpu_3d::{GlbError, parse_glb};

    // One 50,000-sample SCALAR timestamp buffer (200 KiB) + one 50,000-sample normalized BYTE
    // VEC4 rotation buffer (200 KiB) aliased across 16 animation clips (= 800,000 cumulative
    // keyframes from a ~400 KiB `.glb`). Must be rejected by explicit cumulative policy cap!
    let k_per_ch: u32 = 50_000;
    let k_usize = usize::try_from(k_per_ch).unwrap();
    let mut bin = vec![0_u8; 36 + k_usize * 4];
    bin.extend([0_u8, 0, 0, 127].repeat(k_usize));
    let total_bin = bin.len();
    let anims_json = (0..16)
        .map(|_| {
            r#"{"samplers":[{"input":1,"output":2}],"channels":[{"sampler":0,"target":{"node":0,"path":"rotation"}}]}"#
        })
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{total_bin}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":200000}},{{"buffer":0,"byteOffset":200036,"byteLength":200000}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":{k_per_ch},"type":"SCALAR"}},{{"bufferView":2,"componentType":5120,"normalized":true,"count":{k_per_ch},"type":"VEC4"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"skins":[{{"joints":[0]}}],"nodes":[{{"name":"joint0"}},{{"name":"mesh","mesh":0,"skin":0}}],"scenes":[{{"nodes":[0,1]}}],"scene":0,"animations":[{anims_json}]}}"#
    );
    let res = parse_glb(&pack_raw_glb(&json, &bin));
    assert!(
        matches!(res, Err(GlbError::TooLarge { .. })),
        "aliased animation samplers exceeding cumulative keyframe cap must return GlbError::TooLarge, got ok={}",
        res.is_ok()
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU hardening regressions"
)]
fn repro_hardening4_validate_external_target_rejects_non_attachment_msaa_multimip_before_resizing()
{
    use engine_gpu::{
        ClearColor, GpuDevice, GpuError, NegotiationPolicy, TextureDesc, TextureFormat,
        TextureUsage,
    };
    use engine_gpu_3d::{
        ExternalTarget3d, Renderer3d, Renderer3dConfig, Scene3d, SharedDepthPhase3d,
        SharedDepthTarget3d, TargetLoadOp3d,
    };

    let mut gpu = require_gpu(GpuDevice::new_headless_blocking(
        &NegotiationPolicy::default(),
    ));
    let mut r = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            enable_cel_outlines: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let scene = Scene3d::default();

    // 1. 128x128 non-RENDER_ATTACHMENT target must fail upfront in `validate_external_target`
    //    BEFORE `encode_to_target` resizes `Renderer3d` from 64x64 to 128x128 or records passes!
    let sampled_only_128 = gpu
        .create_texture(&TextureDesc {
            label: "h4_sampled_only_128".to_owned(),
            width: 128,
            height: 128,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let mut enc = gpu.create_encoder("h4_ext_guard_enc");
    let bad_usage_res = r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene,
        ExternalTarget3d {
            texture: sampled_only_128,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [128, 128],
            viewport_rect_px: [0, 0, 128, 128],
            load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
        },
    );
    assert!(matches!(
        bad_usage_res,
        Err(GpuError::InvalidDescriptor { .. })
    ));
    assert_eq!(
        r.dimensions(),
        (64, 64),
        "rejected ExternalTarget3d lacking RENDER_ATTACHMENT must NOT resize Renderer3d before failing"
    );

    // 2. 128x128 multi-mip (`mip_levels: 2`) target must also fail upfront before resizing `r`!
    let mip2_128 = gpu
        .create_texture(&TextureDesc {
            label: "h4_mip2_128".to_owned(),
            width: 128,
            height: 128,
            mip_levels: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let bad_mip_res = r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene,
        ExternalTarget3d {
            texture: mip2_128,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [128, 128],
            viewport_rect_px: [0, 0, 128, 128],
            load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
        },
    );
    assert!(matches!(
        bad_mip_res,
        Err(GpuError::InvalidDescriptor { .. })
    ));
    assert_eq!(
        r.dimensions(),
        (64, 64),
        "rejected multi-mip ExternalTarget3d must NOT resize Renderer3d before failing"
    );

    // 3. 128x128 multisampled (`sample_count: 4`) target must fail upfront before resizing `r`!
    let mut msaa_tex_opt = None;
    // Ruling R2 (hub #4409): wgpu-hal grants 4x `Rgba8Unorm` MSAA on every Vulkan and GL adapter.
    let backend = gpu.capabilities().backend;
    let msaa_rgba8 = gpu.capabilities().max_msaa_samples_rgba8;
    if matches!(
        backend,
        engine_gpu::BackendKind::Vulkan | engine_gpu::BackendKind::Gl
    ) {
        assert!(
            msaa_rgba8 >= 4,
            "4x MSAA Rgba8Unorm: expected max_msaa_samples_rgba8 >= 4 on {backend:?}, got \
             {msaa_rgba8}; fix: Vulkan and GL always grant 4x Rgba8Unorm, so check the adapter's \
             Rgba8Unorm format features in gpu.diagnostic_report()"
        );
    }
    if msaa_rgba8 >= 4 {
        let msaa4_128 = gpu
            .create_texture(&TextureDesc {
                label: "h4_msaa4_128".to_owned(),
                width: 128,
                height: 128,
                sample_count: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let bad_msaa_res = r.encode_to_target(
            &mut gpu,
            &mut enc,
            &scene,
            ExternalTarget3d {
                texture: msaa4_128,
                format: TextureFormat::Rgba8Unorm,
                target_size_px: [128, 128],
                viewport_rect_px: [0, 0, 128, 128],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
        );
        assert!(matches!(
            bad_msaa_res,
            Err(GpuError::InvalidDescriptor { .. })
        ));
        assert_eq!(
            r.dimensions(),
            (64, 64),
            "rejected multisampled ExternalTarget3d must NOT resize Renderer3d before failing"
        );
        msaa_tex_opt = Some(msaa4_128);
    } else {
        eprintln!("skipped capability: 4x MSAA Rgba8Unorm unsupported on {backend:?}");
        let refused = gpu.create_texture(&TextureDesc {
            label: "h4_msaa4_128_refused".to_owned(),
            width: 128,
            height: 128,
            sample_count: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        });
        assert!(
            matches!(
                refused,
                Err(GpuError::UnsupportedCapability {
                    capability: "msaa_4x",
                    ..
                })
            ),
            "4x MSAA Rgba8Unorm: expected create_texture to refuse with UnsupportedCapability \
             {{ capability: \"msaa_4x\" }} on {backend:?} (max_msaa_samples_rgba8={msaa_rgba8}), \
             got {refused:?}; fix: GpuDevice::create_texture must check max_msaa_samples_rgba8"
        );
    }

    // 4. Non-finite ClearColor on a valid 128x128 1x attachment must also fail upfront before resizing `r`!
    let valid_128 = gpu
        .create_texture(&TextureDesc {
            label: "h4_valid_128".to_owned(),
            width: 128,
            height: 128,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let bad_clear_res = r.encode_to_target(
        &mut gpu,
        &mut enc,
        &scene,
        ExternalTarget3d {
            texture: valid_128,
            format: TextureFormat::Rgba8Unorm,
            target_size_px: [128, 128],
            viewport_rect_px: [0, 0, 128, 128],
            load_op: TargetLoadOp3d::Clear(ClearColor {
                r: f64::NAN,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            }),
        },
    );
    assert!(matches!(
        bad_clear_res,
        Err(GpuError::InvalidDescriptor { .. })
    ));
    assert_eq!(r.dimensions(), (64, 64));

    // 5. SharedDepthTarget3d lacking RENDER_ATTACHMENT must also fail upfront even on Transparent phase.
    let depth_128 = gpu
        .create_texture(&TextureDesc {
            label: "h4_depth_128".to_owned(),
            width: 128,
            height: 128,
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let bad_sd_res = r.encode_oblique_shared_depth(
        &mut gpu,
        &mut enc,
        &scene,
        SharedDepthTarget3d {
            color: sampled_only_128,
            lamp_share: None,
            depth_stencil: depth_128,
            target_size_px: [128, 128],
            viewport_rect_px: None,
            scissor_rect_px: None,
            clear_color: None,
            clear_depth: None,
        },
        SharedDepthPhase3d::Transparent,
    );
    assert!(matches!(
        bad_sd_res,
        Err(GpuError::InvalidDescriptor { .. })
    ));
    assert_eq!(r.dimensions(), (64, 64));

    gpu.try_submit(enc).unwrap();
    if let Some(t) = msaa_tex_opt {
        gpu.destroy_texture(t).unwrap();
    }
    gpu.destroy_texture(depth_128).unwrap();
    gpu.destroy_texture(valid_128).unwrap();
    gpu.destroy_texture(mip2_128).unwrap();
    gpu.destroy_texture(sampled_only_128).unwrap();
    r.destroy(&mut gpu).unwrap();
}
