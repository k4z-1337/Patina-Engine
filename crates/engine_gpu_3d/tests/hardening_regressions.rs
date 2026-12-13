//! Reproduced parser, deserialization, NaN-clamp, and texture-bounds regression tests for
//! `engine_gpu_3d` (verified failing at `9a44bdf` prior to library fixes).

use engine_gpu_3d::{
    GlbAsset3d, GlbError, GlbImageRgba8, GlbMaterialTextures3d, GlbNode3d, GlbPrimitive3d,
    Heightfield3d, Joint3d, JointTransform3d, MAX_GLB_VERTICES, Material3d, PbrTextureSet,
    PointLightGpu3d, Skeleton3d, TwoBoneIk3d, assign_clusters_cpu, encode_glb_with_textures,
    generate_box, heightfield_to_normal_rgba8, parse_glb, solve_two_bone_ik,
};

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
