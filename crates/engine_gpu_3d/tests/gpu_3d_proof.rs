//! Live GPU proofs for `engine_gpu_3d` (gated on `ENGINE_GPU_TESTS=1`).
//!
//! Proves across BOTH Mesa Vulkan (`Tier3NativeModern`, GPU `@compute` clusters + `NativeBindingArray`
//! + `Rgba16Float` HDR) and Mesa GL (`Tier0WebGl2Compat`, CPU/uniform cluster fallback + `CompatBatched`):
//! 1. GPU `@compute` froxel light masks match CPU `assign_clusters_cpu` bit-for-bit across all 256 clusters.
//! 2. GPU `@compute` frustum culling (`FRUSTUM_CULL_COMPUTE_WGSL`) writes `IndirectBatch3d`
//!    (`128 x DrawIndexedIndirectArgs`) matching CPU `cull_objects_cpu` bit-for-bit, skips
//!    off-screen objects via `draw_indexed_indirect` (`instance_count == 0`), and renders
//!    identically to forced CPU frustum culling.
//! 3. Texel-snapped 2-cascade CSM (`1024×512` atlas, 14 shadow draws) renders BOTH near Cascade 0
//!    and far Cascade 1 in `DebugView3d::ShadowCascades`, while Order-2 SH diffuse IBL (`ShIrradianceL2`)
//!    visibly drives multi-directional ambient lighting on PBR surfaces.
//! 4. Textured normal-mapped PBR + ORM + Cel renders identically across `NativeBindingArray`
//!    (`material_bind_group_switches == 1`) and forced `WebGpuBounded` (`material_bind_group_switches > 1`).
//! 5. Hardened glTF 2.0 `.glb` round-tripped articulated 3-bone mesh + embedded PNG Albedo/Normal/ORM
//!    textures + skeleton + animation deforms visibly in Forward+ PBR+Cel + CelOutline AND moves its
//!    CSM 2×2 PCF cast shadow!
//! 6. Tangent-space normal maps visibly perturb `DebugView3d::WorldNormal` on the PBR sphere & pedestal.
//! 7. Negotiated MSAA 4× HDR Forward+ resolve renders cleanly and smooths geometry silhouettes vs 1×.
//! 8. Camera-relative `f64` world shift (`+100_000.0` m) renders 100% bit-identically to origin.
#![cfg(not(target_family = "wasm"))]

use engine_gpu::{
    BackendKind, BufferDesc, BufferUsage, GpuCapabilities, GpuDevice, GpuError, NegotiationPolicy,
    ResourceTableMode, TextureFormat,
};
use engine_gpu_3d::{
    AlphaMode3d, AnimationBlender3d, AnimationClip3d, Billboard3d, BillboardBlend3d,
    BillboardOrientation3d, BillboardShape3d, CLUSTER_COUNT, Camera3d, ClusterMasks3d, ColorLut3d,
    ColorLutPreset3d, CullObjectGpu3d, CullObjectTable3d, DEFAULT_HIZ_DEPTH_BIAS, DebugLines3d,
    DebugView3d, Decal3d, DecalBatch3d, DecalBlend3d, DecalShape3d, DirectionalLight3d, DrawItem3d,
    FabrikIk3d, Fog3dSettings, FrustumPlanes3d, GlbSceneMeshInput, GlbSceneNodeInput,
    HIZ_TOTAL_TEXELS, Heightfield3d, HiZPyramid3d, IndirectBatch3d, InstancedBatch3d, Joint3d,
    JointTransform3d, Material3d, MaterialTexturesHandle3d, MeshCollider3d, MeshData3d,
    MeshHandle3d, MeshInstance3d, MorphClip3d, MorphMesh3d, MorphTarget3d, MorphWeightKeyframe3d,
    ParticleEmitter3dConfig, ParticlePool3d, PickTarget3d, PointLight3d, PointLightGpu3d,
    PostFx3dSettings, PrefilteredEnvMap3d, ProbeCapture3dConfig, Renderer3d, Renderer3dConfig,
    RibbonTrail3d, Scene3d, ShIrradianceL2, Skeleton3d, SkeletonDebugStyle3d, SkinPalette3d,
    SpotLight3d, TerrainChunkConfig3d, TonemapMode, TrailPoint3d, TwoBoneIk3d, Vertex3d,
    WaterPlane3d, assign_clusters_cpu, cull_objects_cpu, cull_objects_with_hiz_cpu,
    encode_glb_scene, encode_glb_with_morph_targets, encode_glb_with_textures,
    generate_articulated_pillar, generate_box, generate_brushed_stone_textures,
    generate_ground_plane, generate_painted_cel_textures, generate_riveted_metal_textures,
    generate_uv_sphere, parse_glb, pick_scene_3d, pick_scene_all_3d, solve_fabrik_ik,
    solve_two_bone_ik, world_bounding_sphere_from_model,
};

#[derive(Clone)]
struct ShowcaseAssets {
    floor: MeshHandle3d,
    pedestal: MeshHandle3d,
    hero: MeshHandle3d,
    accent: MeshHandle3d,
    skinned_totem: MeshHandle3d,
    skeleton: Skeleton3d,
    clip: AnimationClip3d,
    stone_tex: MaterialTexturesHandle3d,
    metal_tex: MaterialTexturesHandle3d,
    cel_tex: MaterialTexturesHandle3d,
    totem_glb_tex: MaterialTexturesHandle3d,
    mesh_bounds: Vec<([f32; 3], f32, u32)>,
}

fn upload_assets(renderer: &mut Renderer3d, gpu: &mut GpuDevice) -> ShowcaseAssets {
    let floor_mesh = generate_ground_plane(8.5, 8.5);
    let pedestal_mesh = generate_box([1.05, 0.15, 1.05]);
    let hero_mesh = generate_uv_sphere(0.88, 32, 20);
    let accent_mesh = generate_uv_sphere(0.42, 24, 16);

    let floor = renderer.upload_mesh(gpu, "floor", &floor_mesh).unwrap();
    let pedestal = renderer
        .upload_mesh(gpu, "pedestal", &pedestal_mesh)
        .unwrap();
    let hero = renderer
        .upload_mesh(gpu, "hero_sphere", &hero_mesh)
        .unwrap();
    let accent = renderer
        .upload_mesh(gpu, "accent_sphere", &accent_mesh)
        .unwrap();

    // Round-trip our 3-bone articulated totem + embedded PNG textures through real glTF 2.0 .glb!
    let (raw_totem, raw_skel, raw_clip) = generate_articulated_pillar(1.85, 0.22, 20, 14);
    let totem_png_set = generate_painted_cel_textures(64);
    let glb_bytes = encode_glb_with_textures(
        "skinned_totem",
        &raw_totem,
        &Material3d::pbr([0.92, 0.34, 0.72], 0.0, 0.4),
        Some(&totem_png_set),
        Some(&raw_skel),
        Some(&raw_clip),
    );
    let parsed_glb = parse_glb(&glb_bytes).expect("GLB round-trip parse failed");
    assert_eq!(
        parsed_glb.images.len(),
        3,
        "expected 3 decoded PNG images in GLB"
    );
    let decoded_totem_tex = parsed_glb
        .build_pbr_texture_set(0)
        .expect("decoded GLB PBR texture set");
    let totem_mesh = parsed_glb.primitives[0].mesh.clone();
    let skinned_totem = renderer
        .upload_mesh(gpu, "glb_skinned_totem", &totem_mesh)
        .unwrap();
    let skeleton = parsed_glb.skeleton.expect("parsed GLB skeleton");
    let clip = parsed_glb
        .animations
        .into_iter()
        .next()
        .expect("parsed GLB clip");

    let stone_tex = renderer
        .upload_pbr_texture_set(gpu, "stone", &generate_brushed_stone_textures(64))
        .unwrap();
    let metal_tex = renderer
        .upload_pbr_texture_set(gpu, "metal", &generate_riveted_metal_textures(64))
        .unwrap();
    let cel_tex = renderer
        .upload_pbr_texture_set(gpu, "cel_paint", &generate_painted_cel_textures(64))
        .unwrap();
    let totem_glb_tex = renderer
        .upload_pbr_texture_set(gpu, "glb_totem_png", &decoded_totem_tex)
        .unwrap();

    let mesh_bounds = [
        &floor_mesh,
        &pedestal_mesh,
        &hero_mesh,
        &accent_mesh,
        &totem_mesh,
    ]
    .iter()
    .map(|m| {
        let (c, r) = m.bounding_sphere();
        (c, r, u32::try_from(m.indices.len()).unwrap_or(0))
    })
    .collect();

    ShowcaseAssets {
        floor,
        pedestal,
        hero,
        accent,
        skinned_totem,
        skeleton,
        clip,
        stone_tex,
        metal_tex,
        cel_tex,
        totem_glb_tex,
        mesh_bounds,
    }
}

fn build_showcase_scene(
    assets: &ShowcaseAssets,
    world_offset: [f64; 3],
    anim_time: f32,
) -> Scene3d {
    let shift = |p: [f64; 3]| {
        [
            p[0] + world_offset[0],
            p[1] + world_offset[1],
            p[2] + world_offset[2],
        ]
    };

    let camera = Camera3d {
        position_world: shift([0.0, 2.05, 6.2]),
        target_world: shift([0.0, 0.92, 0.0]),
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 42.0_f32.to_radians(),
        near: 0.2,
        far: 80.0,
    };

    let sun = DirectionalLight3d {
        direction_to_light: [0.55, 0.92, 0.36],
        color: [1.0, 0.96, 0.88],
        intensity: 2.5,
        shadow_extent: 4.5,
        shadow_far_extent: 13.0,
        csm_split_distance: 7.2,
        csm_max_distance: 28.0,
        shadow_distance: 14.0,
        shadow_focus_world: shift([0.0, 0.6, 0.0]),
        stabilize_texels: true,
    };

    let mut floor_mat = Material3d::pbr([0.36, 0.39, 0.44], 0.05, 0.72);
    floor_mat.checker_scale = 12.0;

    let pbr_pedestal = Material3d::pbr([0.38, 0.42, 0.48], 0.90, 0.65).with_textures(
        assets.metal_tex,
        2.0,
        1.0,
        true,
    );
    let mut cel_pedestal = Material3d::cel([0.32, 0.36, 0.48], [0.65, 0.85, 1.0], 0.25);
    cel_pedestal.outline_width = 0.0;

    let pbr_hero = Material3d::pbr([0.92, 0.38, 0.28], 0.22, 0.58).with_textures(
        assets.stone_tex,
        2.0,
        1.0,
        true,
    );
    let cel_hero = Material3d::cel([0.24, 0.66, 0.94], [0.85, 0.95, 1.0], 0.55).with_textures(
        assets.cel_tex,
        1.5,
        0.45,
        false,
    );

    let mut pbr_gold = Material3d::pbr([0.96, 0.76, 0.26], 0.92, 0.18);
    pbr_gold.emissive_or_rim = [1.8, 1.25, 0.25];
    let cel_emerald = Material3d::cel([0.24, 0.84, 0.48], [0.95, 1.0, 0.75], 0.50);
    let cel_totem = Material3d::cel([0.92, 0.34, 0.72], [1.0, 0.85, 0.96], 0.55).with_textures(
        assets.totem_glb_tex,
        1.5,
        0.55,
        false,
    );

    let mut skin_palette = SkinPalette3d::default();
    let pose = assets.clip.sample_pose(&assets.skeleton, anim_time, true);
    assets
        .skeleton
        .compute_skin_palette(&pose, &mut skin_palette, 0);

    Scene3d {
        camera,
        projection: engine_gpu_3d::ProjectionMode3d::Perspective,
        sun,
        sky_horizon: [0.46, 0.68, 0.95],
        sky_zenith: [0.08, 0.22, 0.60],
        ground_ambient: [0.12, 0.13, 0.17],
        exposure: 1.05,
        tonemap_mode: TonemapMode::AcesFitted,
        post_fx: PostFx3dSettings::default(),
        bloom_threshold: 0.95,
        bloom_intensity: 0.42,
        ssao_radius: 0.90,
        ssao_intensity: 1.15,
        ssr_max_distance: 14.0,
        ssr_intensity: 0.85,
        ssr_thickness: 0.65,
        ssr_max_roughness: 0.55,
        debug_view: DebugView3d::Lit,
        custom_sh_irradiance: None,
        skin_palette,
        point_lights: vec![
            PointLight3d {
                position_world: shift([-2.7, 1.35, 1.4]),
                color: [1.0, 0.56, 0.22],
                intensity: 5.5,
                radius: 3.4,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: shift([2.7, 1.35, 1.4]),
                color: [0.24, 0.82, 1.0],
                intensity: 5.5,
                radius: 3.4,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: shift([-0.8, 0.65, 2.0]),
                color: [0.98, 0.25, 0.68],
                intensity: 3.6,
                radius: 2.6,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: shift([0.9, 0.65, 2.0]),
                color: [0.30, 0.98, 0.52],
                intensity: 3.6,
                radius: 2.6,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
        ],
        spot_lights: Vec::new(),
        fog: Fog3dSettings::default(),
        debug_lines: DebugLines3d::default(),
        billboards: engine_gpu_3d::BillboardBatch3d::default(),
        decals: DecalBatch3d::default(),
        water_planes: Vec::new(),
        sky_atmosphere: engine_gpu_3d::SkyAtmosphere3d::default(),
        volumetric_light: engine_gpu_3d::VolumetricLight3dSettings::default(),
        dof: engine_gpu_3d::DepthOfField3dSettings::default(),
        fxaa: engine_gpu_3d::Fxaa3dSettings::default(),
        selection: engine_gpu_3d::SelectionOutline3dSettings::default(),
        foliage_fields: Vec::new(),
        instanced_batches: Vec::new(),
        items: vec![
            DrawItem3d {
                mesh: assets.floor,
                position_world: shift([0.0, 0.0, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: floor_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.pedestal,
                position_world: shift([-1.85, 0.15, 0.0]),
                rotation_y_radians: 0.15,
                scale: [1.0, 1.0, 1.0],
                material: pbr_pedestal,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.pedestal,
                position_world: shift([1.85, 0.15, 0.0]),
                rotation_y_radians: -0.15,
                scale: [1.0, 1.0, 1.0],
                material: cel_pedestal,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.hero,
                position_world: shift([-1.85, 1.18, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_hero,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.hero,
                position_world: shift([1.85, 1.18, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_hero,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: shift([-0.68, 0.42, 1.15]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_gold,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: shift([0.68, 0.42, 1.15]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_emerald,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.skinned_totem,
                position_world: shift([0.0, 0.0, -1.15]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_totem,
                casts_shadow: true,
                skin_joint_base: Some(0),
            },
            // Translucent frosted-crystal PBR orb (back-to-front sorted HDR alpha blend!)
            DrawItem3d {
                mesh: assets.accent,
                position_world: shift([0.0, 0.56, 1.85]),
                rotation_y_radians: 0.0,
                scale: [0.85, 0.85, 0.85],
                material: Material3d::pbr_transparent([0.32, 0.86, 1.0], 0.05, 0.12, 0.42),
                casts_shadow: false,
                skin_joint_base: None,
            },
            // Two off-frustum items (behind camera & far right) proving GPU @compute + CPU frustum culling!
            DrawItem3d {
                mesh: assets.hero,
                position_world: shift([0.0, 1.5, 22.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_hero,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: shift([32.0, 1.0, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_emerald,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        item_transforms: Vec::new(),
        batch_instance_transforms: Vec::new(),
        ..Scene3d::default()
    }
}

fn rgb_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = usize::try_from((y * width + x) * 4).unwrap();
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

/// The backend this run expects: `PATINA_EXPECT_GPU_BACKEND` when it is set, else
/// `WGPU_BACKEND`, trimmed and lowercased. `None` when neither names one.
///
/// It fails closed on its own: a set but blank or non-UTF-8 `PATINA_EXPECT_GPU_BACKEND`
/// panics, and so does a value in either variable that is not one exact backend name (the
/// aliases `vk`, `gles` and `opengl`, or a comma list such as `vulkan,gl`). wgpu accepts those,
/// but engine_render's `resolve_expected_backend` rejects them in both variables and
/// engine_gpu's `validate_expected_backend` rejects the aliases in `PATINA_EXPECT_GPU_BACKEND`,
/// so neither can silently turn a required capability check off here.
fn expected_gpu_backend() -> Option<String> {
    let (source, raw) = if let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") {
        let raw = raw
            .to_str()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| {
                panic!(
                    "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name \
                     vulkan or gl, or unset it"
                )
            })
            .to_owned();
        ("PATINA_EXPECT_GPU_BACKEND", raw)
    } else {
        let raw = std::env::var("WGPU_BACKEND")
            .ok()
            .filter(|v| !v.trim().is_empty())?;
        ("WGPU_BACKEND", raw)
    };
    let name = raw.trim().to_ascii_lowercase();
    assert!(
        !name.contains(',') && !matches!(name.as_str(), "vk" | "gles" | "opengl"),
        "{source}={raw:?} is not one exact backend name: Patina's GPU gates reject the aliases \
         vk, gles and opengl and multi-backend lists; name exactly vulkan or gl"
    );
    Some(name)
}

/// The headless device for a live proof here. Every caller is ignored unless
/// `cfg(engine_gpu_tests)` is on, so a run that reaches this always requires a GPU.
///
/// - A set but blank `PATINA_EXPECT_GPU_BACKEND` panics (through [`expected_gpu_backend`]).
/// - No adapter panics, naming the expected backend and the device error.
/// - On success it prints the `[gpu_backend]` evidence line and fails closed when the adapter is
///   not the backend `PATINA_EXPECT_GPU_BACKEND` names.
fn require_gpu(site: &str, policy: &NegotiationPolicy) -> GpuDevice {
    let expected = expected_gpu_backend();
    let named = std::env::var("PATINA_EXPECT_GPU_BACKEND")
        .ok()
        .map(|v| v.trim().to_owned());
    let gpu = GpuDevice::new_headless_blocking(policy).unwrap_or_else(|err| {
        panic!(
            "[gpu_required] {site}: expected a headless GPU device for {expected:?} \
             (PATINA_EXPECT_GPU_BACKEND={named:?}), got error: {err}. Fix: install Mesa lavapipe \
             (vulkan) or llvmpipe EGL (gl) and set WGPU_BACKEND to the same backend"
        )
    });
    let caps = gpu.capabilities();
    println!(
        "[gpu_backend] backend={:?} name={} driver={}",
        caps.backend,
        caps.adapter_name,
        gpu.diagnostic_report().driver
    );
    if let Err(err) =
        engine_gpu::validate_expected_backend(caps.backend, &caps.adapter_name, named.as_deref())
    {
        panic!(
            "[gpu_required] {site}: adapter does not match PATINA_EXPECT_GPU_BACKEND={named:?}: \
             got {:?} ({}): {err}. Fix: set WGPU_BACKEND to the backend PATINA_EXPECT_GPU_BACKEND \
             names",
            caps.backend, caps.adapter_name
        );
    }
    gpu
}

/// Ruling R1 (hub #4409): compute, storage buffers and indirect draw are required on every
/// adapter that is not GL and either negotiated without a fallback or is the Vulkan run CI
/// expects. Panics with a structured message naming `site` when a required capability is missing.
fn require_r1_gpu_compute(caps: &GpuCapabilities, site: &str) {
    let expected = expected_gpu_backend();
    let required = caps.backend != BackendKind::Gl
        && (caps.fallback_reason.is_none() || expected.as_deref() == Some("vulkan"));
    if required {
        assert!(
            caps.has_compute && caps.has_storage_buffers && caps.has_indirect_draw,
            "{site}: expected compute=true storage_buffers=true indirect_draw=true on {:?} \
             (expected backend {expected:?}), got compute={} storage_buffers={} indirect_draw={} \
             tier={:?} fallback_reason={:?}; fix: check the Vulkan ICD is lavapipe and the device \
             did not take the forced_compat reduced retry",
            caps.backend,
            caps.has_compute,
            caps.has_storage_buffers,
            caps.has_indirect_draw,
            caps.tier,
            caps.fallback_reason
        );
    }
}

/// Ruling R3 (hub #4409, option (a)): on the run that expects vulkan, texture binding arrays and
/// the `NativeBindingArray` table mode are required (CI pins Mesa lavapipe, which has them;
/// the Vulkan spec alone does not guarantee them). Panics with a structured message otherwise.
fn require_r3_binding_arrays(caps: &GpuCapabilities, site: &str) {
    if expected_gpu_backend().as_deref() != Some("vulkan") {
        return;
    }
    assert!(
        caps.has_texture_binding_arrays,
        "{site}: expected capability texture_binding_arrays on the vulkan run, got it \
         unsupported (tier={:?}, backend={:?}, adapter={:?}, fallback_reason={:?}; \
         max_binding_array_elements={} is the value engine_gpu reports whenever binding arrays \
         are unavailable, not the adapter's limit); fix: check the Vulkan ICD is lavapipe \
         (VK_ICD_FILENAMES)",
        caps.tier,
        caps.backend,
        caps.adapter_name,
        caps.fallback_reason,
        caps.max_binding_array_elements
    );
    assert_eq!(
        caps.resource_table_mode,
        ResourceTableMode::NativeBindingArray,
        "{site}: expected the NativeBindingArray resource table on the vulkan run \
         (max_binding_array_elements={}, tier={:?}, adapter={:?}); fix: check the Vulkan ICD is lavapipe (VK_ICD_FILENAMES)",
        caps.max_binding_array_elements,
        caps.tier,
        caps.adapter_name
    );
}

/// Asserts the structured `texture_binding_arrays` refusal of a 2D texture array layout on an
/// adapter without binding arrays.
fn assert_r3_refusal(gpu: &mut GpuDevice) {
    let backend = gpu.capabilities().backend;
    let refused = gpu.create_bind_group_layout(&engine_gpu::BindGroupLayoutDesc {
        label: "r3_binding_array_refused".to_owned(),
        entries: vec![engine_gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: engine_gpu::ShaderStages::FRAGMENT,
            kind: engine_gpu::BindingKind::Texture2d,
            array_count: Some(2),
        }],
    });
    assert!(
        matches!(
            refused,
            Err(GpuError::UnsupportedCapability {
                capability: "texture_binding_arrays",
                ..
            })
        ),
        "expected create_bind_group_layout(array_count Some(2)) to refuse with \
         UnsupportedCapability {{ capability: \"texture_binding_arrays\" }} on {backend:?}, got \
         {refused:?}; fix: GpuDevice::create_bind_group_layout must check \
         has_texture_binding_arrays"
    );
}

/// Asserts that `engine_gpu` refuses each R1 capability the adapter lacks with a structured
/// `UnsupportedCapability`: storage buffers, compute passes and, when `check_indirect`,
/// indirect-draw buffers.
fn assert_r1_refusals(gpu: &mut GpuDevice, check_indirect: bool) {
    let caps = gpu.capabilities().clone();
    if !caps.has_storage_buffers {
        let refused = gpu.create_buffer(&BufferDesc {
            label: "r1_storage_refused".to_owned(),
            size_bytes: 256,
            usage: BufferUsage::STORAGE,
        });
        assert!(
            matches!(
                refused,
                Err(GpuError::UnsupportedCapability {
                    capability: "storage_buffers",
                    ..
                })
            ),
            "expected create_buffer(STORAGE) to refuse with UnsupportedCapability {{ capability: \
             \"storage_buffers\" }} on {:?}, got {refused:?}; fix: GpuDevice::create_buffer must \
             check has_storage_buffers",
            caps.backend
        );
    }
    if !caps.has_compute {
        let mut enc = gpu.create_encoder("r1_compute_refused");
        let refused = enc.compute_pass(gpu, "r1_compute_refused", |_| Ok(()));
        assert!(
            matches!(
                refused,
                Err(GpuError::UnsupportedCapability {
                    capability: "compute_shaders",
                    ..
                })
            ),
            "expected compute_pass to refuse with UnsupportedCapability {{ capability: \
             \"compute_shaders\" }} on {:?}, got {refused:?}; fix: FrameEncoder::compute_pass must \
             check has_compute",
            caps.backend
        );
        gpu.try_submit(enc).unwrap();
    }
    if check_indirect && !caps.has_indirect_draw {
        let refused = gpu.create_buffer(&BufferDesc {
            label: "r1_indirect_refused".to_owned(),
            size_bytes: 256,
            usage: BufferUsage::INDIRECT,
        });
        assert!(
            matches!(
                refused,
                Err(GpuError::UnsupportedCapability {
                    capability: "indirect_draw",
                    ..
                })
            ),
            "expected create_buffer(INDIRECT) to refuse with UnsupportedCapability {{ capability: \
             \"indirect_draw\" }} on {:?}, got {refused:?}; fix: GpuDevice::create_buffer must \
             check has_indirect_draw",
            caps.backend
        );
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn forward_plus_3d_textured_pbr_glb_skinning_msaa4_and_features_live() {
    let mut gpu = require_gpu(
        "forward_plus_3d_textured_pbr_glb_skinning_msaa4_and_features_live",
        &NegotiationPolicy::default(),
    );
    let caps = gpu.capabilities().clone();
    eprintln!(
        "[gpu_3d_proof] backend={:?} tier={:?} compute={} storage={} indirect={} hdr={} msaa_rgba8={} msaa_hdr={} binding_arrays={} max_binding_array_elements={} table_mode={:?} fallback={:?} adapter={:?}",
        caps.backend,
        caps.tier,
        caps.has_compute,
        caps.has_storage_buffers,
        caps.has_indirect_draw,
        caps.has_hdr_render_targets,
        caps.max_msaa_samples_rgba8,
        caps.max_msaa_samples_hdr,
        caps.has_texture_binding_arrays,
        caps.max_binding_array_elements,
        caps.resource_table_mode,
        caps.fallback_reason,
        caps.adapter_name
    );
    require_r3_binding_arrays(
        &caps,
        "forward_plus_3d_textured_pbr_glb_skinning_msaa4_and_features_live",
    );
    require_r1_gpu_compute(
        &caps,
        "GPU compute clusters, frustum culling and forced-Tier0 parity",
    );

    let width = 320u32;
    let height = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width,
            height,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: true,
            enable_cel_outlines: true,
            enable_bloom: true,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let assets = upload_assets(&mut renderer, &mut gpu);
    let scene_origin = build_showcase_scene(&assets, [0.0, 0.0, 0.0], 0.5);

    // 1. Render textured PBR + Cel + GPU-skinned GLB totem frame
    let (stats, timings) = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .expect("render_frame origin failed");
    assert_eq!(stats.cluster_count, CLUSTER_COUNT);
    assert_eq!(stats.active_point_lights, 4);
    assert!(stats.shadows_enabled);
    assert!(stats.ssao_enabled);
    assert!(stats.cel_outlines_enabled);
    assert!(stats.bloom_enabled);
    assert_eq!(stats.msaa_samples, 1);
    assert_eq!(stats.shadow_draws, 28); // 7 shadow casters x 4 CSM cascades
    let expected_gpu_cull = caps.has_compute && caps.has_storage_buffers && caps.has_indirect_draw;
    assert_eq!(stats.used_gpu_frustum_culling, expected_gpu_cull);
    if expected_gpu_cull {
        assert_eq!(stats.forward_draws, 10); // 10 opaque indirect draws submitted (2 culled on GPU!)
        assert_eq!(stats.transparent_draws, 1); // 1 translucent crystal orb
        assert_eq!(stats.outline_draws, 4); // 4 indirect outline draws (1 culled on GPU!)
        assert_eq!(stats.cpu_culled_items, 0);
    } else {
        assert_eq!(stats.forward_draws, 8); // 2 off-frustum items skipped on CPU!
        assert_eq!(stats.transparent_draws, 1);
        assert_eq!(stats.outline_draws, 3);
        assert_eq!(stats.cpu_culled_items, 2);
    }
    assert_eq!(
        stats.used_compute_clusters,
        caps.has_compute && caps.has_storage_buffers
    );
    if caps.resource_table_mode == ResourceTableMode::NativeBindingArray {
        assert_eq!(stats.material_bind_group_switches, 1);
    } else {
        assert!(stats.material_bind_group_switches >= 4);
    }
    assert!(timings.is_some());

    let origin_rgba = gpu
        .readback_rgba8(renderer.ldr_output_texture())
        .expect("origin readback failed");

    let sky = rgb_at(&origin_rgba, width, 160, 8);
    let pbr = rgb_at(&origin_rgba, width, 80, 96);
    let cel = rgb_at(&origin_rgba, width, 240, 96);
    eprintln!(
        "[gpu_3d_proof] sky={sky:?} pbr={pbr:?} cel={cel:?} mat_switches={}",
        stats.material_bind_group_switches
    );
    assert!(sky[2] > sky[0] + 15);
    assert!(pbr[0] > pbr[2] + 20 && pbr[0] > 60);
    assert!(cel[2] > cel[0] + 20 && cel[2] > 80);

    // 2. GPU @compute vs CPU 256-cluster bitmask bit-exact parity
    if stats.used_compute_clusters {
        let gpu_cluster_bytes = gpu
            .readback_buffer(renderer.cluster_masks_buffer())
            .expect("cluster mask readback failed");
        let gpu_masks: ClusterMasks3d = *bytemuck::from_bytes(&gpu_cluster_bytes);

        let aspect = 320.0_f32 / 180.0_f32;
        let view = scene_origin.camera.view_matrix_camera_relative();
        let (near, far) = scene_origin.camera.safe_clip_planes();
        let (tan_x, tan_y) = scene_origin.camera.frustum_tangents(aspect);
        let gpu_lights: Vec<PointLightGpu3d> = scene_origin
            .point_lights
            .iter()
            .map(|pl| {
                let rel = scene_origin.camera.relative_position(pl.position_world);
                PointLightGpu3d::point([rel.x, rel.y, rel.z], pl.radius, pl.color, pl.intensity)
            })
            .collect();
        let cpu_masks = assign_clusters_cpu(view, near, far, tan_x, tan_y, &gpu_lights);
        assert!(gpu_masks.non_empty_clusters() > 20);
        assert_eq!(gpu_masks, cpu_masks);
    } else {
        eprintln!(
            "skipped capability: compute clusters (compute+storage) unsupported on {:?}",
            caps.backend
        );
        assert_r1_refusals(&mut gpu, false);
    }

    // 2b. GPU @compute frustum culling vs CPU IndirectBatch3d bit-exact parity!
    if expected_gpu_cull {
        let ind_buf = renderer.indirect_draws_buffer().unwrap_or_else(|| {
            panic!(
                "GPU frustum culling: expected an indirect draws buffer on {:?} with compute, \
                 storage and indirect draw, got None; fix: Renderer3d must build the compute \
                 frustum cull when all three capabilities are present",
                caps.backend
            )
        });
        let gpu_ind_bytes = gpu
            .readback_buffer(ind_buf)
            .expect("indirect draw buffer readback failed");
        let gpu_batch: IndirectBatch3d = *bytemuck::from_bytes(&gpu_ind_bytes);

        let aspect = 320.0_f32 / 180.0_f32;
        let vp = scene_origin.camera.view_proj_camera_relative(aspect);
        let frustum = FrustumPlanes3d::from_view_proj(vp);
        let mut table = CullObjectTable3d::default();
        for (i, item) in scene_origin.items.iter().enumerate() {
            let (bc, br, idx_count) =
                assets.mesh_bounds[usize::try_from(item.mesh.index()).unwrap()];
            let model = scene_origin.camera.model_matrix_camera_relative(
                item.position_world,
                item.rotation_y_radians,
                item.scale,
            );
            table.items[i] = CullObjectGpu3d {
                sphere_center_radius: world_bounding_sphere_from_model(
                    bc,
                    br,
                    model,
                    item.skin_joint_base.is_some(),
                ),
                index_count: idx_count,
                has_outline: u32::from(item.material.outline_width > 0.0),
                _pad0: 0,
                _pad1: 0,
            };
        }
        let cpu_batch = cull_objects_cpu(
            &frustum,
            &table,
            u32::try_from(scene_origin.items.len()).unwrap(),
        );
        assert_eq!(
            gpu_batch, cpu_batch,
            "GPU @compute IndirectBatch3d must match CPU cull_objects_cpu bit-for-bit!"
        );
        assert_eq!(gpu_batch.visible_forward_count(scene_origin.items.len()), 9);
        assert_eq!(
            gpu_batch.forward[9].instance_count, 0,
            "item 9 behind camera must be GPU-culled"
        );
        assert_eq!(
            gpu_batch.forward[10].instance_count, 0,
            "item 10 far right must be GPU-culled"
        );
        assert_eq!(
            gpu_batch.outline[10].instance_count, 0,
            "item 10 outline must be GPU-culled"
        );
        eprintln!("[gpu_3d_proof] gpu_frustum_cull_exact=true visible=9/11 gpu_culled=2");
    } else {
        assert!(
            renderer.indirect_draws_buffer().is_none(),
            "GPU frustum culling: expected no indirect draws buffer on {:?} without compute, \
             storage and indirect draw, got Some; fix: Renderer3d must use CPU culling there",
            caps.backend
        );
        eprintln!(
            "skipped capability: GPU frustum culling (compute+storage+indirect) unsupported on {:?}",
            caps.backend
        );
        assert_r1_refusals(&mut gpu, true);
    }

    // 3. Camera-relative f64 world shift (+100_000 m): 100% bit-identical RGBA!
    //    (Texel snapping locks shadows to world-space grid modulo texel_world, so disable snapping
    //     for arbitrary non-grid-aligned +100 km coordinate invariance check.)
    let mut origin_unsnapped = scene_origin.clone();
    origin_unsnapped.sun.stabilize_texels = false;
    let _ = renderer
        .render_frame(&mut gpu, &origin_unsnapped, None)
        .unwrap();
    let origin_unsnapped_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut scene_shifted = build_showcase_scene(&assets, [100_000.0, -5_000.0, 100_000.0], 0.5);
    scene_shifted.sun.stabilize_texels = false;
    let _ = renderer
        .render_frame(&mut gpu, &scene_shifted, None)
        .unwrap();
    let shifted_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(origin_unsnapped_rgba, shifted_rgba);

    // 3a. Clustered SpotLight3d directional cone + camera-relative f64 Fog3dSettings proof!
    let mut spot_aimed = scene_origin.clone();
    spot_aimed.spot_lights.push(SpotLight3d {
        position_world: [-1.85, 3.3, 0.6],
        direction: [0.0, -1.0, -0.25],
        color: [0.15, 1.0, 0.45],
        intensity: 14.0,
        range: 6.5,
        inner_angle_rad: 12.0_f32.to_radians(),
        outer_angle_rad: 22.0_f32.to_radians(),
        casts_shadow: false,
        shadow_bias: 0.0025,
    });
    let (spot_stats, _) = renderer.render_frame(&mut gpu, &spot_aimed, None).unwrap();
    assert_eq!(spot_stats.active_point_lights, 5);
    let spot_aimed_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let spot_lit_px = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(spot_aimed_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| b[1] > a[1].saturating_add(24))
        .count();
    assert!(
        spot_lit_px > 250,
        "downward SpotLight3d cone must visibly brighten > 250 PBR pixels, got {spot_lit_px}"
    );

    // Same spotlight aimed straight UP away from geometry must spill zero light onto the sphere!
    let mut spot_away = spot_aimed;
    spot_away.spot_lights[0].direction = [0.0, 1.0, 0.0];
    let _ = renderer.render_frame(&mut gpu, &spot_away, None).unwrap();
    let spot_away_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, spot_away_rgba,
        "SpotLight3d aimed away from scene must produce zero light spill outside its cone"
    );

    // Exponential distance + height fog with sun Mie in-scattering: visible atmospheric shift AND
    // 100% bit-identical at +100 km world shift (proving f64 camera-relative height_base_world!).
    let fog_cfg = Fog3dSettings {
        enabled: true,
        color: [0.85, 0.48, 0.22],
        sun_inscatter_color: [1.0, 0.88, 0.55],
        density: 0.09,
        start_distance: 1.5,
        height_base_world: 0.0,
        height_falloff: 0.30,
        max_opacity: 0.90,
        sun_inscatter_strength: 0.45,
    };
    let mut fog_origin = origin_unsnapped.clone();
    fog_origin.fog = fog_cfg;
    let _ = renderer.render_frame(&mut gpu, &fog_origin, None).unwrap();
    let fog_origin_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let fog_shifted_px = origin_unsnapped_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(fog_origin_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| b[0] > a[0].saturating_add(16))
        .count();
    assert!(
        fog_shifted_px > 6000,
        "exponential distance+height fog must shift > 6000 pixels toward warm fog color, got {fog_shifted_px}"
    );

    let mut fog_100km = scene_shifted.clone();
    fog_100km.fog = Fog3dSettings {
        height_base_world: -5_000.0,
        ..fog_cfg
    };
    let _ = renderer.render_frame(&mut gpu, &fog_100km, None).unwrap();
    let fog_100km_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        fog_origin_rgba, fog_100km_rgba,
        "f64 camera-relative height fog at +100 km world shift must match origin bit-for-bit"
    );
    eprintln!(
        "[gpu_3d_proof] spot_fog_ok: spot_lit_px={spot_lit_px} spot_away_exact=true fog_shifted_px={fog_shifted_px} fog_100km_exact=true"
    );

    // 3b. Live 2-cascade CSM visualization (DebugView3d::ShadowCascades) + Order-2 SH IBL proof!
    let mut csm_debug = scene_origin.clone();
    csm_debug.debug_view = DebugView3d::ShadowCascades;
    let _ = renderer.render_frame(&mut gpu, &csm_debug, None).unwrap();
    let csm_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let near_emerald_px = csm_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(40) && px[1] > px[2].saturating_add(25))
        .count();
    let far_azure_px = csm_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > px[0].saturating_add(40) && px[2] > px[1].saturating_add(15))
        .count();

    let mut sh_tinted = scene_origin.clone();
    sh_tinted.custom_sh_irradiance = Some(ShIrradianceL2::project(|_| {
        glam::Vec3::new(0.05, 1.35, 0.25)
    }));
    let _ = renderer.render_frame(&mut gpu, &sh_tinted, None).unwrap();
    let sh_tinted_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let sh_shifted_px = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sh_tinted_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| b[1] > a[1].saturating_add(25))
        .count();
    eprintln!(
        "[gpu_3d_proof] csm_near_px={near_emerald_px} csm_far_px={far_azure_px} sh_ibl_shifted_px={sh_shifted_px}"
    );
    assert!(
        near_emerald_px > 2000,
        "expected > 2000 Cascade 0 (near emerald) pixels in ShadowCascades view, got {near_emerald_px}"
    );
    assert!(
        far_azure_px > 1000,
        "expected > 1000 Cascade 1 (far azure) pixels in ShadowCascades view, got {far_azure_px}"
    );
    assert!(
        sh_shifted_px > 3000,
        "expected custom Order-2 SH IBL probe to shift > 3000 PBR pixels, got {sh_shifted_px}"
    );

    // 3c. Split-Sum GGX Specular IBL proof (5-mip octahedral prefilter + 64x64 BRDF LUT):
    //     1) DebugView3d::SpecularIbl renders crisp metallic/Fresnel specular reflections.
    //     2) Swapping PrefilteredEnvMap3d live via set_environment_ibl visibly shifts PBR reflections.
    //     3) Restoring default PrefilteredEnvMap3d reproduces origin_rgba bit-for-bit.
    let mut spec_dbg_scene = scene_origin.clone();
    spec_dbg_scene.debug_view = DebugView3d::SpecularIbl;
    let _ = renderer
        .render_frame(&mut gpu, &spec_dbg_scene, None)
        .unwrap();
    let spec_dbg_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let spec_bright_px = spec_dbg_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 45 || px[1] > 45 || px[2] > 45)
        .count();
    assert!(
        spec_bright_px > 2000,
        "expected DebugView3d::SpecularIbl to show > 2000 active PBR reflection pixels, got {spec_bright_px}"
    );

    let warm_env = PrefilteredEnvMap3d::from_radiance(|_| glam::Vec3::new(3.2, 0.25, 0.08));
    renderer.set_environment_ibl(&mut gpu, &warm_env).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let warm_spec_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let spec_ibl_shifted_px = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(warm_spec_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| b[0] > a[0].saturating_add(18))
        .count();
    assert!(
        spec_ibl_shifted_px > 1000,
        "swapping PrefilteredEnvMap3d must visibly shift > 1000 PBR specular reflection pixels, got {spec_ibl_shifted_px}"
    );
    renderer
        .set_environment_ibl(&mut gpu, &PrefilteredEnvMap3d::default())
        .unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let restored_ibl_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, restored_ibl_rgba,
        "restoring default PrefilteredEnvMap3d must match origin_rgba bit-for-bit"
    );
    eprintln!(
        "[gpu_3d_proof] spec_ibl_ok: debug_bright_px={spec_bright_px} warm_env_shifted_px={spec_ibl_shifted_px}"
    );

    // 3d. Live half-res SSAO contact-occlusion proof (DebugView3d::Ssao)
    let mut ssao_dbg_scene = scene_origin.clone();
    ssao_dbg_scene.debug_view = DebugView3d::Ssao;
    let _ = renderer
        .render_frame(&mut gpu, &ssao_dbg_scene, None)
        .unwrap();
    let ssao_dbg_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let ssao_crevice_px = ssao_dbg_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] < 215 && px[0].abs_diff(px[1]) <= 2 && px[1].abs_diff(px[2]) <= 2)
        .count();
    let ssao_unoccluded_px = ssao_dbg_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 240 && px[1] > 240 && px[2] > 240)
        .count();
    eprintln!(
        "[gpu_3d_proof] ssao_ok: crevice_px={ssao_crevice_px} unoccluded_px={ssao_unoccluded_px}"
    );
    assert!(
        ssao_crevice_px > 500,
        "expected > 500 darkened SSAO contact crevice pixels, got {ssao_crevice_px}"
    );
    assert!(
        ssao_unoccluded_px > 5000,
        "expected > 5000 open unoccluded pixels in SSAO view, got {ssao_unoccluded_px}"
    );

    // 4. Live GPU skeletal skinning proof (rest t=0.0 vs bent t=0.5) in BOTH Forward+CelOutline
    //    AND ShadowFactor (proving cast directional shadows deform with the skeleton!).
    let scene_rest = build_showcase_scene(&assets, [0.0, 0.0, 0.0], 0.0);
    let _ = renderer.render_frame(&mut gpu, &scene_rest, None).unwrap();
    let rest_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let skinned_lit_diff = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rest_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
        })
        .count();

    let mut shadow_bent = scene_origin.clone();
    shadow_bent.debug_view = DebugView3d::ShadowFactor;
    let _ = renderer.render_frame(&mut gpu, &shadow_bent, None).unwrap();
    let shadow_bent_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut shadow_rest = scene_rest.clone();
    shadow_rest.debug_view = DebugView3d::ShadowFactor;
    let _ = renderer.render_frame(&mut gpu, &shadow_rest, None).unwrap();
    let shadow_rest_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let skinned_shadow_diff = shadow_bent_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(shadow_rest_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 20)
        .count();
    eprintln!(
        "[gpu_3d_proof] skinned_lit_diff={skinned_lit_diff} skinned_shadow_diff={skinned_shadow_diff}"
    );
    assert!(
        skinned_lit_diff > 400,
        "GPU skeletal animation must visibly deform > 400 lit pixels, got {skinned_lit_diff}"
    );
    assert!(
        skinned_shadow_diff > 80,
        "GPU skeletal animation must visibly move > 80 shadow-map pixels, got {skinned_shadow_diff}"
    );

    // 4b. Live GPU AnimationBlender3d crossfade + analytic TwoBoneIk3d proof!
    let idle_clip = AnimationClip3d {
        name: "idle".to_owned(),
        duration_secs: 1.0,
        channels: Vec::new(),
    };
    let clips = [idle_clip, assets.clip.clone()];
    let mut blender = AnimationBlender3d::new(0, true, 60);
    blender.crossfade_to(1, true, 60);
    blender.advance_ticks(30); // 50% crossfade between idle and bend
    let crossfade_pose = blender.evaluate_pose(&assets.skeleton, &clips);
    let mut scene_crossfade = scene_origin.clone();
    assets
        .skeleton
        .compute_skin_palette(&crossfade_pose, &mut scene_crossfade.skin_palette, 0);
    let _ = renderer
        .render_frame(&mut gpu, &scene_crossfade, None)
        .unwrap();
    let crossfade_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let crossfade_vs_rest = crossfade_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rest_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
        })
        .count();
    let crossfade_vs_full = crossfade_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(origin_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
        })
        .count();
    assert!(
        crossfade_vs_rest > 150 && crossfade_vs_full > 150,
        "50% AnimationBlender3d crossfade must render visibly distinct from both rest ({crossfade_vs_rest}) and full bend ({crossfade_vs_full})"
    );

    // Solve 2-bone IK aiming tip joint toward left-side target [-0.85, 1.35, 0.30]
    let mut ik_pose = assets.skeleton.rest_pose();
    let ik_res = solve_two_bone_ik(
        &assets.skeleton,
        &mut ik_pose,
        TwoBoneIk3d {
            root_joint: 0,
            mid_joint: 1,
            end_joint: 2,
            target_model_space: [-0.85, 1.35, 0.30],
            pole_model_space: [0.0, 1.0, 1.5],
            weight: 1.0,
        },
    );
    assert!(ik_res.solved && ik_res.residual_error < 1e-3);
    let mut scene_ik = scene_origin.clone();
    assets
        .skeleton
        .compute_skin_palette(&ik_pose, &mut scene_ik.skin_palette, 0);
    let _ = renderer.render_frame(&mut gpu, &scene_ik, None).unwrap();
    let ik_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let ik_lit_diff = ik_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rest_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
        })
        .count();
    assert!(
        ik_lit_diff > 300,
        "2-bone IK pose must visibly deform > 300 lit GPU pixels vs rest, got {ik_lit_diff}"
    );
    eprintln!(
        "[gpu_3d_proof] blend_ik_ok: crossfade_vs_rest={crossfade_vs_rest} crossfade_vs_full={crossfade_vs_full} ik_err={:.5} ik_lit_diff={ik_lit_diff}",
        ik_res.residual_error
    );

    // 5. Tangent-space normal-map perturbation proof in DebugView3d::WorldNormal
    let mut normal_mapped = scene_origin.clone();
    normal_mapped.debug_view = DebugView3d::WorldNormal;
    let _ = renderer
        .render_frame(&mut gpu, &normal_mapped, None)
        .unwrap();
    let normal_mapped_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut normal_flat = normal_mapped.clone();
    for item in &mut normal_flat.items {
        item.material.normal_strength = 0.0;
    }
    let _ = renderer.render_frame(&mut gpu, &normal_flat, None).unwrap();
    let normal_flat_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let perturbed_normal_pixels = normal_mapped_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(normal_flat_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 8 || a[1].abs_diff(b[1]) > 8 || a[2].abs_diff(b[2]) > 8
        })
        .count();
    eprintln!("[gpu_3d_proof] perturbed_normal_pixels={perturbed_normal_pixels}");
    assert!(perturbed_normal_pixels > 1500);

    // 5a. Transparent crystal orb + AlphaMode3d::Mask cutout verification!
    let mut no_glass = scene_origin.clone();
    no_glass
        .items
        .retain(|it| !matches!(it.material.alpha_mode, AlphaMode3d::Blend));
    let _ = renderer.render_frame(&mut gpu, &no_glass, None).unwrap();
    let no_glass_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let glass_blended_px = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(no_glass_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[2] > b[2].saturating_add(18))
        .count();
    assert!(
        glass_blended_px > 250,
        "transparent crystal orb must visibly blend > 250 cyan pixels over background, got {glass_blended_px}"
    );
    // Alpha-cutout Mask with opacity < cutoff must discard completely -> identical to no_glass!
    let mut masked_out = scene_origin.clone();
    for it in &mut masked_out.items {
        if matches!(it.material.alpha_mode, AlphaMode3d::Blend) {
            it.material.alpha_mode = AlphaMode3d::Mask { cutoff: 0.8 };
            it.material.opacity = 0.2;
        }
    }
    let _ = renderer.render_frame(&mut gpu, &masked_out, None).unwrap();
    let masked_out_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        masked_out_rgba, no_glass_rgba,
        "AlphaMode3d::Mask with opacity < cutoff must discard fragments cleanly"
    );
    eprintln!(
        "[gpu_3d_proof] transparency_ok: glass_blended_px={glass_blended_px} alpha_mask_discard_exact=true"
    );

    // 5b. Multi-frame animated camera orbit + ring-buffer wraparound (6 frames > 3 frames_in_flight)
    let mut prev_orbit_rgba: Option<Vec<u8>> = None;
    let mut orbit_changed_frames = 0u32;
    for step in 0u32..6u32 {
        let frac = f32::from(u16::try_from(step).unwrap_or(0)) / 5.0;
        let angle = (frac - 0.5) * 0.55;
        let mut orbit_scene = build_showcase_scene(&assets, [0.0, 0.0, 0.0], frac);
        let r = 6.2_f64;
        orbit_scene.camera.position_world = [
            f64::from(angle.sin()) * r,
            2.05 + f64::from(frac) * 0.35,
            f64::from(angle.cos()) * r,
        ];
        let (_, frame_timings) = renderer.render_frame(&mut gpu, &orbit_scene, None).unwrap();
        assert!(frame_timings.is_some());
        let frame_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
        if let Some(prev) = &prev_orbit_rgba
            && prev != &frame_rgba
        {
            orbit_changed_frames += 1;
        }
        prev_orbit_rgba = Some(frame_rgba);
    }
    assert_eq!(
        orbit_changed_frames, 5,
        "all 6 animated orbit frames must render distinct images"
    );

    // 5c. Live viewport resize (320x180 -> 480x270 -> 320x180) without reloading meshes/textures!
    renderer.resize(&mut gpu, 480, 270).unwrap();
    assert_eq!(renderer.dimensions(), (480, 270));
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let resized_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(resized_rgba.len(), 480 * 270 * 4);
    let sky_480 = rgb_at(&resized_rgba, 480, 240, 12);
    assert!(
        sky_480[2] > sky_480[0] + 15,
        "480x270 sky invalid: {sky_480:?}"
    );

    renderer.resize(&mut gpu, width, height).unwrap();
    assert_eq!(renderer.dimensions(), (width, height));
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let resized_back_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, resized_back_rgba,
        "resizing 320x180 -> 480x270 -> 320x180 must reproduce bit-identical frame"
    );

    // 5d. Live handle-preserving device-loss recovery (GpuDevice::recreate_device_blocking)!
    //     Rebuilds EVERY underlying wgpu buffer, texture, sampler, shader, bind group, and pipeline
    //     on a brand new wgpu::Device WITHOUT rebuilding Renderer3d or re-uploading any mesh/texture!
    let recovery = gpu
        .recreate_device_blocking()
        .expect("recreate_device_blocking failed");
    assert!(recovery.recovery_epoch >= 1);
    assert!(recovery.recreated_buffers >= 10);
    assert!(recovery.recreated_textures >= 10);
    assert!(
        recovery.restored_texture_uploads >= 75,
        "expected full trilinear PBR + 5-mip Specular IBL + BRDF LUT restored on device loss (>= 75 mip uploads), got {}",
        recovery.restored_texture_uploads
    );
    assert!(recovery.recreated_render_pipelines >= 5);
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .expect("render_frame immediately after device-loss recovery failed");
    let recovered_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, recovered_rgba,
        "frame after live device-loss recovery must match pre-loss frame bit-for-bit"
    );
    eprintln!(
        "[gpu_3d_proof] lifecycle_ok: orbit_frames=6 resize_roundtrip_exact=true device_loss_recovery_exact=true (epoch={} bufs={} texs={} rpipes={} cpipes={})",
        recovery.recovery_epoch,
        recovery.recreated_buffers,
        recovery.recreated_textures,
        recovery.recreated_render_pipelines,
        recovery.recreated_compute_pipelines,
    );

    renderer.destroy(&mut gpu).unwrap();

    // 6. NativeBindingArray vs forced WebGpuBounded pixel parity proof on Tier3NativeModern!
    if caps.resource_table_mode == ResourceTableMode::NativeBindingArray {
        let mut bounded_renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width,
                height,
                shadow_map_size: 512,
                enable_shadows: true,
                enable_ssao: true,
                enable_ssr: true,
                enable_cel_outlines: true,
                enable_bloom: true,
                msaa_samples: 1,
                force_cpu_clusters: false,
                force_cpu_culling: false,
                enable_hiz_occlusion: false,
                force_table_mode: Some(ResourceTableMode::WebGpuBounded),
                present_format: None,
            },
        )
        .unwrap();
        let b_assets = upload_assets(&mut bounded_renderer, &mut gpu);
        let b_scene = build_showcase_scene(&b_assets, [0.0, 0.0, 0.0], 0.5);
        let (b_stats, _) = bounded_renderer
            .render_frame(&mut gpu, &b_scene, None)
            .unwrap();
        assert_eq!(
            b_stats.resource_table_mode,
            ResourceTableMode::WebGpuBounded
        );
        assert!(b_stats.material_bind_group_switches > stats.material_bind_group_switches);
        let bounded_rgba = gpu
            .readback_rgba8(bounded_renderer.ldr_output_texture())
            .unwrap();
        let max_diff = origin_rgba
            .iter()
            .zip(bounded_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(max_diff, 0);
        bounded_renderer.destroy(&mut gpu).unwrap();
    } else {
        eprintln!(
            "skipped capability: NativeBindingArray texture binding arrays unsupported on {:?}",
            caps.backend
        );
        assert_r3_refusal(&mut gpu);
    }

    // 7. Negotiated MSAA 4x HDR Forward+ resolve proof
    let mut msaa_renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width,
            height,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: true,
            enable_cel_outlines: true,
            enable_bloom: true,
            msaa_samples: 4,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .unwrap();
    let expected_msaa = if (caps.has_hdr_render_targets && caps.max_msaa_samples_hdr >= 4)
        || (!caps.has_hdr_render_targets && caps.max_msaa_samples_rgba8 >= 4)
    {
        4
    } else {
        1
    };
    let m_assets = upload_assets(&mut msaa_renderer, &mut gpu);
    let m_scene = build_showcase_scene(&m_assets, [0.0, 0.0, 0.0], 0.5);
    let (m_stats, _) = msaa_renderer
        .render_frame(&mut gpu, &m_scene, None)
        .unwrap();
    assert_eq!(m_stats.msaa_samples, expected_msaa);
    // Ruling R2 (hub #4409): wgpu-hal grants 4x MSAA on every Vulkan and GL adapter.
    if matches!(caps.backend, BackendKind::Vulkan | BackendKind::Gl) {
        assert_eq!(
            expected_msaa,
            4,
            "4x MSAA: expected 4 samples on {:?}, got {expected_msaa} (hdr={} msaa_hdr={} \
             msaa_rgba8={}); fix: Vulkan and GL always grant 4x, so check the adapter's format \
             features in gpu.diagnostic_report()",
            caps.backend,
            caps.has_hdr_render_targets,
            caps.max_msaa_samples_hdr,
            caps.max_msaa_samples_rgba8
        );
    }
    let msaa_rgba = gpu
        .readback_rgba8(msaa_renderer.ldr_output_texture())
        .unwrap();
    if expected_msaa == 4 {
        let edge_smoothed_px = origin_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(msaa_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 4 || a[1].abs_diff(b[1]) > 4 || a[2].abs_diff(b[2]) > 4
            })
            .count();
        eprintln!("[gpu_3d_proof] msaa4_edge_smoothed_pixels={edge_smoothed_px}");
        assert!(edge_smoothed_px > 200);
    } else {
        eprintln!(
            "skipped capability: 4x MSAA unsupported on {:?}",
            caps.backend
        );
    }
    msaa_renderer.destroy(&mut gpu).unwrap();

    // 8. Forced Tier0 CPU-cluster parity check on Tier1+ adapters
    if caps.has_compute && caps.has_storage_buffers {
        let mut cpu_renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width,
                height,
                shadow_map_size: 512,
                enable_shadows: true,
                enable_ssao: true,
                enable_ssr: true,
                enable_cel_outlines: true,
                enable_bloom: true,
                msaa_samples: 1,
                force_cpu_clusters: true,
                force_cpu_culling: true,
                enable_hiz_occlusion: false,
                force_table_mode: None,
                present_format: None,
            },
        )
        .unwrap();
        let c_assets = upload_assets(&mut cpu_renderer, &mut gpu);
        let c_scene = build_showcase_scene(&c_assets, [0.0, 0.0, 0.0], 0.5);
        let (cpu_stats, _) = cpu_renderer.render_frame(&mut gpu, &c_scene, None).unwrap();
        assert!(!cpu_stats.used_compute_clusters);
        assert!(!cpu_stats.used_gpu_frustum_culling);
        assert_eq!(cpu_stats.cpu_culled_items, 2);
        assert_eq!(cpu_stats.forward_draws, 8);
        let cpu_rgba = gpu
            .readback_rgba8(cpu_renderer.ldr_output_texture())
            .unwrap();
        let max_diff = origin_rgba
            .iter()
            .zip(cpu_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1);
        cpu_renderer.destroy(&mut gpu).unwrap();
    } else {
        eprintln!(
            "skipped capability: forced-Tier0 CPU parity (compute+storage) unsupported on {:?}",
            caps.backend
        );
        assert_r1_refusals(&mut gpu, false);
    }

    // 8b. Removable Ssao3dFeature proof (enable_ssao = false binds neutral AO = 1.0 fallback)
    {
        let mut no_ssao_renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width,
                height,
                shadow_map_size: 512,
                enable_shadows: true,
                enable_ssao: false,
                enable_ssr: true,
                enable_cel_outlines: true,
                enable_bloom: true,
                msaa_samples: 1,
                force_cpu_clusters: false,
                force_cpu_culling: false,
                enable_hiz_occlusion: false,
                force_table_mode: None,
                present_format: None,
            },
        )
        .unwrap();
        let ns_assets = upload_assets(&mut no_ssao_renderer, &mut gpu);
        let ns_scene = build_showcase_scene(&ns_assets, [0.0, 0.0, 0.0], 0.5);
        let (ns_stats, _) = no_ssao_renderer
            .render_frame(&mut gpu, &ns_scene, None)
            .unwrap();
        assert!(!ns_stats.ssao_enabled);
        assert!(!ns_stats.active_features.iter().any(|f| f == "ssao_3d"));
        let no_ssao_lit_rgba = gpu
            .readback_rgba8(no_ssao_renderer.ldr_output_texture())
            .unwrap();
        let ssao_darkened_lit_px = origin_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(no_ssao_lit_rgba.as_chunks::<4>().0.iter())
            .filter(|(with_ao, no_ao)| {
                no_ao[0] > with_ao[0].saturating_add(5)
                    || no_ao[1] > with_ao[1].saturating_add(5)
                    || no_ao[2] > with_ao[2].saturating_add(5)
            })
            .count();
        assert!(
            ssao_darkened_lit_px > 200,
            "active Ssao3dFeature must visibly darken > 200 PBR crevice pixels vs disabled SSAO, got {ssao_darkened_lit_px}"
        );
        let mut ns_dbg = ns_scene;
        ns_dbg.debug_view = DebugView3d::Ssao;
        let _ = no_ssao_renderer
            .render_frame(&mut gpu, &ns_dbg, None)
            .unwrap();
        let ns_dbg_rgba = gpu
            .readback_rgba8(no_ssao_renderer.ldr_output_texture())
            .unwrap();
        let min_white_ao = ns_dbg_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 250 && px[1] > 250 && px[2] > 250)
            .count();
        assert!(
            min_white_ao > 20_000,
            "disabled SSAO fallback must bind neutral 1.0 across geometry, got {min_white_ao}"
        );
        eprintln!(
            "[gpu_3d_proof] ssao_removable_ok: darkened_lit_px={ssao_darkened_lit_px} neutral_fallback_px={min_white_ao}"
        );
        no_ssao_renderer.destroy(&mut gpu).unwrap();
    }

    // 9. Clean teardown check: zero leaked GPU handles!
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");

    let _ = TextureFormat::Rgba8Unorm;
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn hardware_instanced_3d_batch_renders_100_tinted_pillars_in_1_draw_with_culling_shadows_and_100km_invariance()
 {
    let mut gpu = require_gpu(
        "hardware_instanced_3d_batch_renders_100_tinted_pillars_in_1_draw_with_culling_shadows_and_100km_invariance",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: false,
            enable_cel_outlines: true,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let floor = renderer
        .upload_mesh(&mut gpu, "inst_floor", &generate_ground_plane(14.0, 14.0))
        .unwrap();
    let pillar = renderer
        .upload_mesh(&mut gpu, "inst_pillar", &generate_box([0.5, 0.5, 0.5]))
        .unwrap();

    let build_scene = |world_offset: [f64; 3], casts_shadow: bool| -> Scene3d {
        let shift = |p: [f64; 3]| {
            [
                p[0] + world_offset[0],
                p[1] + world_offset[1],
                p[2] + world_offset[2],
            ]
        };
        let mut instances = Vec::with_capacity(120);
        let palette = [
            [0.96, 0.16, 0.12], // vivid red
            [0.14, 0.92, 0.22], // vivid green
            [0.16, 0.42, 0.98], // vivid blue
        ];
        // 100 visible pillars arranged in a 10x10 grid in front of the camera.
        for gz in 0..10u32 {
            for gx in 0..10u32 {
                let x = -4.05 + f64::from(gx) * 0.90;
                let z = -5.2 + f64::from(gz) * 0.85;
                let h_scale = 0.55 + f32::from(u16::try_from((gx + gz) % 4).unwrap_or(0)) * 0.18;
                let yaw = f32::from(u16::try_from(gx + gz * 3).unwrap_or(0)) * 0.22;
                let tint = palette[usize::try_from((gx + gz) % 3).unwrap_or(0)];
                instances.push(MeshInstance3d::new(
                    shift([x, f64::from(h_scale) * 0.5, z]),
                    yaw,
                    [0.36, h_scale, 0.36],
                    tint,
                ));
            }
        }
        // 20 off-frustum pillars behind the camera that MUST be frustum-culled.
        for k in 0..20u32 {
            instances.push(MeshInstance3d::new(
                shift([f64::from(k) * 1.5 - 15.0, 1.0, 45.0 + f64::from(k)]),
                0.0,
                [0.4, 1.0, 0.4],
                [1.0, 1.0, 1.0],
            ));
        }

        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 5.2, 9.2]),
                target_world: shift([0.0, 0.4, -1.2]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 48.0_f32.to_radians(),
                near: 0.2,
                far: 80.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.60, 0.88, 0.32],
                color: [1.0, 0.97, 0.90],
                intensity: 2.6,
                shadow_extent: 8.0,
                shadow_far_extent: 18.0,
                csm_split_distance: 12.0,
                csm_max_distance: 32.0,
                shadow_distance: 18.0,
                shadow_focus_world: shift([0.0, 0.4, -1.0]),
                stabilize_texels: true,
            },
            exposure: 1.05,
            items: vec![DrawItem3d {
                mesh: floor,
                position_world: shift([0.0, 0.0, -1.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.52, 0.54, 0.58], 0.05, 0.78),
                casts_shadow: false,
                skin_joint_base: None,
            }],
            instanced_batches: vec![InstancedBatch3d {
                mesh: pillar,
                material: Material3d::pbr([1.0, 1.0, 1.0], 0.12, 0.42),
                casts_shadow,
                instances,
            }],
            ..Scene3d::default()
        }
    };

    // 1. Render 100 visible + 20 culled tinted pillars in ONE instanced draw call.
    let origin_scene = build_scene([0.0, 0.0, 0.0], true);
    let (stats, _) = renderer
        .render_frame(&mut gpu, &origin_scene, None)
        .unwrap();
    assert_eq!(stats.instanced_batches_drawn, 1);
    assert_eq!(stats.instanced_instances_drawn, 100);
    assert_eq!(stats.instanced_instances_culled, 20);
    assert_eq!(
        stats.forward_draws, 2,
        "expected 1 floor + 1 hardware-instanced draw for 100 pillars, got {}",
        stats.forward_draws
    );
    assert_eq!(
        stats.shadow_draws, 4,
        "expected 1 instanced shadow draw per CSM cascade (4 total), got {}",
        stats.shadow_draws
    );
    let origin_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Verify all 3 distinct per-instance RGB tints rendered visibly on screen.
    let mut red_px = 0usize;
    let mut green_px = 0usize;
    let mut blue_px = 0usize;
    for px in origin_rgba.as_chunks::<4>().0 {
        if px[0] > px[1].saturating_add(45) && px[0] > px[2].saturating_add(45) {
            red_px += 1;
        } else if px[1] > px[0].saturating_add(45) && px[1] > px[2].saturating_add(45) {
            green_px += 1;
        } else if px[2] > px[0].saturating_add(45) && px[2] > px[1].saturating_add(30) {
            blue_px += 1;
        }
    }
    assert!(
        red_px > 400 && green_px > 400 && blue_px > 400,
        "expected > 400 vivid R/G/B tinted instanced pillar pixels each, got R={red_px} G={green_px} B={blue_px}"
    );

    // 2. Verify hardware-instanced pillars cast directional CSM shadows onto the floor.
    let no_shadow_scene = build_scene([0.0, 0.0, 0.0], false);
    let (ns_stats, _) = renderer
        .render_frame(&mut gpu, &no_shadow_scene, None)
        .unwrap();
    assert_eq!(ns_stats.shadow_draws, 0);
    let no_shadow_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let shadow_darkened_px = origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(no_shadow_rgba.as_chunks::<4>().0.iter())
        .filter(|(with_s, no_s)| {
            let l_with = u16::from(with_s[0]) + u16::from(with_s[1]) + u16::from(with_s[2]);
            let l_no = u16::from(no_s[0]) + u16::from(no_s[1]) + u16::from(no_s[2]);
            l_no > l_with.saturating_add(36)
        })
        .count();
    assert!(
        shadow_darkened_px > 400,
        "expected > 400 floor pixels shadowed by hardware-instanced batch, got {shadow_darkened_px}"
    );

    // 3. +100 km camera-relative f64 invariance proof on hardware-instanced batches!
    //    (With world-grid shadow texel snapping off so arbitrary world shift doesn't change texel phase.)
    let mut origin_unsnapped = origin_scene.clone();
    origin_unsnapped.sun.stabilize_texels = false;
    let _ = renderer
        .render_frame(&mut gpu, &origin_unsnapped, None)
        .unwrap();
    let origin_unsnapped_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut far_scene = build_scene([100_000.0, -5_000.0, 100_000.0], true);
    far_scene.sun.stabilize_texels = false;
    let (far_stats, _) = renderer.render_frame(&mut gpu, &far_scene, None).unwrap();
    assert_eq!(far_stats.instanced_instances_drawn, 100);
    assert_eq!(far_stats.instanced_instances_culled, 20);
    let far_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_far_diff = origin_unsnapped_rgba
        .iter()
        .zip(far_rgba.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_far_diff, 0,
        "hardware-instanced 3D batch at +100km must be 100% bit-identical to origin, got max_diff={max_far_diff}"
    );

    // 4. Standalone Cel-outlined instanced batch with ZERO regular scene.items (instance_slice == None).
    let mut cel_only_scene = origin_scene;
    cel_only_scene.items.clear();
    cel_only_scene.instanced_batches[0].material =
        Material3d::cel([1.0, 1.0, 1.0], [0.9, 0.95, 1.0], 0.45);
    let (cel_stats, _) = renderer
        .render_frame(&mut gpu, &cel_only_scene, None)
        .unwrap();
    assert_eq!(cel_stats.forward_draws, 1);
    assert_eq!(cel_stats.outline_draws, 1);
    assert_eq!(cel_stats.instanced_batches_drawn, 1);
    assert_eq!(cel_stats.instanced_instances_drawn, 100);

    eprintln!(
        "[gpu_3d_proof] instancing_ok: backend={:?} tier={:?} draws={} instances=100 culled=20 rgb=({red_px},{green_px},{blue_px}) shadow_px={shadow_darkened_px} 100km_exact=true cel_outline_draws={}",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
        stats.forward_draws,
        cel_stats.outline_draws,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn double_sided_materials_flip_backface_normals_cast_shadows_and_roundtrip_via_glb_scene() {
    let mut gpu = require_gpu(
        "double_sided_materials_flip_backface_normals_cast_shadows_and_roundtrip_via_glb_scene",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    // Single-sided vertical banner quad facing +Z in local space (CCW winding from +Z).
    let banner_quad = MeshData3d {
        vertices: vec![
            Vertex3d {
                position: [-1.1, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [1.1, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [1.1, 2.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [-1.1, 2.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    };

    // Round-trip a 2-mesh hierarchical scene (floor + rotated double-sided banner child!) via .glb!
    let floor_data = generate_ground_plane(10.0, 10.0);
    let floor_mat = Material3d::pbr([0.56, 0.58, 0.62], 0.05, 0.78);
    let ds_banner_mat = Material3d::pbr([0.96, 0.14, 0.22], 0.05, 0.45).with_double_sided(true);
    let rot_180_y = [0.0f32, 1.0, 0.0, 0.0]; // 180 deg around Y -> local +Z faces AWAY (-Z) from camera!

    let glb_bytes = encode_glb_scene(
        &[
            GlbSceneMeshInput {
                name: "floor",
                mesh: &floor_data,
                material: &floor_mat,
            },
            GlbSceneMeshInput {
                name: "crimson_banner",
                mesh: &banner_quad,
                material: &ds_banner_mat,
            },
        ],
        &[
            GlbSceneNodeInput {
                name: "courtyard_root",
                mesh_index: Some(0),
                parent: None,
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            },
            GlbSceneNodeInput {
                name: "banner_backfacing",
                mesh_index: Some(1),
                parent: Some(0),
                translation: [0.0, 0.0, 0.0],
                rotation: rot_180_y,
                scale: [1.0, 1.0, 1.0],
            },
        ],
    );
    let parsed = parse_glb(&glb_bytes).expect("hierarchical GLB must parse");
    let instances = parsed
        .resolve_scene_instances()
        .expect("scene hierarchy must resolve");
    assert_eq!(instances.len(), 2);
    assert!(parsed.primitives[1].material.double_sided);

    let floor_handle = renderer
        .upload_mesh(&mut gpu, "ds_floor", &parsed.primitives[0].mesh)
        .unwrap();
    let banner_handle = renderer
        .upload_mesh(&mut gpu, "ds_banner", &parsed.primitives[1].mesh)
        .unwrap();

    let make_scene = |banner_double_sided: bool, casts_shadow: bool, debug_view: DebugView3d| {
        let mut bmat = parsed.primitives[1].material;
        bmat.double_sided = banner_double_sided;
        Scene3d {
            camera: Camera3d {
                position_world: [0.0, 1.4, 4.6],
                target_world: [0.0, 0.9, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 50.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.85, 0.52, 0.35],
                color: [1.0, 0.96, 0.90],
                intensity: 2.8,
                shadow_extent: 4.5,
                shadow_far_extent: 12.0,
                csm_split_distance: 8.0,
                csm_max_distance: 24.0,
                shadow_distance: 12.0,
                shadow_focus_world: [0.0, 0.5, 0.0],
                stabilize_texels: true,
            },
            debug_view,
            items: vec![
                DrawItem3d {
                    mesh: floor_handle,
                    position_world: [
                        f64::from(instances[0].translation[0]),
                        f64::from(instances[0].translation[1]),
                        f64::from(instances[0].translation[2]),
                    ],
                    rotation_y_radians: 0.0,
                    scale: instances[0].scale,
                    material: parsed.primitives[0].material,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: banner_handle,
                    position_world: [
                        f64::from(instances[1].translation[0]),
                        f64::from(instances[1].translation[1]),
                        f64::from(instances[1].translation[2]),
                    ],
                    rotation_y_radians: std::f32::consts::PI,
                    scale: instances[1].scale,
                    material: bmat,
                    casts_shadow,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Back-facing quad with double_sided = false MUST be back-face culled completely!
    let _ = renderer
        .render_frame(&mut gpu, &make_scene(false, false, DebugView3d::Lit), None)
        .unwrap();
    let culled_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let culled_red_px = culled_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > px[1].saturating_add(50) && px[0] > px[2].saturating_add(50))
        .count();
    assert_eq!(
        culled_red_px, 0,
        "back-facing single-sided quad must be culled (0 crimson pixels), got {culled_red_px}"
    );

    // 2. Back-facing quad with double_sided = true renders visibly AND casts shadows!
    let _ = renderer
        .render_frame(&mut gpu, &make_scene(true, true, DebugView3d::Lit), None)
        .unwrap();
    let ds_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let ds_red_px = ds_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > px[1].saturating_add(50) && px[0] > px[2].saturating_add(50))
        .count();
    assert!(
        ds_red_px > 2000,
        "double_sided=true back-facing banner must render > 2000 brightly lit crimson pixels, got {ds_red_px}"
    );

    let _ = renderer
        .render_frame(&mut gpu, &make_scene(true, false, DebugView3d::Lit), None)
        .unwrap();
    let ds_noshadow_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let ds_shadow_px = ds_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ds_noshadow_rgba.as_chunks::<4>().0.iter())
        .filter(|(with_s, no_s)| {
            let l_with = u16::from(with_s[0]) + u16::from(with_s[1]) + u16::from(with_s[2]);
            let l_no = u16::from(no_s[0]) + u16::from(no_s[1]) + u16::from(no_s[2]);
            l_no > l_with.saturating_add(36)
        })
        .count();
    assert!(
        ds_shadow_px > 300,
        "double_sided=true back-facing banner must cast > 300 shadow pixels onto floor, got {ds_shadow_px}"
    );

    // 3. Verify @builtin(front_facing) flipped the back-face geometric normal from -Z to +Z!
    //    At center pixel (160, 90), outward +Z normal encodes as [0.5, 0.5, 1.0] -> sRGB blue ~ 255!
    let _ = renderer
        .render_frame(
            &mut gpu,
            &make_scene(true, false, DebugView3d::WorldNormal),
            None,
        )
        .unwrap();
    let nrm_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let center_nrm = rgb_at(&nrm_rgba, 320, 160, 90);
    assert!(
        center_nrm[2] > 235 && center_nrm[0].abs_diff(188) < 16 && center_nrm[1].abs_diff(188) < 16,
        "back-facing double_sided quad must flip world normal to +Z (expected ~[188,188,255]), got {center_nrm:?}"
    );

    eprintln!(
        "[gpu_3d_proof] double_sided_glb_scene_ok: backend={:?} culled_red_px=0 ds_red_px={ds_red_px} ds_shadow_px={ds_shadow_px} flipped_normal_rgb={center_nrm:?}",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn debug_lines_3d_depth_tested_occlusion_xray_overlay_skeleton_and_100km_invariance() {
    let mut gpu = require_gpu(
        "debug_lines_3d_depth_tested_occlusion_xray_overlay_skeleton_and_100km_invariance",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let wall_mesh = renderer
        .upload_mesh(&mut gpu, "wall_box", &generate_box([2.2, 1.8, 0.25]))
        .unwrap();
    let (_, skel, clip) = generate_articulated_pillar(1.6, 0.2, 8, 6);
    let pose = clip.sample_pose(&skel, 0.5, true);

    let make_scene = |world_offset: [f64; 3], debug_lines: DebugLines3d| -> Scene3d {
        let shift = |p: [f64; 3]| {
            [
                p[0] + world_offset[0],
                p[1] + world_offset[1],
                p[2] + world_offset[2],
            ]
        };
        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 1.0, 4.5]),
                target_world: shift([0.0, 1.0, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.2,
                far: 40.0,
            },
            items: vec![DrawItem3d {
                mesh: wall_mesh,
                position_world: shift([0.0, 1.0, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.22, 0.24, 0.28], 0.0, 0.85),
                casts_shadow: false,
                skin_joint_base: None,
            }],
            debug_lines,
            ..Scene3d::default()
        }
    };

    // 1. Depth-tested bright green AABB strictly BEHIND the opaque wall -> MUST be fully occluded!
    let mut behind_lines = DebugLines3d::default();
    behind_lines.aabb(
        [-1.0, 0.2, -1.8],
        [1.0, 1.8, -1.2],
        [0.05, 1.0, 0.08, 1.0],
        false,
    );
    let (behind_stats, _) = renderer
        .render_frame(&mut gpu, &make_scene([0.0, 0.0, 0.0], behind_lines), None)
        .unwrap();
    assert_eq!(behind_stats.debug_line_segments_drawn, 12);
    let behind_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let occluded_green_px = behind_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(60) && px[1] > px[2].saturating_add(60))
        .count();
    assert_eq!(
        occluded_green_px, 0,
        "depth-tested AABB strictly behind solid wall must be occluded (0 green px), got {occluded_green_px}"
    );

    // 2. Depth-tested green AABB in FRONT of wall + X-ray overlay magenta skeleton BEHIND wall!
    let build_combined_lines = |shift: [f64; 3]| {
        let mut lines = DebugLines3d::default();
        // Front AABB (depth-tested, visible in front of wall at z = +0.8..+1.3)
        lines.aabb(
            [-1.1 + shift[0], 0.3 + shift[1], 0.8 + shift[2]],
            [1.1 + shift[0], 1.7 + shift[1], 1.3 + shift[2]],
            [0.05, 1.0, 0.08, 1.0],
            false,
        );
        // X-ray overlay skeleton + axes placed BEHIND the solid wall at z = -1.5!
        lines.skeleton_bones(
            &skel,
            &pose,
            [shift[0], 0.1 + shift[1], -1.5 + shift[2]],
            SkeletonDebugStyle3d {
                bone_color: [1.0, 0.08, 0.92, 1.0],
                joint_color: [1.0, 0.10, 0.90, 1.0],
                joint_radius: 0.16,
                overlay: true,
            },
        );
        lines.axes([shift[0], 1.0 + shift[1], -1.5 + shift[2]], 0.9, true);
        lines
    };
    let origin_lines = build_combined_lines([0.0, 0.0, 0.0]);
    let expected_segs = u32::try_from(origin_lines.total_segments()).unwrap();
    let (vis_stats, _) = renderer
        .render_frame(&mut gpu, &make_scene([0.0, 0.0, 0.0], origin_lines), None)
        .unwrap();
    assert_eq!(vis_stats.debug_line_segments_drawn, expected_segs);
    let vis_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let front_green_px = vis_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(50) && px[1] > px[2].saturating_add(50))
        .count();
    let xray_magenta_px = vis_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > px[1].saturating_add(60) && px[2] > px[1].saturating_add(50))
        .count();
    assert!(
        front_green_px > 150,
        "depth-tested AABB in front of wall must draw > 150 green pixels, got {front_green_px}"
    );
    assert!(
        xray_magenta_px > 60,
        "X-ray overlay skeleton behind wall must draw > 60 magenta pixels on top, got {xray_magenta_px}"
    );

    // 3. +100 km camera-relative f64 invariance proof on 3D debug lines + skeleton gizmos!
    let shift = [100_000.0, -5_000.0, 100_000.0];
    let far_lines = build_combined_lines(shift);
    let _ = renderer
        .render_frame(&mut gpu, &make_scene(shift, far_lines), None)
        .unwrap();
    let far_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_diff = vis_rgba
        .iter()
        .zip(far_rgba.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "3D debug lines + skeleton overlay at +100 km must be 100% bit-identical to origin, got max_diff={max_diff}"
    );

    eprintln!(
        "[gpu_3d_proof] debug_lines_ok: backend={:?} segs={expected_segs} occluded_green_px=0 front_green_px={front_green_px} xray_magenta_px={xray_magenta_px} 100km_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn ssr_3d_glossy_floor_reflects_overhead_spheres_and_respects_roughness_and_removal() {
    let mut gpu = require_gpu(
        "ssr_3d_glossy_floor_reflects_overhead_spheres_and_respects_roughness_and_removal",
        &NegotiationPolicy::default(),
    );

    let mut ssr_renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: true,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new (SSR on) failed");

    let floor_data = generate_ground_plane(12.0, 12.0);
    let sphere_data = generate_uv_sphere(0.95, 24, 16);
    let floor = ssr_renderer
        .upload_mesh(&mut gpu, "ssr_floor", &floor_data)
        .unwrap();
    let sphere = ssr_renderer
        .upload_mesh(&mut gpu, "ssr_sphere", &sphere_data)
        .unwrap();

    let build_scene = |floor_roughness: f32, debug_view: DebugView3d| -> Scene3d {
        let mut red_orb = Material3d::pbr([0.96, 0.12, 0.10], 0.05, 0.65);
        red_orb.emissive_or_rim = [1.4, 0.08, 0.06];
        let mut green_orb = Material3d::pbr([0.10, 0.96, 0.24], 0.05, 0.65);
        green_orb.emissive_or_rim = [0.06, 1.4, 0.18];
        Scene3d {
            camera: Camera3d {
                position_world: [0.0, 1.35, 5.2],
                target_world: [0.0, 0.45, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 50.0,
            },
            ssr_max_distance: 14.0,
            ssr_intensity: 0.95,
            ssr_thickness: 0.85,
            ssr_max_roughness: 0.55,
            debug_view,
            items: vec![
                DrawItem3d {
                    mesh: floor,
                    position_world: [0.0, 0.0, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.10, 0.11, 0.14], 0.92, floor_roughness),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: sphere,
                    position_world: [-1.45, 1.10, -0.4],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: red_orb,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: sphere,
                    position_world: [1.45, 1.10, -0.4],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: green_orb,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Glossy mirror floor (roughness = 0.06) reflects BOTH crimson & emerald spheres in DebugView3d::Ssr!
    let (dbg_stats, _) = ssr_renderer
        .render_frame(&mut gpu, &build_scene(0.06, DebugView3d::Ssr), None)
        .unwrap();
    assert!(dbg_stats.ssr_enabled);
    assert!(dbg_stats.active_features.iter().any(|f| f == "ssr_3d"));
    let ssr_dbg_rgba = gpu
        .readback_rgba8(ssr_renderer.ldr_output_texture())
        .unwrap();
    let ssr_red_px = ssr_dbg_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 120 && px[0] > px[1].saturating_add(60))
        .count();
    let ssr_green_px = ssr_dbg_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > 120 && px[1] > px[0].saturating_add(60))
        .count();
    assert!(
        ssr_red_px > 250 && ssr_green_px > 250,
        "glossy floor DebugView3d::Ssr must reflect > 250 red & > 250 green pixels each, got red={ssr_red_px} green={ssr_green_px}"
    );

    // 2. Rough matte floor (roughness = 0.85 > ssr_max_roughness) produces ZERO SSR pixels!
    let _ = ssr_renderer
        .render_frame(&mut gpu, &build_scene(0.85, DebugView3d::Ssr), None)
        .unwrap();
    let matte_ssr_rgba = gpu
        .readback_rgba8(ssr_renderer.ldr_output_texture())
        .unwrap();
    let matte_bright_px = matte_ssr_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
        .count();
    assert_eq!(
        matte_bright_px, 0,
        "matte floor above ssr_max_roughness must produce 0 SSR pixels, got {matte_bright_px}"
    );

    // 3. Lit glossy scene WITH SSR visibly reflects spheres onto floor vs removable Ssr3dFeature OFF!
    let _ = ssr_renderer
        .render_frame(&mut gpu, &build_scene(0.06, DebugView3d::Lit), None)
        .unwrap();
    let lit_with_ssr = gpu
        .readback_rgba8(ssr_renderer.ldr_output_texture())
        .unwrap();
    ssr_renderer.destroy(&mut gpu).unwrap();

    let mut no_ssr_renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new (SSR off) failed");
    let _ = no_ssr_renderer
        .upload_mesh(&mut gpu, "ssr_floor", &floor_data)
        .unwrap();
    let _ = no_ssr_renderer
        .upload_mesh(&mut gpu, "ssr_sphere", &sphere_data)
        .unwrap();
    let (no_ssr_stats, _) = no_ssr_renderer
        .render_frame(&mut gpu, &build_scene(0.06, DebugView3d::Lit), None)
        .unwrap();
    assert!(!no_ssr_stats.ssr_enabled);
    assert!(!no_ssr_stats.active_features.iter().any(|f| f == "ssr_3d"));
    let lit_no_ssr = gpu
        .readback_rgba8(no_ssr_renderer.ldr_output_texture())
        .unwrap();
    let lit_ssr_diff_px = lit_with_ssr
        .as_chunks::<4>()
        .0
        .iter()
        .zip(lit_no_ssr.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 25 || a[1].abs_diff(b[1]) > 25 || a[2].abs_diff(b[2]) > 25
        })
        .count();
    assert!(
        lit_ssr_diff_px > 500,
        "enabling Ssr3dFeature must visibly reflect > 500 glossy floor pixels vs disabled SSR, got {lit_ssr_diff_px}"
    );
    eprintln!(
        "[gpu_3d_proof] ssr_ok: backend={:?} ssr_red_px={ssr_red_px} ssr_green_px={ssr_green_px} matte_px=0 lit_diff_px={lit_ssr_diff_px}",
        gpu.capabilities().backend,
    );

    no_ssr_renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn picking_3d_screen_rays_match_rendered_pixels_instances_gizmo_and_100km_invariance() {
    let mut gpu = require_gpu(
        "picking_3d_screen_rays_match_rendered_pixels_instances_gizmo_and_100km_invariance",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            shadow_map_size: 256,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let box_data = generate_box([0.65, 0.75, 0.55]);
    let sphere_data = generate_uv_sphere(0.70, 20, 14);
    let box_mesh = renderer
        .upload_mesh(&mut gpu, "pick_box", &box_data)
        .unwrap();
    let sphere_mesh = renderer
        .upload_mesh(&mut gpu, "pick_sphere", &sphere_data)
        .unwrap();
    let box_col = MeshCollider3d::from_mesh(&box_data);
    let sphere_col = MeshCollider3d::from_mesh(&sphere_data);
    let lookup = |m: MeshHandle3d| -> Option<&MeshCollider3d> {
        if m == box_mesh {
            Some(&box_col)
        } else if m == sphere_mesh {
            Some(&sphere_col)
        } else {
            None
        }
    };

    let build_scene = |offset: [f64; 3], debug_view: DebugView3d| -> Scene3d {
        Scene3d {
            camera: Camera3d {
                position_world: [offset[0], offset[1] + 1.4, offset[2] + 6.5],
                target_world: [offset[0], offset[1] + 0.6, offset[2]],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 60.0,
            },
            debug_view,
            items: vec![DrawItem3d {
                mesh: box_mesh,
                position_world: [offset[0] - 1.9, offset[1] + 0.75, offset[2] + 0.2],
                rotation_y_radians: 0.42,
                scale: [1.15, 1.0, 0.9],
                material: Material3d::pbr([0.92, 0.08, 0.08], 0.0, 0.6),
                casts_shadow: false,
                skin_joint_base: None,
            }],
            instanced_batches: vec![InstancedBatch3d {
                mesh: sphere_mesh,
                material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.6),
                casts_shadow: false,
                instances: vec![
                    MeshInstance3d::new(
                        [offset[0] + 0.1, offset[1] + 0.7, offset[2] + 0.4],
                        0.0,
                        [1.0, 1.0, 1.0],
                        [0.08, 0.92, 0.14],
                    ),
                    MeshInstance3d::new(
                        [offset[0] + 2.1, offset[1] + 0.7, offset[2] - 0.3],
                        0.0,
                        [1.0, 1.0, 1.0],
                        [0.10, 0.22, 0.95],
                    ),
                ],
            }],
            ..Scene3d::default()
        }
    };

    let scene_origin = build_scene([0.0, 0.0, 0.0], DebugView3d::Albedo);
    let _ = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let albedo_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let sample_px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).unwrap_or(0);
        [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
    };

    let probes: [([f64; 3], PickTarget3d, &str); 3] = [
        (
            [-1.9, 0.75, 0.2],
            PickTarget3d::Item { item_index: 0 },
            "red_box",
        ),
        (
            [0.1, 0.7, 0.4],
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 0,
            },
            "green_inst",
        ),
        (
            [2.1, 0.7, -0.3],
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 1,
            },
            "blue_inst",
        ),
    ];

    let mut box_hit_origin = None;
    for (world_center, expected_target, label) in probes {
        let proj = scene_origin
            .camera
            .project_world_to_screen(world_center, w, h)
            .expect("target must project on screen");
        let ray = scene_origin
            .camera
            .screen_pixel_to_ray(proj[0], proj[1], w, h);
        let picked = pick_scene_3d(&ray, &scene_origin, lookup, 100.0)
            .unwrap_or_else(|| panic!("ray through {label} missed"));
        assert_eq!(picked.target, expected_target, "wrong target for {label}");
        assert!(
            !pick_scene_all_3d(&ray, &scene_origin, lookup, 100.0).is_empty(),
            "pick_scene_all_3d must include {label}"
        );
        // Project the picked surface hit point back to screen pixels and verify the ACTUAL GPU color!
        let hit_screen = scene_origin
            .camera
            .project_world_to_screen(picked.hit.point_world, w, h)
            .expect("hit point projects on screen");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hx = (hit_screen[0].clamp(0.0, 319.0)) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hy = (hit_screen[1].clamp(0.0, 179.0)) as u32;
        let px = sample_px(&albedo_rgba, hx, hy);
        match label {
            "red_box" => {
                assert!(
                    px[0] > 180 && px[1] < 100 && px[2] < 100,
                    "expected red GPU pixel at ({hx},{hy}), got {px:?}"
                );
                box_hit_origin = Some((picked.hit, hx, hy));
            }
            "green_inst" => {
                assert!(
                    px[1] > 180 && px[0] < 100 && px[2] < 120,
                    "expected green GPU pixel at ({hx},{hy}), got {px:?}"
                );
            }
            "blue_inst" => {
                assert!(
                    px[2] > 180 && px[0] < 120 && px[1] < 140,
                    "expected blue GPU pixel at ({hx},{hy}), got {px:?}"
                );
            }
            _ => unreachable!(),
        }
    }

    // Draw an X-ray yellow ray_hit_gizmo at the picked point and verify both rendered gizmo pixels
    // AND bit-exact +100 km world-offset invariance!
    let (hit0, hx, hy) = box_hit_origin.expect("box hit present");
    let mut gizmo_origin = build_scene([0.0, 0.0, 0.0], DebugView3d::Lit);
    gizmo_origin.debug_lines.ray_hit_gizmo(
        &hit0,
        0.35,
        [1.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        true,
    );
    let (gizmo_stats, _) = renderer
        .render_frame(&mut gpu, &gizmo_origin, None)
        .unwrap();
    assert_eq!(gizmo_stats.debug_line_segments_drawn, 4);
    let gizmo_origin_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let mut yellow_near_hit = 0u32;
    for dy in hy.saturating_sub(8)..=(hy + 8).min(h - 1) {
        for dx in hx.saturating_sub(8)..=(hx + 8).min(w - 1) {
            let p = sample_px(&gizmo_origin_rgba, dx, dy);
            if p[0] > 170 && p[1] > 170 && p[2] < 120 {
                yellow_near_hit += 1;
            }
        }
    }
    assert!(
        yellow_near_hit >= 5,
        "expected yellow ray_hit_gizmo pixels near ({hx},{hy}), got {yellow_near_hit}"
    );

    // Repeat at (+100 km, -5 km, +100 km): BOTH picked RayHit3d AND rendered gizmo frame must be bit-identical!
    let shift = [100_000.0, -5_000.0, 100_000.0];
    let mut gizmo_far = build_scene(shift, DebugView3d::Lit);
    let proj_far = gizmo_far
        .camera
        .project_world_to_screen([shift[0] - 1.9, shift[1] + 0.75, shift[2] + 0.2], w, h)
        .expect("far projection");
    let ray_far = gizmo_far
        .camera
        .screen_pixel_to_ray(proj_far[0], proj_far[1], w, h);
    let picked_far = pick_scene_3d(&ray_far, &gizmo_far, lookup, 100.0).expect("far box pick");
    assert_eq!(picked_far.target, PickTarget3d::Item { item_index: 0 });
    assert_eq!(picked_far.hit.distance.to_bits(), hit0.distance.to_bits());
    assert_eq!(picked_far.hit.normal_world, hit0.normal_world);
    assert_eq!(picked_far.hit.triangle_index, hit0.triangle_index);
    gizmo_far.debug_lines.ray_hit_gizmo(
        &picked_far.hit,
        0.35,
        [1.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        true,
    );
    let _ = renderer.render_frame(&mut gpu, &gizmo_far, None).unwrap();
    let gizmo_far_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_far_diff = gizmo_origin_rgba
        .iter()
        .zip(gizmo_far_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_far_diff, 0,
        "picked gizmo frame at +100 km must be bit-identical to origin, got max_diff={max_far_diff}"
    );
    eprintln!(
        "[gpu_3d_proof] picking_ok: backend={:?} targets=3 gizmo_yellow_px={yellow_near_hit} hit_dist={:.3} 100km_exact=true",
        gpu.capabilities().backend,
        hit0.distance,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn morph_targets_3d_glb_roundtrip_deforms_mesh_shadow_and_survives_device_loss() {
    // 1. Author a base box + 2 morph targets ("tower_stretch" + "crown_flare") and round-trip via .glb!
    let base = generate_box([0.55, 0.55, 0.55]);
    let mut tall = base.clone();
    for v in &mut tall.vertices {
        if v.position[1] > 0.0 {
            v.position[1] += 1.65;
            v.position[0] *= 1.45;
            v.position[2] *= 1.45;
            let n = glam::Vec3::new(v.normal[0] + 0.35, v.normal[1] + 0.45, v.normal[2] + 0.25)
                .normalize();
            v.normal = n.to_array();
        }
    }
    let mut flare = base.clone();
    for v in &mut flare.vertices {
        if v.position[1] > 0.0 {
            v.position[0] *= 1.8;
        }
    }
    let t_tall = MorphTarget3d::from_mesh_delta("tower_stretch", &base, &tall).unwrap();
    let t_flare = MorphTarget3d::from_mesh_delta("crown_flare", &base, &flare).unwrap();
    let authored = MorphMesh3d {
        base_mesh: base,
        targets: vec![t_tall, t_flare],
        default_weights: vec![0.0, 0.0],
    };
    let mat = Material3d::pbr([0.92, 0.32, 0.18], 0.1, 0.38);
    let glb = encode_glb_with_morph_targets("morph_tower", &authored, &mat, None, None, None);
    let parsed = parse_glb(&glb).expect("morph GLB parse failed");
    assert_eq!(parsed.primitives.len(), 1);
    let morph = parsed.primitives[0].to_morph_mesh();
    assert_eq!(morph.target_count(), 2);
    assert_eq!(morph.target_index("tower_stretch"), Some(0));
    assert_eq!(morph.target_index("crown_flare"), Some(1));

    let clip = MorphClip3d {
        name: "grow".to_owned(),
        duration_s: 1.0,
        target_count: 2,
        keyframes: vec![
            MorphWeightKeyframe3d {
                time_s: 0.0,
                weights: vec![0.0, 0.0],
            },
            MorphWeightKeyframe3d {
                time_s: 1.0,
                weights: vec![1.0, 0.5],
            },
        ],
    };

    let mut gpu = require_gpu(
        "morph_targets_3d_glb_roundtrip_deforms_mesh_shadow_and_survives_device_loss",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let floor_data = generate_ground_plane(10.0, 10.0);
    let floor = renderer
        .upload_mesh(&mut gpu, "morph_floor", &floor_data)
        .unwrap();
    let mesh_h = renderer
        .upload_mesh(&mut gpu, "morph_tower", &morph.base_mesh)
        .unwrap();

    let build_scene = |debug_view: DebugView3d| -> Scene3d {
        Scene3d {
            camera: Camera3d {
                position_world: [0.0, 2.3, 6.2],
                target_world: [0.0, 1.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 50.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.75, 0.55, 0.35],
                color: [1.0, 0.98, 0.92],
                intensity: 2.6,
                shadow_extent: 8.0,
                shadow_far_extent: 22.0,
                csm_split_distance: 10.0,
                csm_max_distance: 36.0,
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            debug_view,
            items: vec![
                DrawItem3d {
                    mesh: floor,
                    position_world: [0.0, 0.0, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.75, 0.76, 0.78], 0.0, 0.85),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: mesh_h,
                    position_world: [0.0, 0.55, 0.0],
                    rotation_y_radians: 0.25,
                    scale: [1.0, 1.0, 1.0],
                    material: mat,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 2. Render rest-pose Lit + ShadowFactor + WorldNormal.
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::Lit), None)
        .unwrap();
    let rest_lit = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::ShadowFactor), None)
        .unwrap();
    let rest_shadow = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::WorldNormal), None)
        .unwrap();
    let rest_normal = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 3. Evaluate morph targets at fixed tick 60/60 (weights = [1.0, 0.5]) and stream live in-place!
    let weights_full = clip.sample_at_tick(60, 60, false);
    let mut scratch_verts = Vec::with_capacity(morph.base_mesh.vertices.len());
    morph.evaluate_into(&weights_full, &mut scratch_verts);
    renderer
        .update_mesh_vertices(&mut gpu, mesh_h, &scratch_verts)
        .expect("in-place morph vertex update must succeed");

    // Wrong vertex count returns structured error cleanly without panicking.
    assert!(
        renderer
            .update_mesh_vertices(&mut gpu, mesh_h, &scratch_verts[..1])
            .is_err()
    );

    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::Lit), None)
        .unwrap();
    let morphed_lit = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::ShadowFactor), None)
        .unwrap();
    let morphed_shadow = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::WorldNormal), None)
        .unwrap();
    let morphed_normal = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let count_diff = |a: &[u8], b: &[u8], thresh: u8| -> usize {
        a.as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0.iter())
            .filter(|(p, q)| {
                p[0].abs_diff(q[0]) > thresh
                    || p[1].abs_diff(q[1]) > thresh
                    || p[2].abs_diff(q[2]) > thresh
            })
            .count()
    };
    let lit_diff = count_diff(&rest_lit, &morphed_lit, 24);
    let shadow_diff = count_diff(&rest_shadow, &morphed_shadow, 24);
    let normal_diff = count_diff(&rest_normal, &morphed_normal, 18);
    assert!(
        lit_diff > 1500,
        "morphed mesh must visibly deform > 1500 Lit pixels, got {lit_diff}"
    );
    assert!(
        shadow_diff > 400,
        "morphed mesh must visibly elongate > 400 cast shadow pixels, got {shadow_diff}"
    );
    assert!(
        normal_diff > 1500,
        "morphed mesh must visibly change > 1500 WorldNormal pixels, got {normal_diff}"
    );

    // 4. Device-loss recovery must preserve the streamed morphed vertex buffer bit-identically!
    gpu.recreate_device_blocking()
        .expect("recreate_device_blocking after morph update failed");
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(DebugView3d::Lit), None)
        .unwrap();
    let recovered_lit = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_rec_diff = morphed_lit
        .iter()
        .zip(recovered_lit.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_rec_diff, 0,
        "morphed vertex buffer must survive device loss bit-identically, got max_diff={max_rec_diff}"
    );
    eprintln!(
        "[gpu_3d_proof] morph_targets_ok: backend={:?} lit_diff={lit_diff} shadow_diff={shadow_diff} normal_diff={normal_diff} recovery_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn billboards_trails_and_particles_3d_depth_occlusion_and_100km_invariance() {
    let mut gpu = require_gpu(
        "billboards_trails_and_particles_3d_depth_occlusion_and_100km_invariance",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: true,
            msaa_samples: 4,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let wall_mesh = renderer
        .upload_mesh(&mut gpu, "bb_wall", &generate_box([1.8, 1.8, 0.25]))
        .unwrap();

    let build_scene =
        |offset: [f64; 3], include_front_fx: bool, include_hidden_bb: bool| -> Scene3d {
            let mut scene = Scene3d {
                camera: Camera3d {
                    position_world: [offset[0], offset[1] + 0.5, offset[2] + 6.5],
                    target_world: [offset[0], offset[1] + 0.5, offset[2]],
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 44.0_f32.to_radians(),
                    near: 0.2,
                    far: 60.0,
                },
                sky_horizon: [0.04, 0.05, 0.08],
                sky_zenith: [0.02, 0.03, 0.06],
                bloom_threshold: 0.9,
                bloom_intensity: 0.45,
                items: vec![DrawItem3d {
                    mesh: wall_mesh,
                    position_world: [offset[0], offset[1] + 0.5, offset[2]],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.08, 0.09, 0.12], 0.0, 0.9),
                    casts_shadow: false,
                    skin_joint_base: None,
                }],
                ..Scene3d::default()
            };
            if include_hidden_bb {
                // Bright green billboard placed BEHIND the opaque wall at z = -1.5 must be occluded!
                scene.billboards.push_billboard(Billboard3d {
                    position_world: [offset[0], offset[1] + 0.5, offset[2] - 1.5],
                    size: [1.4, 1.4],
                    rotation_rad: 0.0,
                    color_hdr: [0.05, 3.0, 0.10, 1.0],
                    orientation: BillboardOrientation3d::Spherical,
                    shape: BillboardShape3d::SoftDisk,
                    blend: BillboardBlend3d::Additive,
                });
            }
            if include_front_fx {
                // 1. Deterministic fixed-tick 3D fire/spark particle fountain in front-left of wall.
                let mut pool = ParticlePool3d::new(
                    ParticleEmitter3dConfig {
                        origin_world: [offset[0] - 1.2, offset[1] + 0.1, offset[2] + 1.4],
                        spawn_radius: 0.15,
                        direction: [0.0, 1.0, 0.0],
                        cone_half_angle_rad: 0.35,
                        speed_range: [1.2, 2.0],
                        gravity: [0.0, -1.2, 0.0],
                        drag: 0.2,
                        lifetime_range_s: [0.8, 1.2],
                        size_range: [0.42, 0.22],
                        start_color_hdr: [2.8, 0.9, 0.15, 0.95],
                        end_color_hdr: [1.4, 0.25, 0.05, 0.4],
                        shape: BillboardShape3d::SparkStar,
                        blend: BillboardBlend3d::Additive,
                    },
                    48,
                    0x51A2_3400_BEEF_1234,
                );
                for _ in 0..25 {
                    pool.step_tick(1.0 / 60.0, 2);
                }
                pool.emit_billboards(&mut scene.billboards);

                // 2. Cylindrical alpha-blended cyan shockwave ring on the right.
                scene.billboards.push_billboard(Billboard3d {
                    position_world: [offset[0] + 1.15, offset[1] + 0.65, offset[2] + 1.4],
                    size: [1.25, 1.25],
                    rotation_rad: 0.0,
                    color_hdr: [0.10, 1.25, 1.80, 0.92],
                    orientation: BillboardOrientation3d::CylindricalY,
                    shape: BillboardShape3d::Ring,
                    blend: BillboardBlend3d::Alpha,
                });

                // 3. View-aligned HDR magenta ribbon trail sweeping across center-front.
                scene.billboards.push_trail(RibbonTrail3d {
                    points: vec![
                        TrailPoint3d {
                            position_world: [offset[0] - 0.8, offset[1] - 0.4, offset[2] + 1.6],
                            width: 0.28,
                            color_hdr: [2.2, 0.15, 2.0, 0.95],
                        },
                        TrailPoint3d {
                            position_world: [offset[0], offset[1] + 0.35, offset[2] + 1.6],
                            width: 0.34,
                            color_hdr: [2.5, 0.20, 2.3, 0.95],
                        },
                        TrailPoint3d {
                            position_world: [offset[0] + 0.9, offset[1] - 0.2, offset[2] + 1.6],
                            width: 0.20,
                            color_hdr: [2.0, 0.15, 1.8, 0.85],
                        },
                    ],
                    blend: BillboardBlend3d::Additive,
                    soft_edges: true,
                });
            }
            scene
        };

    // 1. Billboard behind opaque wall must produce ZERO bright green pixels (depth-tested!).
    let (hidden_stats, _) = renderer
        .render_frame(&mut gpu, &build_scene([0.0, 0.0, 0.0], false, true), None)
        .unwrap();
    assert_eq!(hidden_stats.billboard_quads_drawn, 1);
    let hidden_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let occluded_green_px = hidden_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > 120 && px[1] > px[0].saturating_add(50))
        .count();
    assert_eq!(
        occluded_green_px, 0,
        "billboard behind opaque wall must be occluded by depth buffer, got {occluded_green_px}"
    );

    // 2. Visible particle fountain + cylindrical ring + magenta ribbon trail render cleanly!
    let (fx_stats, _) = renderer
        .render_frame(&mut gpu, &build_scene([0.0, 0.0, 0.0], true, false), None)
        .unwrap();
    assert!(
        fx_stats.billboard_quads_drawn >= 20,
        "expected >= 20 billboard/trail quads, got {}",
        fx_stats.billboard_quads_drawn
    );
    let fx_origin_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let warm_spark_px = fx_origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 160 && px[0] > px[2].saturating_add(60))
        .count();
    let cyan_ring_px = fx_origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > 140 && px[1] > 110 && px[2] > px[0].saturating_add(60))
        .count();
    let magenta_trail_px = fx_origin_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 140 && px[2] > 130 && px[0] > px[1].saturating_add(50))
        .count();
    assert!(
        warm_spark_px > 200 && cyan_ring_px > 120 && magenta_trail_px > 120,
        "expected bright sparks ({warm_spark_px}), cyan ring ({cyan_ring_px}), and magenta trail ({magenta_trail_px})"
    );

    // 3. +100 km world shift renders 100% bit-identically (max_diff == 0)!
    let shift = [100_000.0, -5_000.0, 100_000.0];
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(shift, true, false), None)
        .unwrap();
    let fx_far_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_far_diff = fx_origin_rgba
        .iter()
        .zip(fx_far_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_far_diff, 0,
        "3D billboards/particles/trails at +100 km must be bit-identical to origin, got max_diff={max_far_diff}"
    );
    eprintln!(
        "[gpu_3d_proof] particles_trails_ok: backend={:?} quads={} occluded_green_px=0 sparks={warm_spark_px} ring={cyan_ring_px} trail={magenta_trail_px} 100km_exact=true",
        gpu.capabilities().backend,
        fx_stats.billboard_quads_drawn,
    );

    // 4. Bonus live 5-joint 3D FABRIK IK visual proof on the same renderer!
    let joints: Vec<Joint3d> = (0..5u32)
        .map(|i| Joint3d {
            name: format!("chain_{i}"),
            parent: i.checked_sub(1),
            rest_local: JointTransform3d {
                translation: [0.0, if i == 0 { 0.0 } else { 0.65 }, 0.0],
                ..JointTransform3d::default()
            },
            inverse_bind_matrix: glam::Mat4::from_translation(glam::Vec3::new(
                0.0,
                -(i as f32) * 0.65,
                0.0,
            ))
            .to_cols_array_2d(),
        })
        .collect();
    let chain_skel = Skeleton3d { joints };
    let mut fabrik_pose = chain_skel.rest_pose();
    let fabrik_target = [1.45, 1.35, 0.35];
    let fabrik_res = solve_fabrik_ik(
        &chain_skel,
        &mut fabrik_pose,
        &FabrikIk3d {
            chain_joints: vec![0, 1, 2, 3, 4],
            target_model_space: fabrik_target,
            pole_model_space: Some([0.0, 1.2, 2.5]),
            max_iterations: 24,
            tolerance: 1e-3,
            weight: 1.0,
        },
    );
    assert!(fabrik_res.solved && fabrik_res.residual_error < 5e-3);
    let mut fabrik_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 1.3, 5.5],
            target_world: [0.5, 1.0, 0.0],
            ..Camera3d::default()
        },
        sky_horizon: [0.02, 0.02, 0.03],
        sky_zenith: [0.01, 0.01, 0.02],
        ..Scene3d::default()
    };
    fabrik_scene.debug_lines.skeleton_bones(
        &chain_skel,
        &fabrik_pose,
        [0.0, 0.0, 0.0],
        SkeletonDebugStyle3d {
            bone_color: [0.1, 1.0, 0.3, 1.0],
            joint_color: [1.0, 0.9, 0.1, 1.0],
            joint_radius: 0.12,
            overlay: true,
        },
    );
    let (fabrik_stats, _) = renderer
        .render_frame(&mut gpu, &fabrik_scene, None)
        .unwrap();
    assert_eq!(fabrik_stats.debug_line_segments_drawn, 19); // 4 bones + 5 * 3 joint cross axes
    let fabrik_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let proj_tip = fabrik_scene
        .camera
        .project_world_to_screen(
            [
                f64::from(fabrik_target[0]),
                f64::from(fabrik_target[1]),
                f64::from(fabrik_target[2]),
            ],
            320,
            180,
        )
        .expect("FABRIK target projects on screen");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (tx, ty) = (
        proj_tip[0].clamp(0.0, 319.0) as u32,
        proj_tip[1].clamp(0.0, 179.0) as u32,
    );
    let mut tip_lit_px = 0u32;
    for dy in ty.saturating_sub(6)..=(ty + 6).min(179) {
        for dx in tx.saturating_sub(6)..=(tx + 6).min(319) {
            let i = usize::try_from((dy * 320 + dx) * 4).unwrap_or(0);
            if fabrik_rgba[i] > 140 || fabrik_rgba[i + 1] > 140 {
                tip_lit_px += 1;
            }
        }
    }
    assert!(
        tip_lit_px >= 6,
        "FABRIK end-effector joint marker must render right on target pixel ({tx},{ty}), got {tip_lit_px}"
    );
    eprintln!(
        "[gpu_3d_proof] fabrik_3d_ok: backend={:?} iters={} err={:.5} tip_px={tip_lit_px}",
        gpu.capabilities().backend,
        fabrik_res.iterations_used,
        fabrik_res.residual_error,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn terrain_3d_heightfield_biome_pbr_shadows_picking_and_100km_invariance() {
    let mut gpu = require_gpu(
        "terrain_3d_heightfield_biome_pbr_shadows_picking_and_100km_invariance",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 320,
            height: 180,
            shadow_map_size: 256,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let hf0 = Heightfield3d::generate_procedural_hills(25, 25, 0.75, [-9.0, 0.0, -9.0], 3.8, 1337);
    let terrain_mesh_data = hf0.build_mesh(TerrainChunkConfig3d {
        stride: 1,
        skirt_depth: 0.5,
        uv_repeat: 1.0,
    });
    let biome_pbr = hf0.generate_biome_pbr_textures(64);
    let terrain_tex = renderer
        .upload_pbr_texture_set(&mut gpu, "terrain_biome", &biome_pbr)
        .unwrap();
    let terrain_mesh = renderer
        .upload_mesh(&mut gpu, "terrain_hills", &terrain_mesh_data)
        .unwrap();
    let beacon_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "terrain_beacon",
            &generate_uv_sphere(0.45, 16, 12),
        )
        .unwrap();
    let terrain_col = MeshCollider3d::from_mesh(&terrain_mesh_data);

    let build_scene = |offset: [f64; 3], debug_view: DebugView3d| -> Scene3d {
        let origin = [-9.0 + offset[0], offset[1], -9.0 + offset[2]];
        let hf = Heightfield3d::generate_procedural_hills(25, 25, 0.75, origin, 3.8, 1337);
        let beacon_y = hf
            .sample_height_world(offset[0], offset[2])
            .expect("center inside terrain")
            + 0.45;
        let mut terrain_mat = Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.85);
        terrain_mat.textures = terrain_tex;
        terrain_mat.use_orm_maps = true;
        terrain_mat.normal_strength = 1.0;

        Scene3d {
            camera: Camera3d {
                position_world: [offset[0], offset[1] + 6.5, offset[2] + 10.5],
                target_world: [offset[0], offset[1] + 1.6, offset[2] - 0.5],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 80.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.78, 0.34, 0.42],
                color: [1.0, 0.96, 0.90],
                intensity: 2.8,
                shadow_focus_world: offset,
                shadow_extent: 12.0,
                shadow_far_extent: 28.0,
                csm_split_distance: 14.0,
                csm_max_distance: 45.0,
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            debug_view,
            items: vec![
                DrawItem3d {
                    mesh: terrain_mesh,
                    position_world: origin,
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: terrain_mat,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: beacon_mesh,
                    position_world: [offset[0], beacon_y, offset[2]],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.95, 0.18, 0.14], 0.1, 0.35),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let scene0 = build_scene([0.0, 0.0, 0.0], DebugView3d::Lit);
    let _ = renderer.render_frame(&mut gpu, &scene0, None).unwrap();
    let lit0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let _ = renderer
        .render_frame(
            &mut gpu,
            &build_scene([0.0, 0.0, 0.0], DebugView3d::Albedo),
            None,
        )
        .unwrap();
    let albedo0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let _ = renderer
        .render_frame(
            &mut gpu,
            &build_scene([0.0, 0.0, 0.0], DebugView3d::ShadowFactor),
            None,
        )
        .unwrap();
    let shadow0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Multi-biome terrain shows lush green meadow AND bright alpine peaks AND hill/beacon self-shadows!
    let grass_px = albedo0
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(20) && px[1] > px[2].saturating_add(15))
        .count();
    let snow_px = albedo0
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 180 && px[1] > 180 && px[2] > 180)
        .count();
    let shadowed_px = shadow0
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] < 120 && px[1] < 120 && px[2] < 120)
        .count();
    assert!(
        grass_px > 2000 && snow_px > 100 && shadowed_px > 500,
        "terrain must display grass ({grass_px}), snow ({snow_px}), and self-shadows ({shadowed_px})"
    );

    // Viewport picking on a terrain hill agrees with Heightfield3d::sample_height_world!
    let pick_ray = scene0.camera.screen_pixel_to_ray(120.0, 125.0, 320, 180);
    let pick_hit = pick_scene_3d(
        &pick_ray,
        &scene0,
        |m| (m == terrain_mesh).then_some(&terrain_col),
        100.0,
    )
    .expect("screen ray over terrain must strike hill mesh");
    let sampled_y = hf0
        .sample_height_world(pick_hit.hit.point_world[0], pick_hit.hit.point_world[2])
        .expect("picked point inside terrain bounds");
    assert!(
        (pick_hit.hit.point_world[1] - sampled_y).abs() < 5e-3,
        "picked terrain elevation ({}) != sample_height_world ({sampled_y})",
        pick_hit.hit.point_world[1]
    );

    // +100 km world shift renders 100% bit-identically!
    let shift = [100_000.0, -5_000.0, 100_000.0];
    let _ = renderer
        .render_frame(&mut gpu, &build_scene(shift, DebugView3d::Lit), None)
        .unwrap();
    let lit_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_far_diff = lit0
        .iter()
        .zip(lit_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_far_diff, 0,
        "terrain at +100 km must be bit-identical to origin, got max_diff={max_far_diff}"
    );
    eprintln!(
        "[gpu_3d_proof] terrain_ok: backend={:?} grass_px={grass_px} snow_px={snow_px} shadow_px={shadowed_px} pick_err={:.5} 100km_exact=true",
        gpu.capabilities().backend,
        (pick_hit.hit.point_world[1] - sampled_y).abs(),
    );

    // 4-Cascade 2x2 CSM Vista proof: verify ALL 4 cascades (C0=emerald, C1=azure, C2=gold, C3=crimson)
    // appear across a 42m ground plane with shadows active!
    let runway_mesh = renderer
        .upload_mesh(&mut gpu, "csm4_runway", &generate_ground_plane(18.0, 26.0))
        .unwrap();
    let csm4_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 4.2, 18.0],
            target_world: [0.0, 0.0, -10.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.2,
            far: 90.0,
        },
        sun: DirectionalLight3d {
            direction_to_light: [0.45, 0.85, 0.35],
            shadow_extent: 8.5,
            shadow_far_extent: 22.0,
            csm_split_distance: 10.0,
            csm_max_distance: 40.0,
            shadow_focus_world: [0.0, 0.0, 0.0],
            stabilize_texels: true,
            ..DirectionalLight3d::default()
        },
        debug_view: DebugView3d::ShadowCascades,
        items: vec![DrawItem3d {
            mesh: runway_mesh,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.8),
            casts_shadow: true,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    let (csm4_stats, _) = renderer.render_frame(&mut gpu, &csm4_scene, None).unwrap();
    assert_eq!(csm4_stats.shadow_draws, 4);
    let csm4_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let c0_emerald = csm4_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(45) && px[1] > px[2].saturating_add(25))
        .count();
    let c1_azure = csm4_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > px[0].saturating_add(45) && px[2] > px[1].saturating_add(15))
        .count();
    let c2_gold = csm4_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 170 && px[1] > 140 && px[2] < 110)
        .count();
    let c3_crimson = csm4_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 170 && px[2] > 100 && px[0] > px[1].saturating_add(55))
        .count();
    assert!(
        c0_emerald > 1000 && c1_azure > 1000 && c2_gold > 1000 && c3_crimson > 500,
        "all 4 CSM cascades must render visibly across 40m vista: C0={c0_emerald} C1={c1_azure} C2={c2_gold} C3={c3_crimson}"
    );
    eprintln!(
        "[gpu_3d_proof] csm4_ok: backend={:?} C0={c0_emerald} C1={c1_azure} C2={c2_gold} C3={c3_crimson}",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn gpu_compute_ibl_prefilter_and_post_fx_grading_work_across_tiers() {
    let mut gpu = require_gpu(
        "gpu_compute_ibl_prefilter_and_post_fx_grading_work_across_tiers",
        &NegotiationPolicy::default(),
    );
    let w = 240u32;
    let h = 160u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("Renderer3d::new failed");

    let sphere = renderer
        .upload_mesh(&mut gpu, "ibl_sphere", &generate_uv_sphere(1.0, 24, 16))
        .unwrap();
    let box_mesh = renderer
        .upload_mesh(&mut gpu, "ca_bar", &generate_box([0.9, 2.4, 0.25]))
        .unwrap();

    // 1. Custom crimson-sun octahedral base mip 0 -> GPU @compute prefilter (Tier1+) or CPU (Tier0).
    let base_mip0 = PrefilteredEnvMap3d::render_base_mip0_from_sky(
        [1.8, 0.14, 0.22],
        [1.4, 0.16, 0.28],
        [0.14, 0.05, 0.08],
        [0.0, 0.55, 0.84],
        [3.6, 0.45, 0.55],
        1.4,
    );
    let report = renderer
        .prefilter_environment_from_base_mip0(&mut gpu, &base_mip0)
        .unwrap();
    let expect_compute = gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers;
    assert_eq!(report.used_gpu_compute, expect_compute);
    assert_eq!(report.mips_generated, 5);

    let ibl_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 5.4],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 42.0_f32.to_radians(),
            near: 0.2,
            far: 40.0,
        },
        debug_view: DebugView3d::SpecularIbl,
        items: vec![
            // Left: mirror-smooth chrome (samples mip ~0.3)
            DrawItem3d {
                mesh: sphere,
                position_world: [-1.35, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([1.0, 1.0, 1.0], 1.0, 0.08),
                casts_shadow: false,
                skin_joint_base: None,
            },
            // Right: rough brushed metal (samples high prefiltered mips 3..4)
            DrawItem3d {
                mesh: sphere,
                position_world: [1.35, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([1.0, 1.0, 1.0], 1.0, 0.85),
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };

    renderer.render_frame(&mut gpu, &ibl_scene, None).unwrap();
    let gpu_ibl_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * w + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    // Left smooth sphere center ~(72, 80) and right rough sphere center ~(168, 80) must both show strong crimson IBL!
    let smooth_px = px_at(&gpu_ibl_rgba, 72, 80);
    let rough_px = px_at(&gpu_ibl_rgba, 168, 80);
    assert!(
        smooth_px[0] > 140 && smooth_px[0] > smooth_px[1].saturating_mul(2),
        "smooth metallic sphere must reflect crimson GPU-prefiltered IBL, got {smooth_px:?}"
    );
    assert!(
        rough_px[0] > 90 && rough_px[0] > rough_px[1].saturating_mul(2),
        "rough metallic sphere must reflect prefiltered high-mip crimson IBL, got {rough_px:?}"
    );

    // Cross-verify GPU @compute prefiltered output against CPU fallback PrefilteredEnvMap3d::from_octahedral_mip0!
    let cpu_env = PrefilteredEnvMap3d::from_octahedral_mip0(&base_mip0).unwrap();
    renderer.set_environment_ibl(&mut gpu, &cpu_env).unwrap();
    renderer.render_frame(&mut gpu, &ibl_scene, None).unwrap();
    let cpu_ibl_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_ibl_diff = gpu_ibl_rgba
        .iter()
        .zip(cpu_ibl_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_ibl_diff <= 4,
        "GPU @compute specular IBL prefilter must closely match CPU fallback (max_diff={max_ibl_diff})"
    );

    // 2. Post-FX Color Grading, Vignette & Chromatic Aberration proofs!
    let base_post_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 5.2],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.2,
            far: 40.0,
        },
        sky_horizon: [0.55, 0.72, 0.96],
        sky_zenith: [0.14, 0.36, 0.82],
        items: vec![
            // Vivid emerald sphere at center
            DrawItem3d {
                mesh: sphere,
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [0.95, 0.95, 0.95],
                material: Material3d::pbr([0.12, 0.92, 0.24], 0.0, 0.45),
                casts_shadow: false,
                skin_joint_base: None,
            },
            // High-contrast bright white pillar near right edge for chromatic aberration fringe proof
            DrawItem3d {
                mesh: box_mesh,
                position_world: [2.35, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d {
                    emissive_or_rim: [2.2, 2.2, 2.2],
                    ..Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.8)
                },
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };

    renderer
        .render_frame(&mut gpu, &base_post_scene, None)
        .unwrap();
    let neutral_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let neutral_center = px_at(&neutral_rgba, w / 2, h / 2);
    let neutral_corner = px_at(&neutral_rgba, 6, 6);
    assert!(
        neutral_center[1] > neutral_center[0].saturating_add(40),
        "neutral center sphere should be vivid green, got {neutral_center:?}"
    );

    // 2a. Saturation = 0.0 produces true grayscale across the entire frame!
    let mut gray_scene = base_post_scene.clone();
    gray_scene.post_fx.saturation = 0.0;
    renderer.render_frame(&mut gpu, &gray_scene, None).unwrap();
    let gray_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_chroma = gray_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| {
            let hi = px[0].max(px[1]).max(px[2]);
            let lo = px[0].min(px[1]).min(px[2]);
            hi.saturating_sub(lo)
        })
        .max()
        .unwrap_or(0);
    assert!(
        max_chroma <= 2,
        "saturation=0.0 must output grayscale everywhere, got max_chroma={max_chroma}"
    );

    // 2b. Warm temperature + vignette warms center while strongly darkening corners!
    let mut warm_vig_scene = base_post_scene.clone();
    warm_vig_scene.post_fx.temperature = 0.95;
    warm_vig_scene.post_fx.vignette_intensity = 0.92;
    warm_vig_scene.post_fx.vignette_smoothness = 0.45;
    renderer
        .render_frame(&mut gpu, &warm_vig_scene, None)
        .unwrap();
    let wv_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let wv_corner = px_at(&wv_rgba, 6, 6);
    // Sample un-vignetted sky at (w/2, 42) where radial r = 0.475 < (1.0 - smoothness = 0.55).
    let wv_sky_mid = px_at(&wv_rgba, w / 2, 42);
    let neutral_sky_mid = px_at(&neutral_rgba, w / 2, 42);
    assert!(
        wv_corner[2] * 2 < neutral_corner[2],
        "vignette must strongly darken top-left corner ({neutral_corner:?} -> {wv_corner:?})"
    );
    assert!(
        wv_sky_mid[0] > neutral_sky_mid[0] && wv_sky_mid[2] < neutral_sky_mid[2],
        "warm temperature must raise red & lower blue ({neutral_sky_mid:?} -> {wv_sky_mid:?})"
    );

    // 2c. Chromatic aberration creates clear R/B fringe separation on the right-edge white pillar!
    let mut ca_scene = base_post_scene;
    ca_scene.sky_horizon = [0.02, 0.02, 0.02];
    ca_scene.sky_zenith = [0.02, 0.02, 0.02];
    ca_scene.ground_ambient = [0.02, 0.02, 0.02];
    renderer.render_frame(&mut gpu, &ca_scene, None).unwrap();
    let ca_off_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    ca_scene.post_fx.chromatic_aberration = 0.035;
    renderer.render_frame(&mut gpu, &ca_scene, None).unwrap();
    let ca_on_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Scan vertical pillar band (x = 160..238, y = 60..100) for crisp R/B chromatic fringes!
    let fringe_count = |buf: &[u8]| -> usize {
        (60..100)
            .flat_map(|y| (160..w - 2).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let p = px_at(buf, x, y);
                p[0].abs_diff(p[2]) > 35
            })
            .count()
    };
    let ca_off_fringe = fringe_count(&ca_off_rgba);
    let ca_on_fringe = fringe_count(&ca_on_rgba);
    assert!(
        ca_off_fringe == 0 && ca_on_fringe >= 80,
        "chromatic aberration must separate R/B fringes on edge pillar: off={ca_off_fringe} on={ca_on_fringe}"
    );

    eprintln!(
        "[gpu_3d_proof] ibl_compute_and_postfx_ok: backend={:?} compute_ibl={} smooth={smooth_px:?} rough={rough_px:?} max_ibl_diff={max_ibl_diff} max_gray_chroma={max_chroma} corner={neutral_corner:?}->{wv_corner:?} ca_fringe_px={ca_on_fringe}",
        gpu.capabilities().backend,
        report.used_gpu_compute,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_environment_probe_captures_offscreen_walls_specular_and_sh_bounce_at_100km() {
    let mut gpu = require_gpu(
        "live_3d_environment_probe_captures_offscreen_walls_specular_and_sh_bounce_at_100km",
        &NegotiationPolicy::default(),
    );
    let w = 240u32;
    let h = 160u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("Renderer3d::new failed");

    let sphere = renderer
        .upload_mesh(&mut gpu, "probe_sphere", &generate_uv_sphere(1.0, 24, 16))
        .unwrap();
    let wall_z = renderer
        .upload_mesh(&mut gpu, "probe_wall_z", &generate_box([8.0, 8.0, 0.4]))
        .unwrap();
    let wall_x = renderer
        .upload_mesh(&mut gpu, "probe_wall_x", &generate_box([0.4, 8.0, 8.0]))
        .unwrap();

    let build_room = |offset: [f64; 3], hero_mat: Material3d| -> Scene3d {
        let p = |d: [f64; 3]| [offset[0] + d[0], offset[1] + d[1], offset[2] + d[2]];
        Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 0.0, 2.8]),
                target_world: p([0.0, 0.0, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 48.0_f32.to_radians(),
                near: 0.2,
                far: 40.0,
            },
            sun: DirectionalLight3d {
                intensity: 0.0,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.02, 0.02, 0.04],
            sky_zenith: [0.02, 0.02, 0.04],
            ground_ambient: [0.02, 0.02, 0.04],
            items: vec![
                // Item 0: Hero sphere at room center (skipped during probe capture!)
                DrawItem3d {
                    mesh: sphere,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: hero_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Item 1: Bright glowing CRIMSON wall BEHIND the camera (+Z = +4.2), completely offscreen!
                DrawItem3d {
                    mesh: wall_z,
                    position_world: p([0.0, 0.0, 4.2]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d {
                        emissive_or_rim: [3.2, 0.08, 0.08],
                        ..Material3d::pbr([1.0, 0.05, 0.05], 0.0, 0.9)
                    },
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Item 2: Bright glowing EMERALD wall to the LEFT (-X = -4.2)!
                DrawItem3d {
                    mesh: wall_x,
                    position_world: p([-4.2, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d {
                        emissive_or_rim: [0.08, 3.2, 0.08],
                        ..Material3d::pbr([0.05, 1.0, 0.05], 0.0, 0.9)
                    },
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let chrome_mat = Material3d::pbr([1.0, 1.0, 1.0], 1.0, 0.06);
    let room_origin = build_room([0.0, 0.0, 0.0], chrome_mat);
    let cap_report = renderer
        .capture_environment_probe(
            &mut gpu,
            &room_origin,
            &ProbeCapture3dConfig {
                origin_world: [0.0, 0.0, 0.0],
                near: 0.35,
                far: 40.0,
                skip_item_indices: vec![0],
            },
        )
        .unwrap();
    let expect_compute = gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers;
    assert_eq!(cap_report.faces_rendered, 6);
    assert_eq!(cap_report.mips_generated, 5);
    assert_eq!(cap_report.used_gpu_compute_prefilter, expect_compute);

    renderer.render_frame(&mut gpu, &room_origin, None).unwrap();
    let chrome_origin = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * w + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    // Center of chrome sphere (120, 80) has normal +Z -> reflects +Z = offscreen CRIMSON wall behind camera!
    let center_px = px_at(&chrome_origin, w / 2, h / 2);
    assert!(
        center_px[0] > 140 && center_px[0] > center_px[1].saturating_mul(2),
        "chrome center must reflect offscreen crimson wall behind camera, got {center_px:?}"
    );
    // Left flank of chrome sphere (80, 80) has normal tilting toward -X -> reflects EMERALD wall!
    let left_px = px_at(&chrome_origin, 80, h / 2);
    assert!(
        left_px[1] > 110 && left_px[1] > left_px[0].saturating_add(40),
        "chrome left flank must reflect left emerald wall, got {left_px:?}"
    );

    // Project captured octahedral probe -> Order-2 SH diffuse GI bounce on a matte white sphere!
    let sh_bounce = renderer.readback_captured_probe_sh(&gpu).unwrap();
    let mut matte_room = build_room([0.0, 0.0, 0.0], Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.95));
    matte_room.custom_sh_irradiance = Some(sh_bounce);
    renderer.render_frame(&mut gpu, &matte_room, None).unwrap();
    let matte_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let matte_center = px_at(&matte_rgba, w / 2, h / 2);
    let matte_left = px_at(&matte_rgba, 76, h / 2);
    assert!(
        matte_center[0] > matte_center[2].saturating_add(40),
        "matte sphere center (+Z) must receive red GI bounce from crimson wall: {matte_center:?}"
    );
    assert!(
        matte_left[1] > matte_left[2].saturating_add(35),
        "matte sphere left (-X) must receive green GI bounce from emerald wall: {matte_left:?}"
    );

    // Repeat the ENTIRE live 6-face probe capture + prefilter + chrome render at +100 km
    // (resetting starting IBL to default first so neither capture has an extra multi-bounce pass)!
    renderer
        .set_environment_ibl(&mut gpu, &PrefilteredEnvMap3d::default())
        .unwrap();
    let far_offset = [100_000.0, -5_000.0, 100_000.0];
    let room_far = build_room(far_offset, chrome_mat);
    renderer
        .capture_environment_probe(
            &mut gpu,
            &room_far,
            &ProbeCapture3dConfig {
                origin_world: far_offset,
                near: 0.35,
                far: 40.0,
                skip_item_indices: vec![0],
            },
        )
        .unwrap();
    renderer.render_frame(&mut gpu, &room_far, None).unwrap();
    let chrome_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = chrome_origin
        .iter()
        .zip(chrome_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "live 3D probe capture + reflection must be 100% bit-identical at +100 km, max_diff={max_100km_diff}"
    );

    eprintln!(
        "[gpu_3d_proof] live_probe_ok: backend={:?} compute_prefilter={} chrome_crimson={center_px:?} chrome_emerald={left_px:?} matte_gi_red={matte_center:?} matte_gi_green={matte_left:?} 100km_exact=true",
        gpu.capabilities().backend,
        cap_report.used_gpu_compute_prefilter,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_hiz_occlusion_culling_parity_and_pixel_identity() {
    let mut gpu = require_gpu(
        "live_3d_hiz_occlusion_culling_parity_and_pixel_identity",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let cfg_hiz = Renderer3dConfig {
        width: w,
        height: h,
        enable_shadows: false,
        enable_ssao: true,
        enable_ssr: false,
        enable_cel_outlines: true,
        enable_bloom: false,
        enable_hiz_occlusion: true,
        ..Renderer3dConfig::default()
    };
    let cfg_plain = Renderer3dConfig {
        enable_hiz_occlusion: false,
        ..cfg_hiz.clone()
    };

    let mut renderer_hiz = Renderer3d::new(&mut gpu, cfg_hiz).unwrap();
    let mut renderer_plain = Renderer3d::new(&mut gpu, cfg_plain).unwrap();

    let floor_mesh_data = generate_ground_plane(28.0, 4.0);
    // Half-extents: 4.4 m wide x 3.6 m tall x 0.5 m thick wall.
    let wall_mesh_data = generate_box([2.2, 1.8, 0.25]);
    let sphere_mesh_data = generate_uv_sphere(0.85, 24, 16);

    let floor_hiz = renderer_hiz
        .upload_mesh(&mut gpu, "hiz_floor", &floor_mesh_data)
        .unwrap();
    let wall_hiz = renderer_hiz
        .upload_mesh(&mut gpu, "hiz_wall", &wall_mesh_data)
        .unwrap();
    let sphere_hiz = renderer_hiz
        .upload_mesh(&mut gpu, "hiz_sphere", &sphere_mesh_data)
        .unwrap();

    let floor_plain = renderer_plain
        .upload_mesh(&mut gpu, "plain_floor", &floor_mesh_data)
        .unwrap();
    let wall_plain = renderer_plain
        .upload_mesh(&mut gpu, "plain_wall", &wall_mesh_data)
        .unwrap();
    let sphere_plain = renderer_plain
        .upload_mesh(&mut gpu, "plain_sphere", &sphere_mesh_data)
        .unwrap();

    let build_scene = |offset: [f64; 3],
                       floor: MeshHandle3d,
                       wall: MeshHandle3d,
                       sphere: MeshHandle3d|
     -> Scene3d {
        let p = |local: [f64; 3]| {
            [
                offset[0] + local[0],
                offset[1] + local[1],
                offset[2] + local[2],
            ]
        };
        Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 1.5, 6.2]),
                target_world: p([0.0, 1.5, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.2,
                far: 50.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.45, 0.85, 0.55],
                color: [1.0, 0.96, 0.9],
                intensity: 2.2,
                ..DirectionalLight3d::default()
            },
            items: vec![
                // 0: Floor plane (touches near frustum -> never occluded)
                DrawItem3d {
                    mesh: floor,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.38, 0.42, 0.48], 0.0, 0.85),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // 1: Tall solid opaque wall right in front of the camera (must NEVER self-occlude)
                DrawItem3d {
                    mesh: wall,
                    position_world: p([0.0, 1.8, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.65, 0.42, 0.28], 0.1, 0.6),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // 2: Bright crimson cel sphere completely hidden BEHIND the wall (MUST BE HI-Z CULLED!)
                DrawItem3d {
                    mesh: sphere,
                    position_world: p([0.0, 1.6, -4.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.95, 0.15, 0.15], [1.0, 0.4, 0.4], 0.05),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // 3: Bright emerald cel sphere peeking out to the RIGHT of the wall (MUST STAY VISIBLE!)
                DrawItem3d {
                    mesh: sphere,
                    position_world: p([4.8, 1.6, -4.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.15, 0.92, 0.25], [0.4, 1.0, 0.5], 0.05),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // 4: Off-screen sphere behind camera (frustum culled!)
                DrawItem3d {
                    mesh: sphere,
                    position_world: p([0.0, 1.6, 14.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.2, 0.3, 0.95], 0.1, 0.4),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let scene_hiz_origin = build_scene([0.0, 0.0, 0.0], floor_hiz, wall_hiz, sphere_hiz);
    let scene_plain_origin = build_scene([0.0, 0.0, 0.0], floor_plain, wall_plain, sphere_plain);

    let (stats_hiz, _) = renderer_hiz
        .render_frame(&mut gpu, &scene_hiz_origin, None)
        .unwrap();
    let (stats_plain, _) = renderer_plain
        .render_frame(&mut gpu, &scene_plain_origin, None)
        .unwrap();

    let rgba_hiz = gpu
        .readback_rgba8(renderer_hiz.ldr_output_texture())
        .unwrap();
    let rgba_plain = gpu
        .readback_rgba8(renderer_plain.ldr_output_texture())
        .unwrap();

    // 1. Hi-Z culling must NEVER corrupt a single rendered pixel vs frustum-only rendering!
    let max_pixel_diff = rgba_hiz
        .iter()
        .zip(rgba_plain.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_pixel_diff, 0,
        "Hi-Z occlusion culling must render pixel-identically to non-Hi-Z (max_diff={max_pixel_diff})"
    );
    let emerald_px = rgba_hiz
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            px[1] > 140 && px[1] > px[0].saturating_add(50) && px[1] > px[2].saturating_add(40)
        })
        .count();
    let crimson_px = rgba_hiz
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 180 && px[1] < 80 && px[2] < 80)
        .count();
    assert!(
        emerald_px > 120,
        "peeking emerald sphere must visibly render on screen, got {emerald_px} px"
    );
    assert_eq!(
        crimson_px, 0,
        "hidden crimson sphere behind the wall must not leak onto screen, got {crimson_px} px"
    );

    require_r1_gpu_compute(gpu.capabilities(), "GPU Hi-Z occlusion culling");
    let expect_gpu_hiz = gpu.capabilities().has_compute
        && gpu.capabilities().has_storage_buffers
        && gpu.capabilities().has_indirect_draw;
    assert_eq!(stats_hiz.used_gpu_hiz_occlusion, expect_gpu_hiz);
    assert!(!stats_plain.used_gpu_hiz_occlusion);

    let mut max_pyramid_diff = 0.0f32;
    let mut hidden_instances = 1u32;
    let mut peeking_instances = 0u32;
    if expect_gpu_hiz {
        // 2. Read back GPU 64x64 prepass + 5,461-float Hi-Z pyramid + IndirectBatch3d!
        let prepass_tex = renderer_hiz
            .hiz_prepass_texture()
            .expect("hiz prepass texture active on Tier1+");
        let prepass_rgba = gpu.readback_rgba8(prepass_tex).unwrap();
        let cpu_pyramid = HiZPyramid3d::build_from_packed_depth_64x64(&prepass_rgba).unwrap();

        let hiz_buf = renderer_hiz
            .hiz_pyramid_buffer()
            .expect("hiz pyramid buffer active on Tier1+");
        let gpu_hiz_bytes = gpu.readback_buffer(hiz_buf).unwrap();
        let gpu_hiz_floats: &[f32] = bytemuck::cast_slice(&gpu_hiz_bytes);
        assert_eq!(
            gpu_hiz_floats.len(),
            usize::try_from(HIZ_TOTAL_TEXELS).unwrap()
        );
        for (&g, &c) in gpu_hiz_floats.iter().zip(cpu_pyramid.data.iter()) {
            max_pyramid_diff = max_pyramid_diff.max((g - c).abs());
        }
        assert!(
            max_pyramid_diff <= 1e-5,
            "GPU @compute 7-level Hi-Z pyramid must match CPU mirror (max_diff={max_pyramid_diff})"
        );

        // 3. Reconstruct exact CullObjectTable3d & assert GPU IndirectBatch3d == CPU reference!
        let aspect = f32::from(u16::try_from(w).unwrap()) / f32::from(u16::try_from(h).unwrap());
        let view = scene_hiz_origin.camera.view_matrix_camera_relative();
        let vp = scene_hiz_origin.camera.view_proj_camera_relative(aspect);
        let frustum = FrustumPlanes3d::from_view_proj(vp);
        let (tan_x, tan_y) = scene_hiz_origin.camera.frustum_tangents(aspect);
        let (near, far) = scene_hiz_origin.camera.safe_clip_planes();
        let proj_params = [1.0 / tan_x, 1.0 / tan_y, near, far];

        let meshes_meta = [
            &floor_mesh_data,
            &wall_mesh_data,
            &sphere_mesh_data,
            &sphere_mesh_data,
            &sphere_mesh_data,
        ];
        let mut table = CullObjectTable3d::default();
        for (i, (item, mdata)) in scene_hiz_origin
            .items
            .iter()
            .zip(meshes_meta.iter())
            .enumerate()
        {
            let (lc, lr) = mdata.bounding_sphere();
            let model = scene_hiz_origin.camera.model_matrix_camera_relative(
                item.position_world,
                item.rotation_y_radians,
                item.scale,
            );
            table.items[i] = CullObjectGpu3d {
                sphere_center_radius: world_bounding_sphere_from_model(lc, lr, model, false),
                index_count: u32::try_from(mdata.indices.len()).unwrap(),
                has_outline: u32::from(item.material.outline_width > 0.0),
                _pad0: 0,
                _pad1: 0,
            };
        }
        let cpu_indirect = cull_objects_with_hiz_cpu(
            &frustum,
            &table,
            5,
            Some(&cpu_pyramid),
            view,
            proj_params,
            DEFAULT_HIZ_DEPTH_BIAS,
        );
        let gpu_indirect_bytes = gpu
            .readback_buffer(renderer_hiz.indirect_draws_buffer().unwrap())
            .unwrap();
        let gpu_indirect: IndirectBatch3d = *bytemuck::from_bytes(&gpu_indirect_bytes);
        assert_eq!(
            gpu_indirect, cpu_indirect,
            "GPU @compute Hi-Z IndirectBatch3d must match CPU reference bit-for-bit!"
        );

        assert_eq!(gpu_indirect.forward[0].instance_count, 1, "floor visible");
        assert_eq!(
            gpu_indirect.forward[1].instance_count, 1,
            "occluder wall must never self-cull"
        );
        assert_eq!(
            gpu_indirect.forward[2].instance_count, 0,
            "hidden sphere behind wall MUST be Hi-Z occluded on GPU!"
        );
        assert_eq!(
            gpu_indirect.outline[2].instance_count, 0,
            "hidden sphere cel outline MUST also be Hi-Z occluded on GPU!"
        );
        assert_eq!(
            gpu_indirect.forward[3].instance_count, 1,
            "peeking sphere to the right MUST stay visible!"
        );
        assert_eq!(
            gpu_indirect.outline[3].instance_count, 1,
            "peeking sphere cel outline MUST stay visible!"
        );
        assert_eq!(
            gpu_indirect.forward[4].instance_count, 0,
            "behind-camera sphere MUST be frustum-culled!"
        );
        hidden_instances = gpu_indirect.forward[2].instance_count;
        peeking_instances = gpu_indirect.forward[3].instance_count;

        // 4. Verify +100 km camera-relative invariance for GPU Hi-Z culling + rendered pixels!
        let scene_hiz_far = build_scene(
            [100_000.0, -4_000.0, 100_000.0],
            floor_hiz,
            wall_hiz,
            sphere_hiz,
        );
        renderer_hiz
            .render_frame(&mut gpu, &scene_hiz_far, None)
            .unwrap();
        let rgba_far = gpu
            .readback_rgba8(renderer_hiz.ldr_output_texture())
            .unwrap();
        let far_px_diff = rgba_hiz
            .iter()
            .zip(rgba_far.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            far_px_diff, 0,
            "Hi-Z frame at +100 km must be pixel-identical to origin (max_diff={far_px_diff})"
        );
        let gpu_indirect_far_bytes = gpu
            .readback_buffer(renderer_hiz.indirect_draws_buffer().unwrap())
            .unwrap();
        let gpu_indirect_far: IndirectBatch3d = *bytemuck::from_bytes(&gpu_indirect_far_bytes);
        assert_eq!(
            gpu_indirect_far, gpu_indirect,
            "Hi-Z IndirectBatch3d at +100 km must be bit-identical to origin!"
        );
    } else {
        eprintln!(
            "skipped capability: GPU Hi-Z occlusion (compute+storage+indirect) unsupported on {:?}",
            gpu.capabilities().backend
        );
        assert_r1_refusals(&mut gpu, true);
    }

    eprintln!(
        "[gpu_3d_proof] live_hiz_ok: backend={:?} gpu_hiz={} max_px_diff={max_pixel_diff} max_pyramid_diff={max_pyramid_diff:.6} hidden_inst={hidden_instances} peeking_inst={peeking_instances} emerald_px={emerald_px} crimson_px={crimson_px}",
        gpu.capabilities().backend,
        stats_hiz.used_gpu_hiz_occlusion,
    );

    renderer_hiz.destroy(&mut gpu).unwrap();
    renderer_plain.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_projected_decals_conform_to_geometry_walls_fade_resize_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_projected_decals_conform_to_geometry_walls_fade_resize_and_100km",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: true,
            msaa_samples: 4,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "decal_floor", &generate_ground_plane(24.0, 2.0))
        .unwrap();
    let wall_mesh = renderer
        .upload_mesh(&mut gpu, "decal_wall", &generate_box([2.2, 1.5, 0.35]))
        .unwrap();
    let sphere_mesh = renderer
        .upload_mesh(&mut gpu, "decal_sphere", &generate_uv_sphere(0.9, 24, 16))
        .unwrap();
    let pillar_mesh = renderer
        .upload_mesh(&mut gpu, "decal_pillar", &generate_box([0.42, 1.2, 0.42]))
        .unwrap();
    let emblem_tex = renderer
        .upload_pbr_texture_set(&mut gpu, "decal_emblem", &generate_painted_cel_textures(64))
        .unwrap();

    let build_scene = |offset: [f64; 3], with_decals: bool, cam_inside_box: bool| -> Scene3d {
        let p = |local: [f64; 3]| {
            [
                offset[0] + local[0],
                offset[1] + local[1],
                offset[2] + local[2],
            ]
        };
        let mut decals = DecalBatch3d::new();
        if with_decals {
            // 0: Dark alpha-blended scorch mark on the LEFT floor (-2.1, 0, 0.8)
            decals.push(Decal3d::scorch(p([-2.1, 0.0, 0.8]), 1.15, 0.5, 0.92));

            // 1: Glowing cyan additive AoE ring draped across BOTH floor AND curved center sphere!
            //    Large depth half-extent (2.6 m) so when cam_inside_box is true, camera sits INSIDE box!
            let mut ring = Decal3d::ground_ring(
                p([0.0, 0.6, 0.0]),
                1.95,
                if cam_inside_box { 4.2 } else { 1.4 },
                [0.10, 0.92, 1.0, 0.96],
                [0.15, 2.4, 3.2],
            );
            ring.ring_inner = 0.62;
            ring.sort_order = 10;
            decals.push(ring);

            // 2: Top-down crimson decal centered at the base of the back wall (z = -2.2):
            //    paints the horizontal floor in front of the wall while normal_fade=0.55 prevents
            //    vertical wall smearing!
            let mut floor_only_crimson = Decal3d {
                position_world: p([1.8, 0.35, -1.85]),
                half_extents: [1.0, 1.1, 0.95],
                color: [0.98, 0.12, 0.12, 0.95],
                shape: DecalShape3d::SolidRect,
                blend: DecalBlend3d::Alpha,
                normal_fade: 0.55,
                unlit: true,
                sort_order: 2,
                ..Decal3d::default()
            };
            floor_only_crimson.edge_softness = 0.04;
            decals.push(floor_only_crimson);

            // 3: Wall-oriented textured emblem decal projected cleanly onto the vertical +Z wall face!
            let mut wall_emblem = Decal3d::on_surface(
                p([-1.2, 1.55, -2.0]),
                [0.0, 0.0, 1.0],
                0.0,
                [0.85, 0.55, 0.85],
                DecalShape3d::Textured,
                [1.0, 0.72, 0.04, 0.96],
            );
            wall_emblem.textures = emblem_tex;
            wall_emblem.unlit = true;
            wall_emblem.sort_order = 5;
            decals.push(wall_emblem);
        }

        let cam_pos = if cam_inside_box {
            p([0.0, 2.2, 1.6]) // Strictly inside the cyan ring box (x in [-1.95,1.95], y in [-3.6,4.8], z in [-1.95,1.95])!
        } else {
            p([0.0, 2.8, 5.8])
        };

        Scene3d {
            camera: Camera3d {
                position_world: cam_pos,
                target_world: p([0.0, 0.7, -0.5]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.2,
                far: 50.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.35, 0.92, 0.45],
                color: [1.0, 0.98, 0.95],
                intensity: 2.0,
                ..DirectionalLight3d::default()
            },
            decals,
            items: vec![
                // Neutral slate-gray floor with headroom both upward (glow/paint) and downward (scorch)
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.20, 0.22, 0.25], 0.0, 0.85),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Back vertical wall at z = -2.35 (front face at z = -2.0)
                DrawItem3d {
                    mesh: wall_mesh,
                    position_world: p([0.0, 1.5, -2.35]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.22, 0.24, 0.27], 0.0, 0.85),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Center curved sphere resting on the floor (cyan AoE ring wraps right over it)
                DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: p([0.0, 0.9, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.20, 0.22, 0.25], 0.05, 0.75),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Foreground occluder pillar standing in front of the scorch/floor area
                DrawItem3d {
                    mesh: pillar_mesh,
                    position_world: p([-2.1, 1.2, 2.3]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.22, 0.35, 0.78], 0.0, 0.75),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Baseline without decals vs with decals!
    let base_scene = build_scene([0.0, 0.0, 0.0], false, false);
    let (base_stats, _) = renderer.render_frame(&mut gpu, &base_scene, None).unwrap();
    assert_eq!(base_stats.decals_drawn, 0);
    let base_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let decal_scene = build_scene([0.0, 0.0, 0.0], true, false);
    let (decal_stats, _) = renderer.render_frame(&mut gpu, &decal_scene, None).unwrap();
    assert_eq!(decal_stats.decals_drawn, 4);
    let decal_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut cyan_glow_px = 0usize;
    let mut scorch_darkened_px = 0usize;
    let mut crimson_floor_px = 0usize;
    let mut wall_emblem_px = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = usize::try_from((y * w + x) * 4).unwrap();
            let b = [base_rgba[i], base_rgba[i + 1], base_rgba[i + 2]];
            let d = [decal_rgba[i], decal_rgba[i + 1], decal_rgba[i + 2]];
            if d[2] > b[2].saturating_add(55) && d[1] > b[1].saturating_add(40) {
                cyan_glow_px += 1;
            }
            if x < w / 2
                && y > h / 2
                && b[0] > 90
                && d[0].saturating_add(35) < b[0]
                && d[1].saturating_add(35) < b[1]
            {
                scorch_darkened_px += 1;
            }
            if x > w / 2 && d[0] > b[0].saturating_add(65) && d[1].saturating_add(20) < d[0] {
                crimson_floor_px += 1;
            }
            // Upper-left wall region (gold textured emblem projected on +Z wall face)
            if x < w / 2
                && y < h / 2 + 20
                && d[0] > b[0].saturating_add(25)
                && d[1] > b[1].saturating_add(15)
                && d[2].saturating_add(15) < b[2]
            {
                wall_emblem_px += 1;
            }
        }
    }
    assert!(
        cyan_glow_px > 400,
        "additive cyan AoE ring decal must visibly glow on floor/sphere, got {cyan_glow_px} px"
    );
    assert!(
        scorch_darkened_px > 120,
        "alpha-blended scorch burst decal must visibly darken the left floor, got {scorch_darkened_px} px"
    );
    assert!(
        crimson_floor_px > 80,
        "top-down crimson decal must paint the floor in front of the wall, got {crimson_floor_px} px"
    );
    assert!(
        wall_emblem_px > 80,
        "wall-aligned textured emblem decal must project onto the vertical wall, got {wall_emblem_px} px"
    );

    // 2. Normal-angle fade check: sample vertical wall ABOVE the floor right at x where crimson decal sits
    //    (right half, upper wall band y in 55..80, x in 205..235) -> must have ZERO crimson smear!
    let mut crimson_wall_smear_px = 0usize;
    for y in 50..78 {
        for x in 200..240 {
            let i = usize::try_from((y * w + x) * 4).unwrap();
            let b = [base_rgba[i], base_rgba[i + 1], base_rgba[i + 2]];
            let d = [decal_rgba[i], decal_rgba[i + 1], decal_rgba[i + 2]];
            if d[0] > b[0].saturating_add(45) && d[1].saturating_add(25) < d[0] {
                crimson_wall_smear_px += 1;
            }
        }
    }
    assert_eq!(
        crimson_wall_smear_px, 0,
        "normal_fade must prevent top-down crimson floor decal from smearing onto vertical wall, got {crimson_wall_smear_px} px"
    );

    // 3. Camera-inside-box resilience: camera sits strictly INSIDE the cyan ring's bounding box!
    let inside_base = build_scene([0.0, 0.0, 0.0], false, true);
    renderer.render_frame(&mut gpu, &inside_base, None).unwrap();
    let inside_base_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let inside_decal = build_scene([0.0, 0.0, 0.0], true, true);
    renderer
        .render_frame(&mut gpu, &inside_decal, None)
        .unwrap();
    let inside_decal_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let inside_cyan_px = inside_base_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(inside_decal_rgba.as_chunks::<4>().0.iter())
        .filter(|(b, d)| d[2] > b[2].saturating_add(50) && d[1] > b[1].saturating_add(35))
        .count();
    assert!(
        inside_cyan_px > 500,
        "CullMode::Front decal box must stay visible when camera is inside box, got {inside_cyan_px} px"
    );

    // 4. +100 km camera-relative invariance: bit-identical pixels!
    let far_scene = build_scene([100_000.0, -4_500.0, 100_000.0], true, false);
    renderer.render_frame(&mut gpu, &far_scene, None).unwrap();
    let far_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = decal_rgba
        .iter()
        .zip(far_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "projected 3D decals at +100 km must be 100% bit-identical to origin (max_diff={max_100km_diff})"
    );

    // 5. Live viewport resize roundtrip keeps decal prepass in sync with zero leaked handles!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer.render_frame(&mut gpu, &decal_scene, None).unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer.render_frame(&mut gpu, &decal_scene, None).unwrap();
    let after_resize_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_resize_diff = decal_rgba
        .iter()
        .zip(after_resize_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "projected 3D decals must roundtrip resize bit-identically (max_diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_decals_ok: backend={:?} msaa={} cyan_px={cyan_glow_px} scorch_px={scorch_darkened_px} crimson_floor_px={crimson_floor_px} wall_emblem_px={wall_emblem_px} wall_smear_px={crimson_wall_smear_px} cam_inside_px={inside_cyan_px} 100km_exact=true resize_exact=true",
        gpu.capabilities().backend,
        decal_stats.msaa_samples,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_gerstner_water_waves_depth_absorption_contact_foam_resize_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_gerstner_water_waves_depth_absorption_contact_foam_resize_and_100km",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: true,
            msaa_samples: 4,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let seabed_mesh = renderer
        .upload_mesh(&mut gpu, "water_seabed", &generate_ground_plane(28.0, 2.0))
        .unwrap();
    let island_mesh = renderer
        .upload_mesh(&mut gpu, "water_island", &generate_uv_sphere(1.6, 24, 16))
        .unwrap();

    let build_scene = |offset: [f64; 3], time_sec: Option<f32>, cel: bool| -> Scene3d {
        let p = |local: [f64; 3]| {
            [
                offset[0] + local[0],
                offset[1] + local[1],
                offset[2] + local[2],
            ]
        };
        let water_planes = if let Some(t) = time_sec {
            let mut wp = WaterPlane3d {
                center_world: p([0.0, 0.0, 0.0]),
                half_extents_xz: [11.0, 11.0],
                time_sec: t,
                foam_depth_m: 1.35,
                absorption_rate: 0.65,
                stylized_cel: cel,
                ..WaterPlane3d::default()
            };
            wp.waves[0].amplitude_m = 0.20;
            vec![wp]
        } else {
            Vec::new()
        };
        Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 3.8, 6.8]),
                target_world: p([0.0, 0.0, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.2,
                far: 60.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.30, 0.72, -0.62],
                color: [1.0, 0.96, 0.90],
                intensity: 2.3,
                ..DirectionalLight3d::default()
            },
            water_planes,
            items: vec![
                // Warm sandy seabed submerged at y = -1.6 m below calm sea level (y = 0)
                DrawItem3d {
                    mesh: seabed_mesh,
                    position_world: p([0.0, -1.6, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.62, 0.50, 0.28], 0.0, 0.9),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Crimson volcanic island dome emerging through y = 0 (top at y = +1.2 m!)
                DrawItem3d {
                    mesh: island_mesh,
                    position_world: p([0.0, -0.4, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.35, 1.0, 1.35],
                    material: Material3d::pbr([0.85, 0.14, 0.12], 0.0, 0.7),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Dry baseline vs water at t=0.0
    let dry_scene = build_scene([0.0, 0.0, 0.0], None, false);
    let (dry_stats, _) = renderer.render_frame(&mut gpu, &dry_scene, None).unwrap();
    assert_eq!(dry_stats.water_planes_drawn, 0);
    let dry_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let water_t0 = build_scene([0.0, 0.0, 0.0], Some(0.0), false);
    let (stats_t0, _) = renderer.render_frame(&mut gpu, &water_t0, None).unwrap();
    assert_eq!(stats_t0.water_planes_drawn, 1);
    let rgba_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Count ocean blue-shifted water pixels, emerging crimson island peak pixels, and shoreline foam pixels!
    let mut water_blue_px = 0usize;
    let mut foam_ring_px = 0usize;
    let mut dry_island_peak_px = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = usize::try_from((y * w + x) * 4).unwrap();
            let d = [dry_rgba[i], dry_rgba[i + 1], dry_rgba[i + 2]];
            let p = [rgba_t0[i], rgba_t0[i + 1], rgba_t0[i + 2]];
            // Ocean surface turned warm sandy seabed (R > B) into cool ocean blue/teal (B > R)
            if y > h / 3 && d[0] > d[2] && p[2] > p[0].saturating_add(12) {
                water_blue_px += 1;
            }
            // Bright shoreline contact foam around island perimeter
            if y > h / 3
                && (90..230).contains(&x)
                && p[0] > 185
                && p[1] > 195
                && p[2] > 200
                && d[2] < 160
            {
                foam_ring_px += 1;
            }
            // Emerging crimson island peak (center-upper dome) stays vivid crimson (depth-occluded!)
            if (135..185).contains(&x)
                && (55..92).contains(&y)
                && p[0] > 150
                && p[0] > p[2].saturating_add(75)
            {
                dry_island_peak_px += 1;
            }
        }
    }
    assert!(
        water_blue_px > 5000,
        "3D Gerstner water must cover submerged sandy seabed with cool ocean hues, got {water_blue_px} px"
    );
    assert!(
        foam_ring_px > 120,
        "3D water must emit contact shoreline foam around emerging island, got {foam_ring_px} px"
    );
    assert!(
        dry_island_peak_px > 250,
        "emerging crimson island above sea level must stay depth-occluded and dry, got {dry_island_peak_px} px"
    );

    // 2. Advancing time_sec animates 3D Gerstner waves & specular highlights visibly!
    let water_t1 = build_scene([0.0, 0.0, 0.0], Some(1.35), false);
    renderer.render_frame(&mut gpu, &water_t1, None).unwrap();
    let rgba_t1 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let wave_anim_px = rgba_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_t1.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 6 || a[1].abs_diff(b[1]) > 6 || a[2].abs_diff(b[2]) > 6
        })
        .count();
    assert!(
        wave_anim_px > 1200,
        "advancing Gerstner wave time must visibly animate 3D waves & reflections, got {wave_anim_px} px"
    );

    // 3. Stylized Cel water mode also renders cleanly and differs from realistic PBR water!
    let water_cel = build_scene([0.0, 0.0, 0.0], Some(0.0), true);
    renderer.render_frame(&mut gpu, &water_cel, None).unwrap();
    let rgba_cel = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let cel_diff_px = rgba_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_cel.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 10 || a[1].abs_diff(b[1]) > 10)
        .count();
    assert!(
        cel_diff_px > 500,
        "stylized Cel water banding must visibly differ from smooth PBR water, got {cel_diff_px} px"
    );

    // 4. +100 km camera-relative invariance: bit-identical pixels!
    let water_far = build_scene([100_000.0, -4_500.0, 100_000.0], Some(0.0), false);
    renderer.render_frame(&mut gpu, &water_far, None).unwrap();
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_t0
        .iter()
        .zip(rgba_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "3D Gerstner water at +100 km must be 100% bit-identical to origin (max_diff={max_100km_diff})"
    );

    // 5. Live viewport resize roundtrip keeps water prepass & bind groups in sync with zero leaks!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer.render_frame(&mut gpu, &water_t0, None).unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer.render_frame(&mut gpu, &water_t0, None).unwrap();
    let rgba_after_resize = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_resize_diff = rgba_t0
        .iter()
        .zip(rgba_after_resize.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "3D Gerstner water must roundtrip resize bit-identically (max_diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_water3d_ok: backend={:?} msaa={} water_blue_px={water_blue_px} foam_px={foam_ring_px} island_dry_px={dry_island_peak_px} wave_anim_px={wave_anim_px} cel_diff_px={cel_diff_px} 100km_exact=true resize_exact=true",
        gpu.capabilities().backend,
        stats_t0.msaa_samples,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_procedural_atmospheric_sky_clouds_stars_and_probe_ibl() {
    let mut gpu = require_gpu(
        "live_3d_procedural_atmospheric_sky_clouds_stars_and_probe_ibl",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: true,
            enable_hiz_occlusion: false,
            msaa_samples: 4,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d");

    let sphere_mesh = renderer
        .upload_mesh(&mut gpu, "chrome_sphere", &generate_uv_sphere(1.15, 28, 18))
        .expect("upload chrome sphere");

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).expect("pixel index");
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // 1. Sunset Rayleigh/Mie sky + HDR sun disk + animated FBM clouds.
    let mut sunset_t0 = engine_gpu_3d::SkyAtmosphere3d::sunset();
    sunset_t0.sun_azimuth_rad = 0.0; // sun along +Z
    sunset_t0.time_secs = 0.0;
    let sun_dir = sunset_t0.sun_direction();

    let sky_cam = Camera3d {
        position_world: [0.0, 2.0, 0.0],
        target_world: [
            f64::from(sun_dir.x) * 10.0,
            2.0 + f64::from(sun_dir.y) * 10.0 + 1.8,
            f64::from(sun_dir.z) * 10.0,
        ],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 56.0_f32.to_radians(),
        near: 0.1,
        far: 200.0,
    };

    let sunset_scene_t0 = Scene3d {
        camera: sky_cam,
        sun: sunset_t0.matching_sun_light(),
        sky_atmosphere: sunset_t0,
        exposure: 1.0,
        bloom_threshold: 1.1,
        bloom_intensity: 0.35,
        ..Scene3d::default()
    };
    renderer
        .render_frame(&mut gpu, &sunset_scene_t0, None)
        .expect("render sunset t0");
    let rgba_sunset_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut sunset_t14 = sunset_t0;
    sunset_t14.time_secs = 14.0;
    let sunset_scene_t14 = Scene3d {
        sky_atmosphere: sunset_t14,
        ..sunset_scene_t0.clone()
    };
    renderer
        .render_frame(&mut gpu, &sunset_scene_t14, None)
        .expect("render sunset t14");
    let rgba_sunset_t14 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut warm_horizon_px = 0u32;
    let mut sun_disk_px = 0u32;
    let mut cloud_drift_px = 0u32;
    for y in 0..h {
        for x in 0..w {
            let p0 = pixel_at(&rgba_sunset_t0, x, y);
            let p1 = pixel_at(&rgba_sunset_t14, x, y);
            if p0[0] > p0[2].saturating_add(35) && p0[0] > 125 {
                warm_horizon_px = warm_horizon_px.saturating_add(1);
            }
            if p0[0] > 235 && p0[1] > 205 {
                sun_disk_px = sun_disk_px.saturating_add(1);
            }
            if y < (h * 3) / 4 {
                let d = p0[0]
                    .abs_diff(p1[0])
                    .max(p0[1].abs_diff(p1[1]))
                    .max(p0[2].abs_diff(p1[2]));
                if d >= 10 {
                    cloud_drift_px = cloud_drift_px.saturating_add(1);
                }
            }
        }
    }
    assert!(
        warm_horizon_px >= 4000,
        "sunset sky must render rich warm amber horizon band (warm_px={warm_horizon_px})"
    );
    assert!(
        sun_disk_px >= 40,
        "sunset sky must render crisp HDR solar disk (sun_disk_px={sun_disk_px})"
    );
    assert!(
        cloud_drift_px >= 400,
        "procedural FBM clouds must drift visibly across time_secs (cloud_drift_px={cloud_drift_px})"
    );

    // 2. Noon azure sky preset.
    let noon = engine_gpu_3d::SkyAtmosphere3d::noon();
    let noon_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 2.0, 0.0],
            target_world: [0.0, 5.2, -10.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 56.0_f32.to_radians(),
            near: 0.1,
            far: 200.0,
        },
        sun: noon.matching_sun_light(),
        sky_atmosphere: noon,
        ..Scene3d::default()
    };
    renderer
        .render_frame(&mut gpu, &noon_scene, None)
        .expect("render noon sky");
    let rgba_noon = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let mut noon_blue_px = 0u32;
    for y in 0..h / 2 {
        for x in 0..w {
            let p = pixel_at(&rgba_noon, x, y);
            if p[2] > p[0].saturating_add(25) && p[2] > 100 {
                noon_blue_px = noon_blue_px.saturating_add(1);
            }
        }
    }
    assert!(
        noon_blue_px >= 4000,
        "noon sky upper dome must be strongly azure (noon_blue_px={noon_blue_px})"
    );

    // 3. Night starfield preset (clear sky + twinkling pinpoint stars).
    let mut night_t0 = engine_gpu_3d::SkyAtmosphere3d::night();
    night_t0.cloud_coverage = 0.0;
    night_t0.time_secs = 0.0;
    let night_cam = Camera3d {
        position_world: [0.0, 2.0, 0.0],
        target_world: [0.0, 6.2, -10.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 58.0_f32.to_radians(),
        near: 0.1,
        far: 200.0,
    };
    let night_scene_t0 = Scene3d {
        camera: night_cam,
        sun: night_t0.matching_sun_light(),
        sky_atmosphere: night_t0,
        bloom_intensity: 0.25,
        ..Scene3d::default()
    };
    renderer
        .render_frame(&mut gpu, &night_scene_t0, None)
        .expect("render night t0");
    let rgba_night_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut night_t2 = night_t0;
    night_t2.time_secs = 2.0;
    let night_scene_t2 = Scene3d {
        sky_atmosphere: night_t2,
        ..night_scene_t0.clone()
    };
    renderer
        .render_frame(&mut gpu, &night_scene_t2, None)
        .expect("render night t2");
    let rgba_night_t2 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut dark_sky_px = 0u32;
    let mut star_px = 0u32;
    let mut twinkle_px = 0u32;
    for y in 0..h {
        for x in 0..w {
            let p0 = pixel_at(&rgba_night_t0, x, y);
            let p1 = pixel_at(&rgba_night_t2, x, y);
            if p0[0] < 40 && p0[1] < 50 && p0[2] < 75 {
                dark_sky_px = dark_sky_px.saturating_add(1);
            }
            let peak = p0[0].max(p0[1]).max(p0[2]);
            if peak >= 95 {
                star_px = star_px.saturating_add(1);
            }
            let d = p0[0]
                .abs_diff(p1[0])
                .max(p0[1].abs_diff(p1[1]))
                .max(p0[2].abs_diff(p1[2]));
            if d >= 8 {
                twinkle_px = twinkle_px.saturating_add(1);
            }
        }
    }
    assert!(
        dark_sky_px >= (w * h) / 2,
        "night sky must be predominantly dark midnight indigo (dark_sky_px={dark_sky_px})"
    );
    assert!(
        star_px >= 20,
        "clear night sky must display crisp bright stars (star_px={star_px})"
    );
    assert!(
        twinkle_px >= 8,
        "night stars must twinkle over time_secs (twinkle_px={twinkle_px})"
    );

    // 4. Automatic Live 360° Reflection Probe + Chrome Sphere IBL integration.
    let chrome_mat = Material3d::pbr([0.96, 0.96, 0.96], 1.0, 0.06);
    let build_chrome_scene =
        |offset: [f64; 3], sky_atmo: engine_gpu_3d::SkyAtmosphere3d| -> Scene3d {
            let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
            Scene3d {
                camera: Camera3d {
                    position_world: shift([0.0, 1.5, 3.6]),
                    target_world: shift([0.0, 1.5, 0.0]),
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 45.0_f32.to_radians(),
                    near: 0.1,
                    far: 200.0,
                },
                sun: sky_atmo.matching_sun_light(),
                sky_atmosphere: sky_atmo,
                items: vec![DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: shift([0.0, 1.5, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: chrome_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                }],
                ..Scene3d::default()
            }
        };

    let sample_center_rgb = |rgba: &[u8]| -> [u32; 3] {
        let mut r_sum = 0u64;
        let mut g_sum = 0u64;
        let mut b_sum = 0u64;
        let mut n = 0u64;
        for y in (h / 2 - 14)..(h / 2 + 14) {
            for x in (w / 2 - 14)..(w / 2 + 14) {
                let p = pixel_at(rgba, x, y);
                r_sum += u64::from(p[0]);
                g_sum += u64::from(p[1]);
                b_sum += u64::from(p[2]);
                n += 1;
            }
        }
        let denom = n.max(1);
        [
            u32::try_from(r_sum / denom).unwrap_or(0),
            u32::try_from(g_sum / denom).unwrap_or(0),
            u32::try_from(b_sum / denom).unwrap_or(0),
        ]
    };

    let chrome_sunset = build_chrome_scene([0.0, 0.0, 0.0], sunset_t0);
    renderer
        .capture_environment_probe(
            &mut gpu,
            &chrome_sunset,
            &engine_gpu_3d::ProbeCapture3dConfig {
                origin_world: [0.0, 1.5, 0.0],
                near: 0.1,
                far: 200.0,
                skip_item_indices: vec![0],
            },
        )
        .expect("capture sunset probe");
    renderer
        .render_frame(&mut gpu, &chrome_sunset, None)
        .expect("render sunset chrome");
    let rgba_chrome_sunset = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let sunset_rgb = sample_center_rgb(&rgba_chrome_sunset);

    // 5. +100 km camera-relative bit-identity with atmospheric sky + live probe!
    let far_offset = [100_000.0, -5_000.0, 100_000.0];
    let chrome_sunset_far = build_chrome_scene(far_offset, sunset_t0);
    renderer
        .render_frame(&mut gpu, &chrome_sunset_far, None)
        .expect("render +100km sunset chrome");
    let rgba_chrome_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_chrome_sunset
        .iter()
        .zip(rgba_chrome_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "atmospheric sky + clouds + chrome IBL must be bit-identical at +100 km (max_diff={max_100km_diff})"
    );

    // Re-capture probe under night sky and verify chrome reflection drops sharply.
    let chrome_night = build_chrome_scene([0.0, 0.0, 0.0], night_t0);
    renderer
        .capture_environment_probe(
            &mut gpu,
            &chrome_night,
            &engine_gpu_3d::ProbeCapture3dConfig {
                origin_world: [0.0, 1.5, 0.0],
                near: 0.1,
                far: 200.0,
                skip_item_indices: vec![0],
            },
        )
        .expect("capture night probe");
    renderer
        .render_frame(&mut gpu, &chrome_night, None)
        .expect("render night chrome");
    let rgba_chrome_night = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let night_rgb = sample_center_rgb(&rgba_chrome_night);

    assert!(
        sunset_rgb[0] > night_rgb[0].saturating_add(45)
            && sunset_rgb[0] > sunset_rgb[2].saturating_add(18),
        "chrome sphere must reflect warm sunset probe vs dark night probe: sunset={sunset_rgb:?} night={night_rgb:?}"
    );

    eprintln!(
        "[gpu_3d_proof] live_sky3d_ok: backend={:?} warm_px={warm_horizon_px} sun_disk_px={sun_disk_px} cloud_drift_px={cloud_drift_px} noon_blue_px={noon_blue_px} star_px={star_px} twinkle_px={twinkle_px} chrome_sunset_r={} chrome_night_r={} 100km_exact=true",
        gpu.capabilities().backend,
        sunset_rgb[0],
        night_rgb[0],
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_volumetric_sun_god_rays_shadow_carving_mie_resize_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_volumetric_sun_god_rays_shadow_carving_mie_resize_and_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: true,
            enable_hiz_occlusion: false,
            msaa_samples: 4,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d");

    let back_wall_mesh = renderer
        .upload_mesh(&mut gpu, "vol_back_wall", &generate_box([16.0, 2.5, 0.35]))
        .expect("upload back wall");
    let canopy_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "vol_left_canopy",
            &generate_box([6.0, 0.35, 11.0]),
        )
        .expect("upload left canopy");
    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "vol_floor", &generate_ground_plane(32.0, 32.0))
        .expect("upload floor");

    let dark_slate = Material3d::pbr([0.04, 0.045, 0.055], 0.0, 0.92);

    let build_scene = |offset: [f64; 3], vol_enabled: bool, sun_dir: [f32; 3]| -> Scene3d {
        let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
        let mut vol = engine_gpu_3d::VolumetricLight3dSettings::golden_shafts();
        vol.enabled = vol_enabled;
        vol.density = 0.055;
        vol.intensity = 0.45;
        vol.anisotropy = 0.72;
        vol.max_distance = 32.0;
        vol.height_base_world = offset[1];
        vol.height_falloff = 0.02;
        vol.ambient_scatter = 0.005;
        vol.sample_count = 24;

        let sun = DirectionalLight3d {
            direction_to_light: sun_dir,
            color: [1.0, 0.90, 0.72],
            intensity: 2.0,
            shadow_extent: 16.0,
            shadow_far_extent: 36.0,
            csm_split_distance: 24.0,
            csm_max_distance: 60.0,
            shadow_distance: 28.0,
            shadow_focus_world: shift([0.0, 2.0, 0.0]),
            stabilize_texels: true,
        };

        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 2.2, 9.0]),
                target_world: shift([0.0, 2.2, -2.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 50.0_f32.to_radians(),
                near: 0.2,
                far: 80.0,
            },
            sun,
            sky_horizon: [0.08, 0.10, 0.14],
            sky_zenith: [0.03, 0.04, 0.07],
            ground_ambient: [0.02, 0.02, 0.03],
            bloom_threshold: 1.0,
            bloom_intensity: 0.25,
            volumetric_light: vol,
            items: vec![
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: shift([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: dark_slate,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: back_wall_mesh,
                    position_world: shift([0.0, 2.5, -10.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: dark_slate,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                // Overhead canopy spanning ONLY the LEFT half (x=-12.2..-0.2, y=4.05..4.75, z=-11..+11):
                // shadows 100% of the left air column while leaving the symmetric right air column sunlit.
                DrawItem3d {
                    mesh: canopy_mesh,
                    position_world: shift([-6.2, 4.4, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: dark_slate,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).expect("pixel index");
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    let mean_luma_rect = |rgba: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| -> u32 {
        let mut sum = 0u64;
        let mut n = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = pixel_at(rgba, x, y);
                let l = (u64::from(p[0]) * 3 + u64::from(p[1]) * 6 + u64::from(p[2])) / 10;
                sum += l;
                n += 1;
            }
        }
        u32::try_from(sum / n.max(1)).unwrap_or(0)
    };

    // Symmetric sun (x = 0) gives IDENTICAL Mie forward angle and IDENTICAL 19 m ray depth on left & right!
    let fwd_sun = [0.0, 0.65, -0.76];
    let scene_off = build_scene([0.0, 0.0, 0.0], false, fwd_sun);
    let (stats_off, _) = renderer
        .render_frame(&mut gpu, &scene_off, None)
        .expect("render vol off");
    assert!(!stats_off.volumetric_light_enabled);
    let rgba_off = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let scene_on = build_scene([0.0, 0.0, 0.0], true, fwd_sun);
    let (stats_on, _) = renderer
        .render_frame(&mut gpu, &scene_on, None)
        .expect("render vol on");
    assert!(stats_on.volumetric_light_enabled);
    let rgba_on = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Sample symmetric air patches below the canopy looking straight at the dark back wall:
    // Left patch (x=24..96, y=82..126) enters the left canopy shadow within ~0.5 m of the camera.
    // Right patch (x=224..296, y=82..126) has identical Mie angle & 19 m ray depth in open sunlight!
    let left_off = mean_luma_rect(&rgba_off, 24, 96, 82, 126);
    let left_on = mean_luma_rect(&rgba_on, 24, 96, 82, 126);
    let right_off = mean_luma_rect(&rgba_off, 224, 296, 82, 126);
    let right_on = mean_luma_rect(&rgba_on, 224, 296, 82, 126);

    let shadow_air_gain = left_on.saturating_sub(left_off);
    let lit_air_gain = right_on.saturating_sub(right_off);

    let mut shaft_brightened_px = 0u32;
    for y in 20..(h - 20) {
        for x in (w / 2)..(w - 16) {
            let a = pixel_at(&rgba_off, x, y);
            let b = pixel_at(&rgba_on, x, y);
            if b[0] > a[0].saturating_add(20) {
                shaft_brightened_px = shaft_brightened_px.saturating_add(1);
            }
        }
    }

    assert!(
        lit_air_gain >= 22 && shaft_brightened_px >= 1200,
        "volumetric sun shafts must visibly illuminate sunlit air (lit_gain={lit_air_gain}, shaft_px={shaft_brightened_px}, right_off={right_off}, right_on={right_on})"
    );
    assert!(
        lit_air_gain > shadow_air_gain.saturating_mul(2),
        "CSM shadow carving must keep shadowed air dark relative to sunlit shafts (lit_gain={lit_air_gain} vs shadow_gain={shadow_air_gain}, left_off={left_off}, left_on={left_on})"
    );

    // Henyey-Greenstein Mie anisotropy check: sun behind camera produces weaker scattering than forward sun.
    let back_sun = [0.0, 0.65, 0.76];
    let scene_back_off = build_scene([0.0, 0.0, 0.0], false, back_sun);
    renderer
        .render_frame(&mut gpu, &scene_back_off, None)
        .expect("render back sun off");
    let rgba_back_off = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let scene_back_on = build_scene([0.0, 0.0, 0.0], true, back_sun);
    renderer
        .render_frame(&mut gpu, &scene_back_on, None)
        .expect("render back sun on");
    let rgba_back_on = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let back_lit_gain = mean_luma_rect(&rgba_back_on, 224, 296, 82, 126)
        .saturating_sub(mean_luma_rect(&rgba_back_off, 224, 296, 82, 126));
    assert!(
        lit_air_gain > back_lit_gain.saturating_mul(3) / 2,
        "Mie forward scattering must brighten forward-facing shafts over back-lit shafts (fwd_gain={lit_air_gain} vs back_gain={back_lit_gain})"
    );

    // +100 km camera-relative bit-identity (with world-grid shadow texel snapping off so arbitrary
    // world shift does not change the absolute world-grid shadow texel phase).
    let mut origin_unsnapped = scene_on.clone();
    origin_unsnapped.sun.stabilize_texels = false;
    renderer
        .render_frame(&mut gpu, &origin_unsnapped, None)
        .expect("render origin unsnapped vol");
    let rgba_origin_unsnapped = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let far_offset = [100_000.0, -5_000.0, 100_000.0];
    let mut scene_far = build_scene(far_offset, true, fwd_sun);
    scene_far.sun.stabilize_texels = false;
    renderer
        .render_frame(&mut gpu, &scene_far, None)
        .expect("render +100km vol");
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_origin_unsnapped
        .iter()
        .zip(rgba_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "volumetric god-rays must be 100% bit-identical at +100 km (max_diff={max_100km_diff})"
    );

    // Live viewport resize roundtrip keeps half-res volumetric targets & bind groups exact!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer.render_frame(&mut gpu, &scene_on, None).unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer.render_frame(&mut gpu, &scene_on, None).unwrap();
    let rgba_after_resize = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_resize_diff = rgba_on
        .iter()
        .zip(rgba_after_resize.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "volumetric god-rays must roundtrip resize bit-identically (max_diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_volumetric_ok: backend={:?} msaa={} lit_gain={lit_air_gain} shadow_gain={shadow_air_gain} back_gain={back_lit_gain} shaft_px={shaft_brightened_px} 100km_exact=true resize_exact=true",
        gpu.capabilities().backend,
        stats_on.msaa_samples,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_cinema_bokeh_dof_and_fxaa_311_resize_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_cinema_bokeh_dof_and_fxaa_311_resize_and_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    // Use msaa_samples = 1 so FXAA 3.11 genuinely smooths real 1x WebGPU/WebGL2 diagonal aliasing!
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            enable_hiz_occlusion: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d");

    let near_box = renderer
        .upload_mesh(
            &mut gpu,
            "dof_near_pillar",
            &generate_box([0.52, 1.3, 0.45]),
        )
        .expect("upload near box");
    let mid_box = renderer
        .upload_mesh(&mut gpu, "dof_mid_pillar", &generate_box([0.92, 2.3, 0.6]))
        .expect("upload mid box");
    let far_box = renderer
        .upload_mesh(&mut gpu, "dof_far_pillar", &generate_box([2.0, 5.2, 0.8]))
        .expect("upload far box");

    // High-contrast black-and-white procedural checker material makes bokeh blur unmistakable!
    let mut checker_mat = Material3d::pbr([0.96, 0.96, 0.96], 0.0, 0.7);
    checker_mat.checker_scale = 7.0;

    let build_scene = |offset: [f64; 3],
                       dof: engine_gpu_3d::DepthOfField3dSettings,
                       fxaa: engine_gpu_3d::Fxaa3dSettings|
     -> Scene3d {
        let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 1.5, 8.0]),
                target_world: shift([0.0, 1.5, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 48.0_f32.to_radians(),
                near: 0.2,
                far: 80.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.15, 0.45, 0.88],
                color: [1.0, 0.98, 0.95],
                intensity: 2.6,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.06, 0.08, 0.14],
            sky_zenith: [0.06, 0.08, 0.14],
            ground_ambient: [0.06, 0.08, 0.14],
            dof,
            fxaa,
            items: vec![
                // Left foreground pillar at distance 4.4 m (CoC < 0 -> out-of-focus near!)
                DrawItem3d {
                    mesh: near_box,
                    position_world: shift([-1.65, 1.5, 3.6]),
                    rotation_y_radians: 0.32,
                    scale: [1.0, 1.0, 1.0],
                    material: checker_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Center focal-plane pillar at distance 8.0 m (CoC == 0 -> razor sharp!)
                DrawItem3d {
                    mesh: mid_box,
                    position_world: shift([0.0, 1.5, 0.0]),
                    rotation_y_radians: 0.35,
                    scale: [1.0, 1.0, 1.0],
                    material: checker_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Right far background pillar at distance 18.0 m (CoC > 0 -> out-of-focus far!)
                DrawItem3d {
                    mesh: far_box,
                    position_world: shift([6.4, 1.5, -10.0]),
                    rotation_y_radians: -0.25,
                    scale: [1.0, 1.0, 1.0],
                    material: checker_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).expect("pixel index");
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    let off_scene = build_scene(
        [0.0, 0.0, 0.0],
        engine_gpu_3d::DepthOfField3dSettings::default(),
        engine_gpu_3d::Fxaa3dSettings::default(),
    );
    let (stats_off, _) = renderer
        .render_frame(&mut gpu, &off_scene, None)
        .expect("render baseline");
    assert!(!stats_off.dof_enabled && !stats_off.fxaa_enabled);
    let rgba_off = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 1. Cinema Bokeh Depth-of-Field focused tightly on the center pillar (8.0 m ± 1.4 m).
    let dof_cfg = engine_gpu_3d::DepthOfField3dSettings::cinematic(8.0, 1.4, 6.5);
    let dof_scene = build_scene(
        [0.0, 0.0, 0.0],
        dof_cfg,
        engine_gpu_3d::Fxaa3dSettings::default(),
    );
    let (stats_dof, _) = renderer
        .render_frame(&mut gpu, &dof_scene, None)
        .expect("render dof");
    assert!(stats_dof.dof_enabled && !stats_dof.fxaa_enabled);
    let rgba_dof = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let count_diff_rect =
        |a: &[u8], b: &[u8], x0: u32, x1: u32, y0: u32, y1: u32, thresh: u8| -> (u32, u8) {
            let mut changed = 0u32;
            let mut max_d = 0u8;
            for y in y0..y1 {
                for x in x0..x1 {
                    let pa = pixel_at(a, x, y);
                    let pb = pixel_at(b, x, y);
                    let d = pa[0]
                        .abs_diff(pb[0])
                        .max(pa[1].abs_diff(pb[1]))
                        .max(pa[2].abs_diff(pb[2]));
                    max_d = max_d.max(d);
                    if d >= thresh {
                        changed = changed.saturating_add(1);
                    }
                }
            }
            (changed, max_d)
        };

    // Near foreground pillar (left screen column x=35..105, y=45..135) must blur heavily!
    let (near_blur_px, _) = count_diff_rect(&rgba_off, &rgba_dof, 35, 105, 45, 135, 16);
    // Center focal pillar interior (x=140..180, y=55..125) must remain razor-sharp!
    let (focus_changed_px, focus_max_diff) =
        count_diff_rect(&rgba_off, &rgba_dof, 140, 180, 55, 125, 4);
    // Far background pillar (right screen column x=220..290, y=45..135) must blur heavily!
    let (far_blur_px, _) = count_diff_rect(&rgba_off, &rgba_dof, 220, 290, 45, 135, 16);

    assert!(
        near_blur_px >= 250,
        "near foreground pillar must exhibit strong bokeh blur (near_blur_px={near_blur_px})"
    );
    assert_eq!(
        focus_changed_px, 0,
        "in-focus center pillar interior must stay 100% razor-sharp with zero bleed (changed={focus_changed_px}, max_diff={focus_max_diff})"
    );
    assert!(
        far_blur_px >= 250,
        "far background pillar must exhibit strong bokeh blur (far_blur_px={far_blur_px})"
    );

    // 2. FXAA 3.11 edge-aware anti-aliasing on 1x rendered rotated diagonal silhouettes!
    let fxaa_cfg = engine_gpu_3d::Fxaa3dSettings::high_quality();
    let fxaa_scene = build_scene(
        [0.0, 0.0, 0.0],
        engine_gpu_3d::DepthOfField3dSettings::default(),
        fxaa_cfg,
    );
    let (stats_fxaa, _) = renderer
        .render_frame(&mut gpu, &fxaa_scene, None)
        .expect("render fxaa");
    assert!(!stats_fxaa.dof_enabled && stats_fxaa.fxaa_enabled);
    let rgba_fxaa = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let (fxaa_edge_px, _) = count_diff_rect(&rgba_off, &rgba_fxaa, 0, w, 0, h, 10);
    // Top-left flat dark sky patch (x=4..24, y=4..24) must trigger FXAA early-exit (0 diff!).
    let (_, flat_sky_diff) = count_diff_rect(&rgba_off, &rgba_fxaa, 4, 24, 4, 24, 1);

    assert!(
        fxaa_edge_px >= 120,
        "FXAA 3.11 must smooth jagged high-contrast 1x edges (fxaa_edge_px={fxaa_edge_px})"
    );
    assert_eq!(
        flat_sky_diff, 0,
        "FXAA 3.11 must early-exit bit-identically on flat interiors (flat_sky_diff={flat_sky_diff})"
    );

    // 3. Combined DoF + FXAA +100 km camera-relative bit-identity!
    let both_origin = build_scene([0.0, 0.0, 0.0], dof_cfg, fxaa_cfg);
    let (stats_both, _) = renderer
        .render_frame(&mut gpu, &both_origin, None)
        .expect("render both origin");
    assert!(stats_both.dof_enabled && stats_both.fxaa_enabled);
    let rgba_both = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let both_far = build_scene([100_000.0, -5_000.0, 100_000.0], dof_cfg, fxaa_cfg);
    renderer
        .render_frame(&mut gpu, &both_far, None)
        .expect("render both +100km");
    let rgba_both_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_both
        .iter()
        .zip(rgba_both_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "combined DoF + FXAA must be 100% bit-identical at +100 km (max_diff={max_100km_diff})"
    );

    // 4. Live viewport resize roundtrip keeps DoF + FXAA bit-identical with zero leaks!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer.render_frame(&mut gpu, &both_origin, None).unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer.render_frame(&mut gpu, &both_origin, None).unwrap();
    let rgba_after_resize = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_resize_diff = rgba_both
        .iter()
        .zip(rgba_after_resize.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "combined DoF + FXAA must roundtrip resize bit-identically (max_diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_dof_fxaa_ok: backend={:?} near_blur_px={near_blur_px} focus_max_diff={focus_max_diff} far_blur_px={far_blur_px} fxaa_edge_px={fxaa_edge_px} flat_sky_diff={flat_sky_diff} 100km_exact=true resize_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_gpu_wind_foliage_trample_csm_shadows_resize_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_gpu_wind_foliage_trample_csm_shadows_resize_and_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            enable_hiz_occlusion: false,
            msaa_samples: 4,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d");

    // Gentle rolling dirt heightfield meadow anchored at (-8, 0, -8) spanning 16x16 m.
    let terrain0 =
        Heightfield3d::generate_procedural_hills(17, 17, 1.0, [-8.0, 0.0, -8.0], 1.1, 1337);
    let terrain_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "foliage_meadow_terrain",
            &terrain0.build_mesh(TerrainChunkConfig3d::default()),
        )
        .expect("upload meadow terrain");
    let canopy_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "foliage_shadow_canopy",
            &generate_box([2.2, 0.3, 2.2]),
        )
        .expect("upload shadow canopy");

    let dirt_mat = Material3d::pbr([0.34, 0.21, 0.12], 0.0, 0.92);
    let stone_mat = Material3d::pbr([0.28, 0.28, 0.30], 0.0, 0.85);

    let center_y0 = terrain0.sample_height_world(0.0, 0.0).unwrap_or(0.5);

    let scatter_cfg = engine_gpu_3d::FoliageScatterConfig3d {
        count: 900,
        seed: 777,
        min_height_world: f64::NEG_INFINITY,
        max_height_world: f64::INFINITY,
        max_slope: 0.55,
        scale_range: [0.95, 1.45],
        height_scale_range: [0.95, 1.40],
        base_embed_y: 0.04,
    };
    let base_field = engine_gpu_3d::FoliageField3d::scatter_on_heightfield(&terrain0, &scatter_cfg);
    assert!(
        base_field.instances.len() >= 600,
        "scatter must populate dense meadow, got {}",
        base_field.instances.len()
    );

    let build_scene =
        |offset: [f64; 3], time_secs: f32, trample: bool, with_shadow_canopy: bool| -> Scene3d {
            let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
            let mut field = base_field.clone();
            field.origin_world = shift(field.origin_world);
            for inst in &mut field.instances {
                inst.position_world = shift(inst.position_world);
            }
            field.wind_strength = 0.48;
            field.wind_speed = 2.6;
            field.time_secs = time_secs;
            field.root_color = [0.05, 0.28, 0.06];
            field.tip_color = [0.24, 0.82, 0.16];
            field.subsurface_strength = 0.75;
            if trample {
                field.trample_world = Some(shift([0.0, center_y0, 0.0]));
                field.trample_radius = 2.8;
                field.trample_strength = 1.6;
            }

            let mut items = vec![DrawItem3d {
                mesh: terrain_mesh,
                position_world: shift([-8.0, 0.0, -8.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: dirt_mat,
                casts_shadow: false,
                skin_joint_base: None,
            }];
            if with_shadow_canopy {
                // Suspended directly above the meadow center along the sun vector to cast a crisp CSM shadow onto grass!
                items.push(DrawItem3d {
                    mesh: canopy_mesh,
                    position_world: shift([0.8, center_y0 + 3.8, -0.6]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: stone_mat,
                    casts_shadow: true,
                    skin_joint_base: None,
                });
            }

            Scene3d {
                camera: Camera3d {
                    position_world: shift([0.0, center_y0 + 3.4, 7.2]),
                    target_world: shift([0.0, center_y0 + 0.4, -0.5]),
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 48.0_f32.to_radians(),
                    near: 0.2,
                    far: 120.0,
                },
                sun: DirectionalLight3d {
                    direction_to_light: [0.25, 0.94, -0.22],
                    color: [1.0, 0.96, 0.86],
                    intensity: 3.0,
                    shadow_extent: 12.0,
                    shadow_far_extent: 28.0,
                    csm_split_distance: 20.0,
                    csm_max_distance: 55.0,
                    shadow_distance: 22.0,
                    shadow_focus_world: shift([0.0, center_y0, 0.0]),
                    stabilize_texels: false,
                },
                sky_horizon: [0.46, 0.68, 0.94],
                sky_zenith: [0.10, 0.26, 0.62],
                ground_ambient: [0.08, 0.12, 0.08],
                foliage_fields: vec![field],
                items,
                ..Scene3d::default()
            }
        };

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).expect("pixel index");
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // 1. Render dense sunlit meadow at t=0.0.
    let scene_t0 = build_scene([0.0, 0.0, 0.0], 0.0, false, false);
    let (stats_t0, _) = renderer
        .render_frame(&mut gpu, &scene_t0, None)
        .expect("render meadow t0");
    assert!(
        stats_t0.foliage_instances_drawn >= 300,
        "must draw hundreds of frustum-visible grass tufts in 1 draw call, got {}",
        stats_t0.foliage_instances_drawn
    );
    let rgba_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 2. Render wind-animated meadow at t=2.2.
    let scene_t2 = build_scene([0.0, 0.0, 0.0], 2.2, false, false);
    renderer
        .render_frame(&mut gpu, &scene_t2, None)
        .expect("render meadow t2");
    let rgba_t2 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 3. Render interactive player trample parting the center grass!
    let scene_trample = build_scene([0.0, 0.0, 0.0], 0.0, true, false);
    renderer
        .render_frame(&mut gpu, &scene_trample, None)
        .expect("render meadow trampled");
    let rgba_trample = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 4. Render overhead shadow canopy casting CSM shadow across the grass blades!
    let scene_shadow = build_scene([0.0, 0.0, 0.0], 0.0, false, true);
    renderer
        .render_frame(&mut gpu, &scene_shadow, None)
        .expect("render meadow shadowed");
    let rgba_shadow = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut grass_green_px = 0u32;
    let mut wind_anim_px = 0u32;
    let mut trample_diff_px = 0u32;
    let mut shadow_dark_px = 0u32;
    for y in (h / 3)..h {
        for x in 0..w {
            let p0 = pixel_at(&rgba_t0, x, y);
            let p2 = pixel_at(&rgba_t2, x, y);
            let pt = pixel_at(&rgba_trample, x, y);
            let ps = pixel_at(&rgba_shadow, x, y);
            let is_grass = p0[1] > p0[0].saturating_add(16) && p0[1] > p0[2].saturating_add(16);
            if is_grass {
                grass_green_px = grass_green_px.saturating_add(1);
                if p0[1] > ps[1].saturating_add(24) {
                    shadow_dark_px = shadow_dark_px.saturating_add(1);
                }
            }
            let d_wind = p0[0]
                .abs_diff(p2[0])
                .max(p0[1].abs_diff(p2[1]))
                .max(p0[2].abs_diff(p2[2]));
            if d_wind >= 18 {
                wind_anim_px = wind_anim_px.saturating_add(1);
            }
            if (w / 4..3 * w / 4).contains(&x) && (h / 2..h).contains(&y) {
                let d_tr = p0[0]
                    .abs_diff(pt[0])
                    .max(p0[1].abs_diff(pt[1]))
                    .max(p0[2].abs_diff(pt[2]));
                if d_tr >= 20 {
                    trample_diff_px = trample_diff_px.saturating_add(1);
                }
            }
        }
    }

    assert!(
        grass_green_px >= 6000,
        "instanced foliage meadow must cover terrain with lush green blades (grass_green_px={grass_green_px})"
    );
    assert!(
        wind_anim_px >= 1200,
        "GPU wind waves must visibly bend grass blades across time_secs (wind_anim_px={wind_anim_px})"
    );
    assert!(
        trample_diff_px >= 300,
        "interactive player trample must visibly part grass blades at meadow center (trample_diff_px={trample_diff_px})"
    );
    assert!(
        shadow_dark_px >= 350,
        "4-cascade CSM shadow map must visibly darken shadowed grass blades (shadow_dark_px={shadow_dark_px})"
    );

    // 5. +100 km camera-relative bit-identity (terrain + scattered foliage + wind phase + trample + CSM shadow)!
    let far_offset = [100_000.0, -5_000.0, 100_000.0];
    let scene_far = build_scene(far_offset, 2.2, true, true);
    let scene_orig_full = build_scene([0.0, 0.0, 0.0], 2.2, true, true);
    renderer
        .render_frame(&mut gpu, &scene_orig_full, None)
        .expect("render origin full foliage");
    let rgba_orig_full = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(&mut gpu, &scene_far, None)
        .expect("render +100km full foliage");
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_orig_full
        .iter()
        .zip(rgba_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "wind-animated foliage + trample + CSM shadows must be 100% bit-identical at +100 km (max_diff={max_100km_diff})"
    );

    // 6. Live viewport resize roundtrip keeps foliage exact with zero reallocations or leaks!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer
        .render_frame(&mut gpu, &scene_orig_full, None)
        .unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer
        .render_frame(&mut gpu, &scene_orig_full, None)
        .unwrap();
    let rgba_after_resize = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_resize_diff = rgba_orig_full
        .iter()
        .zip(rgba_after_resize.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "wind-animated foliage must roundtrip resize bit-identically (max_diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_foliage_ok: backend={:?} msaa={} drawn={} culled={} green_px={grass_green_px} wind_px={wind_anim_px} trample_px={trample_diff_px} shadow_px={shadow_dark_px} 100km_exact=true resize_exact=true",
        gpu.capabilities().backend,
        stats_t0.msaa_samples,
        stats_t0.foliage_instances_drawn,
        stats_t0.foliage_instances_culled,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_perspective_shadow_casting_spotlights_pbr_cel_skinned_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_perspective_shadow_casting_spotlights_pbr_cel_skinned_and_100km",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create 3D renderer for spotlight shadow proof");

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "spot_floor", &generate_ground_plane(10.0, 10.0))
        .unwrap();
    let wall_mesh = renderer
        .upload_mesh(&mut gpu, "spot_cel_wall", &generate_box([5.2, 2.4, 0.22]))
        .unwrap();
    let pillar_mesh = renderer
        .upload_mesh(&mut gpu, "spot_pillar", &generate_box([0.46, 1.35, 0.46]))
        .unwrap();
    let (raw_skinned, skeleton, clip) = generate_articulated_pillar(2.15, 0.28, 18, 12);
    let skinned_mesh = renderer
        .upload_mesh(&mut gpu, "spot_skinned_caster", &raw_skinned)
        .unwrap();

    let build_scene = |offset: [f64; 3], casts_shadow: bool, anim_time: f32| -> Scene3d {
        let p = |v: [f64; 3]| [v[0] + offset[0], v[1] + offset[1], v[2] + offset[2]];
        let mut skin_palette = SkinPalette3d::default();
        let pose = clip.sample_pose(&skeleton, anim_time, true);
        skeleton.compute_skin_palette(&pose, &mut skin_palette, 0);

        let gold_dir = [0.2 - (-2.9), 0.55 - 3.1, -1.9 - 2.5];
        let cyan_dir = [-0.2 - 2.9, 0.55 - 3.1, -1.9 - 2.5];

        Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 4.3, 5.4]),
                target_world: p([0.0, 0.85, -1.2]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 46.0_f32.to_radians(),
                near: 0.2,
                far: 45.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.2, 0.9, 0.3],
                color: [1.0, 1.0, 1.0],
                intensity: 0.0,
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.02, 0.02, 0.03],
            sky_zenith: [0.01, 0.01, 0.02],
            ground_ambient: [0.02, 0.02, 0.03],
            exposure: 1.0,
            tonemap_mode: TonemapMode::AcesFitted,
            skin_palette,
            spot_lights: vec![
                // Slot 0: Warm gold perspective spotlight from front-left hitting skinned + center pillars.
                SpotLight3d {
                    position_world: p([-2.9, 3.1, 2.5]),
                    direction: gold_dir,
                    color: [1.0, 0.78, 0.22],
                    intensity: 42.0,
                    range: 14.0,
                    inner_angle_rad: 18.0_f32.to_radians(),
                    outer_angle_rad: 36.0_f32.to_radians(),
                    casts_shadow,
                    shadow_bias: 0.0025,
                },
                // Slot 1: Cool cyan perspective spotlight from front-right hitting center pillar.
                SpotLight3d {
                    position_world: p([2.9, 3.1, 2.5]),
                    direction: cyan_dir,
                    color: [0.18, 0.84, 1.0],
                    intensity: 42.0,
                    range: 14.0,
                    inner_angle_rad: 18.0_f32.to_radians(),
                    outer_angle_rad: 36.0_f32.to_radians(),
                    casts_shadow,
                    shadow_bias: 0.0025,
                },
            ],
            items: vec![
                // Neutral matte PBR floor
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.78, 0.78, 0.80], 0.0, 0.88),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Neutral Cel back wall (receives both spotlight cones + cast shadows in Cel mode!)
                DrawItem3d {
                    mesh: wall_mesh,
                    position_world: p([0.0, 2.2, -3.1]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.76, 0.76, 0.82], [0.0, 0.0, 0.0], 0.0),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Central rigid pillar casting BOTH a rightward gold shadow AND a leftward cyan shadow!
                DrawItem3d {
                    mesh: pillar_mesh,
                    position_world: p([0.0, 1.35, 0.15]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.32, 0.34, 0.38], 0.1, 0.72),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                // Left articulated skinned pillar directly in Slot 0's beam so bending moves its cast shadow!
                DrawItem3d {
                    mesh: skinned_mesh,
                    position_world: p([-1.45, 0.0, 0.45]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.36, 0.30, 0.42], 0.1, 0.68),
                    casts_shadow: true,
                    skin_joint_base: Some(0),
                },
            ],
            ..Scene3d::default()
        }
    };

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * w + x) * 4).unwrap();
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // 1. Unshadowed baseline: Pass A2 must be skipped completely (0 active lights, 0 draws).
    let scene_unshadowed_t0 = build_scene([0.0, 0.0, 0.0], false, 0.0);
    let (stats_unshadowed, _) = renderer
        .render_frame(&mut gpu, &scene_unshadowed_t0, None)
        .expect("render unshadowed spotlights");
    assert_eq!(stats_unshadowed.spot_shadow_lights_active, 0);
    assert_eq!(stats_unshadowed.spot_shadow_draws, 0);
    let rgba_unshadowed_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 2. Shadowed frame (2 simultaneous shadow-casting spotlights in 2x2 atlas, rest pose t=0.0).
    let scene_shadowed_t0 = build_scene([0.0, 0.0, 0.0], true, 0.0);
    let (stats_shadowed, _) = renderer
        .render_frame(&mut gpu, &scene_shadowed_t0, None)
        .expect("render shadowed spotlights");
    assert_eq!(stats_shadowed.spot_shadow_lights_active, 2);
    assert!(
        stats_shadowed.spot_shadow_draws >= 4,
        "2 casters across 2 shadow-casting spotlights must record >= 4 shadow draws, got {}",
        stats_shadowed.spot_shadow_draws
    );
    let rgba_shadowed_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut gold_shadow_px = 0u32;
    let mut cyan_shadow_px = 0u32;
    let mut pbr_floor_shadow_px = 0u32;
    let mut cel_wall_shadow_px = 0u32;
    let mut still_lit_px = 0u32;

    for y in 0..h {
        for x in 0..w {
            let pu = pixel_at(&rgba_unshadowed_t0, x, y);
            let ps = pixel_at(&rgba_shadowed_t0, x, y);
            let r_drop = pu[0].saturating_sub(ps[0]);
            let b_drop = pu[2].saturating_sub(ps[2]);
            let max_drop = r_drop.max(pu[1].saturating_sub(ps[1])).max(b_drop);

            if r_drop >= 24 && r_drop > b_drop.saturating_add(8) {
                gold_shadow_px = gold_shadow_px.saturating_add(1);
            }
            if b_drop >= 24 && b_drop > r_drop.saturating_add(8) {
                cyan_shadow_px = cyan_shadow_px.saturating_add(1);
            }
            if max_drop >= 24 {
                if y >= h / 2 {
                    pbr_floor_shadow_px = pbr_floor_shadow_px.saturating_add(1);
                } else {
                    cel_wall_shadow_px = cel_wall_shadow_px.saturating_add(1);
                }
            } else if ps[0].max(ps[1]).max(ps[2]) >= 85 {
                still_lit_px = still_lit_px.saturating_add(1);
            }
        }
    }

    assert!(
        gold_shadow_px >= 400,
        "Slot 0 warm gold spotlight must cast a clear perspective shadow (gold_shadow_px={gold_shadow_px})"
    );
    assert!(
        cyan_shadow_px >= 400,
        "Slot 1 cool cyan spotlight must independently cast a perspective shadow (cyan_shadow_px={cyan_shadow_px})"
    );
    assert!(
        pbr_floor_shadow_px >= 400,
        "spotlight shadows must darken the PBR floor (pbr_floor_shadow_px={pbr_floor_shadow_px})"
    );
    assert!(
        cel_wall_shadow_px >= 150,
        "spotlight shadows must darken the Cel-shaded back wall (cel_wall_shadow_px={cel_wall_shadow_px})"
    );
    assert!(
        still_lit_px >= 3000,
        "unoccluded floor & wall regions inside spotlight cones must remain brightly lit (still_lit_px={still_lit_px})"
    );

    // 3. GPU-skinned caster shadow deformation: compare shadow mask (unshadowed - shadowed)
    //    between rest pose (t=0.0) and bent pose (t=0.75) to isolate pure cast-shadow motion!
    let scene_unshadowed_bent = build_scene([0.0, 0.0, 0.0], false, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_unshadowed_bent, None)
        .expect("render unshadowed bent");
    let rgba_unshadowed_bent = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let scene_shadowed_bent = build_scene([0.0, 0.0, 0.0], true, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_shadowed_bent, None)
        .expect("render shadowed bent");
    let rgba_shadowed_bent = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut skinned_shadow_shift_px = 0u32;
    for y in 0..h {
        for x in 0..w {
            let u0 = pixel_at(&rgba_unshadowed_t0, x, y);
            let s0 = pixel_at(&rgba_shadowed_t0, x, y);
            let u1 = pixel_at(&rgba_unshadowed_bent, x, y);
            let s1 = pixel_at(&rgba_shadowed_bent, x, y);
            let sh0 = u0[0].saturating_sub(s0[0]) >= 22;
            let sh1 = u1[0].saturating_sub(s1[0]) >= 22;
            if sh0 != sh1 {
                skinned_shadow_shift_px = skinned_shadow_shift_px.saturating_add(1);
            }
        }
    }
    assert!(
        skinned_shadow_shift_px >= 120,
        "bending the GPU-skinned pillar must visibly deform its spotlight shadow (skinned_shadow_shift_px={skinned_shadow_shift_px})"
    );

    // 4. +100 km camera-relative bit-identity (both shadowed spotlights + skinned shadow + PBR/Cel)!
    let scene_far = build_scene([100_000.0, -5_000.0, 100_000.0], true, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_far, None)
        .expect("render +100km shadowed spotlights");
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_100km_diff = rgba_shadowed_bent
        .iter()
        .zip(rgba_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_100km_diff, 0,
        "perspective spotlight shadows must be 100% bit-identical at +100 km (max_diff={max_100km_diff})"
    );

    // 5. Live device-loss recovery reproduces bit-identical spotlight shadows without rebuilding Renderer3d!
    gpu.recreate_device_blocking()
        .expect("device loss recovery for spotlight shadows");
    renderer
        .render_frame(&mut gpu, &scene_shadowed_bent, None)
        .expect("render shadowed spotlights after device recovery");
    let rgba_recovered = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_recovery_diff = rgba_shadowed_bent
        .iter()
        .zip(rgba_recovered.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_recovery_diff, 0,
        "device-loss recovery must reproduce spotlight shadows bit-identically (max_diff={max_recovery_diff})"
    );

    eprintln!(
        "[gpu_3d_proof] live_spot_shadows_ok: backend={:?} active={} draws={} gold_sh_px={gold_shadow_px} cyan_sh_px={cyan_shadow_px} pbr_sh_px={pbr_floor_shadow_px} cel_sh_px={cel_wall_shadow_px} lit_px={still_lit_px} skin_shift_px={skinned_shadow_shift_px} 100km_exact=true recovery_exact=true",
        gpu.capabilities().backend,
        stats_shadowed.spot_shadow_lights_active,
        stats_shadowed.spot_shadow_draws,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_color_grading_cube_lut_presets_trilinear_recovery_and_resize() {
    let mut gpu = require_gpu(
        "live_3d_color_grading_cube_lut_presets_trilinear_recovery_and_resize",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create 3D renderer for 3D LUT proof");

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "lut_floor", &generate_ground_plane(10.0, 10.0))
        .unwrap();
    let sphere_mesh = renderer
        .upload_mesh(&mut gpu, "lut_sphere", &generate_uv_sphere(0.85, 24, 16))
        .unwrap();
    let box_mesh = renderer
        .upload_mesh(&mut gpu, "lut_box", &generate_box([0.75, 0.75, 0.75]))
        .unwrap();

    let build_scene = |lut_intensity: f32| -> Scene3d {
        Scene3d {
            camera: Camera3d {
                position_world: [0.0, 2.2, 5.2],
                target_world: [0.0, 0.9, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 44.0_f32.to_radians(),
                near: 0.2,
                far: 45.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.45, 0.85, 0.55],
                color: [1.0, 0.97, 0.92],
                intensity: 2.6,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.35, 0.65, 0.96],
            sky_zenith: [0.08, 0.25, 0.78],
            ground_ambient: [0.14, 0.14, 0.16],
            exposure: 1.05,
            tonemap_mode: TonemapMode::AcesFitted,
            post_fx: PostFx3dSettings {
                lut_intensity,
                ..PostFx3dSettings::default()
            },
            items: vec![
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: [0.0, 0.0, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.36, 0.38, 0.42], 0.0, 0.82),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Vivid crimson PBR sphere on the left
                DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: [-1.4, 0.95, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.92, 0.14, 0.12], 0.05, 0.35),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                // Vivid emerald Cel sphere in the center
                DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: [0.0, 0.95, 0.1],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.14, 0.88, 0.26], [0.5, 1.0, 0.6], 0.0),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                // Warm golden box on the right
                DrawItem3d {
                    mesh: box_mesh,
                    position_world: [1.45, 0.75, 0.0],
                    rotation_y_radians: 0.35,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.96, 0.76, 0.18], 0.15, 0.42),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Baseline with lut_intensity = 0.0 (bypassed).
    let (stats_off, _) = renderer
        .render_frame(&mut gpu, &build_scene(0.0), None)
        .expect("render baseline without LUT");
    assert!(!stats_off.color_lut_active);
    let rgba_base = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 2. Identity LUT at intensity = 1.0 must match baseline within <= 1 LSB across all 57,600 pixels!
    let (stats_id, _) = renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render identity LUT");
    assert!(stats_id.color_lut_active);
    let rgba_id = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_identity_diff = rgba_base
        .iter()
        .zip(rgba_id.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_identity_diff <= 1,
        "16x16x16 identity LUT strip must match ungraded output within 1 LSB (zero slice bleed), got {max_identity_diff}"
    );

    // 3. Parse a custom 17^3 Adobe .cube R<->B swap LUT, round-trip encode/parse, upload, and
    //    verify GPU trilinear output matches CPU `ColorLut3d::sample_cpu` across the whole frame!
    let mut cube_17 = String::from(
        "TITLE \"SwapRB17Live\"\nLUT_3D_SIZE 17\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n",
    );
    for b in 0..17u32 {
        for g in 0..17u32 {
            for r in 0..17u32 {
                let rf = f32::from(u16::try_from(r).unwrap()) / 16.0;
                let gf = f32::from(u16::try_from(g).unwrap()) / 16.0;
                let bf = f32::from(u16::try_from(b).unwrap()) / 16.0;
                cube_17.push_str(&format!("{bf:.6} {gf:.6} {rf:.6}\n"));
            }
        }
    }
    let swap_lut = ColorLut3d::parse_cube(cube_17.as_bytes()).expect("parse 17^3 .cube");
    let swap_lut =
        ColorLut3d::parse_cube(swap_lut.encode_cube().as_bytes()).expect("roundtrip 16^3 .cube");
    renderer
        .set_color_lut(&mut gpu, &swap_lut)
        .expect("upload custom swap .cube LUT");
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render swap LUT");
    let rgba_swap = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut max_gpu_vs_cpu_err = 0u8;
    let mut swapped_sky_px = 0u32;
    for (base_px, swap_px) in rgba_base
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_swap.as_chunks::<4>().0.iter())
    {
        let cpu = swap_lut.sample_cpu([
            f32::from(base_px[0]) / 255.0,
            f32::from(base_px[1]) / 255.0,
            f32::from(base_px[2]) / 255.0,
        ]);
        for c in 0..3 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let exp = (cpu[c].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            max_gpu_vs_cpu_err = max_gpu_vs_cpu_err.max(swap_px[c].abs_diff(exp));
        }
        if base_px[2] > base_px[0].saturating_add(50) && swap_px[0] > swap_px[2].saturating_add(45)
        {
            swapped_sky_px = swapped_sky_px.saturating_add(1);
        }
    }
    assert!(
        max_gpu_vs_cpu_err <= 3,
        "GPU trilinear LUT strip must match CPU trilinear sample within 3 LSB, got {max_gpu_vs_cpu_err}"
    );
    assert!(
        swapped_sky_px >= 5_000,
        "R<->B .cube swap LUT must turn blue sky warm orange-red across >=5k pixels, got {swapped_sky_px}"
    );

    // 4. Noir cinema preset collapses saturated vivid spheres to dramatic cool-tinted monochrome!
    let noir_lut = ColorLut3d::preset(ColorLutPreset3d::Noir);
    renderer
        .set_color_lut(&mut gpu, &noir_lut)
        .expect("upload Noir LUT");
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render Noir LUT");
    let rgba_noir = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_base_chroma = rgba_base
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]))
        .max()
        .unwrap_or(0);
    let max_noir_chroma = rgba_noir
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]))
        .max()
        .unwrap_or(0);
    assert!(
        max_base_chroma >= 100 && max_noir_chroma <= 20,
        "Noir LUT must collapse max chroma from {max_base_chroma} down to <= 20, got {max_noir_chroma}"
    );

    // 5. TealOrange preset shifts color mood, survives live resize AND live device-loss recovery bit-identically!
    let teal_orange_lut = ColorLut3d::preset(ColorLutPreset3d::TealOrange);
    renderer
        .set_color_lut(&mut gpu, &teal_orange_lut)
        .expect("upload TealOrange LUT");
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render TealOrange LUT");
    let rgba_to = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let to_changed_px = rgba_base
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_to.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0])
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]))
                >= 12
        })
        .count();
    assert!(
        to_changed_px >= 15_000,
        "TealOrange preset must visibly grade scene mood across >=15k pixels, got {to_changed_px}"
    );

    // Live resize roundtrip preserves active TealOrange LUT bit-identically!
    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .unwrap();
    let rgba_to_resized = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_to, rgba_to_resized,
        "active 3D color LUT must roundtrip viewport resize bit-identically"
    );

    // Live device-loss recovery replays uploaded TealOrange LUT texture automatically!
    gpu.recreate_device_blocking()
        .expect("device loss recovery for 3D LUT");
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render TealOrange after device recovery");
    let rgba_to_recovered = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_to, rgba_to_recovered,
        "device-loss recovery must automatically restore uploaded 3D color LUT bit-identically"
    );

    // 6. clear_color_lut resets back to exact identity!
    renderer.clear_color_lut(&mut gpu).expect("clear color LUT");
    renderer
        .render_frame(&mut gpu, &build_scene(1.0), None)
        .expect("render after clear_color_lut");
    let rgba_cleared = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_id, rgba_cleared,
        "clear_color_lut must restore exact identity LUT output"
    );

    eprintln!(
        "[gpu_3d_proof] live_color_lut_ok: backend={:?} id_err={max_identity_diff} gpu_vs_cpu_err={max_gpu_vs_cpu_err} swap_sky_px={swapped_sky_px} chroma={max_base_chroma}->{max_noir_chroma} to_px={to_changed_px} resize_exact=true recovery_exact=true clear_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_omnidirectional_point_light_shadows_all_directions_pbr_cel_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_omnidirectional_point_light_shadows_all_directions_pbr_cel_and_100km",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create 3D renderer for omnidirectional point shadow proof");

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "pt_floor", &generate_ground_plane(12.0, 12.0))
        .unwrap();
    let wall_mesh = renderer
        .upload_mesh(&mut gpu, "pt_cel_wall", &generate_box([6.2, 2.6, 0.22]))
        .unwrap();
    let pillar_mesh = renderer
        .upload_mesh(&mut gpu, "pt_pillar", &generate_box([0.38, 1.15, 0.38]))
        .unwrap();
    let (raw_skinned, skeleton, clip) = generate_articulated_pillar(2.05, 0.24, 18, 12);
    let skinned_mesh = renderer
        .upload_mesh(&mut gpu, "pt_skinned_caster", &raw_skinned)
        .unwrap();

    let build_scene = |offset: [f64; 3], casts_shadow: bool, anim_time: f32| -> Scene3d {
        let p = |v: [f64; 3]| [v[0] + offset[0], v[1] + offset[1], v[2] + offset[2]];
        let mut skin_palette = SkinPalette3d::default();
        let pose = clip.sample_pose(&skeleton, anim_time, true);
        skeleton.compute_skin_palette(&pose, &mut skin_palette, 0);

        Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 4.9, 5.8]),
                target_world: p([0.0, 0.75, -0.8]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 48.0_f32.to_radians(),
                near: 0.2,
                far: 45.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.2, 0.9, 0.3],
                color: [1.0, 1.0, 1.0],
                intensity: 0.0,
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.02, 0.02, 0.03],
            sky_zenith: [0.01, 0.01, 0.02],
            ground_ambient: [0.02, 0.02, 0.03],
            exposure: 1.0,
            tonemap_mode: TonemapMode::AcesFitted,
            skin_palette,
            point_lights: vec![
                // Slot 0: Central warm amber 360-degree bulb surrounded by pillars on -X, +X, and -Z!
                PointLight3d {
                    position_world: p([0.0, 1.35, 0.0]),
                    color: [1.0, 0.72, 0.18],
                    intensity: 34.0,
                    radius: 12.0,
                    casts_shadow,
                    shadow_bias: 0.0028,
                },
                // Slot 1: Front-right cool cyan 360-degree bulb casting an independent shadow leftward!
                PointLight3d {
                    position_world: p([2.6, 1.45, 1.3]),
                    color: [0.16, 0.86, 1.0],
                    intensity: 30.0,
                    radius: 12.0,
                    casts_shadow,
                    shadow_bias: 0.0028,
                },
            ],
            items: vec![
                // Matte PBR floor
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.80, 0.80, 0.82], 0.0, 0.88),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Neutral Cel back wall receiving -Z face radial shadow!
                DrawItem3d {
                    mesh: wall_mesh,
                    position_world: p([0.0, 2.3, -3.3]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.78, 0.78, 0.82], [0.0, 0.0, 0.0], 0.0),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                // Caster 0 (-X face of Slot 0): rigid pillar to the LEFT of the center bulb
                DrawItem3d {
                    mesh: pillar_mesh,
                    position_world: p([-1.25, 1.15, 0.05]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.30, 0.32, 0.36], 0.1, 0.72),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                // Caster 1 (+X face of Slot 0 + Slot 1): GPU-skinned pillar to the RIGHT of center bulb!
                DrawItem3d {
                    mesh: skinned_mesh,
                    position_world: p([1.25, 0.0, 0.1]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.34, 0.28, 0.38], 0.1, 0.70),
                    casts_shadow: true,
                    skin_joint_base: Some(0),
                },
                // Caster 2 (-Z face of Slot 0): rigid pillar between center bulb and Cel back wall!
                DrawItem3d {
                    mesh: pillar_mesh,
                    position_world: p([0.0, 1.15, -1.45]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.32, 0.34, 0.34], 0.1, 0.72),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let pixel_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * w + x) * 4).unwrap();
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };

    // 1. Unshadowed baseline: Pass A3 skipped completely (0 active, 0 draws).
    let scene_un_t0 = build_scene([0.0, 0.0, 0.0], false, 0.0);
    let (stats_un, _) = renderer
        .render_frame(&mut gpu, &scene_un_t0, None)
        .expect("render unshadowed point lights");
    assert_eq!(stats_un.point_shadow_lights_active, 0);
    assert_eq!(stats_un.point_shadow_draws, 0);
    let rgba_un_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 2. Shadowed frame (2 simultaneous 360-deg point lights = 12 cube faces × 3 casters = 36 draws!).
    let scene_sh_t0 = build_scene([0.0, 0.0, 0.0], true, 0.0);
    let (stats_sh, _) = renderer
        .render_frame(&mut gpu, &scene_sh_t0, None)
        .expect("render shadowed point lights");
    assert_eq!(stats_sh.point_shadow_lights_active, 2);
    assert_eq!(stats_sh.point_shadow_draws, 36);
    let rgba_sh_t0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut neg_x_shadow_px = 0u32;
    let mut pos_x_shadow_px = 0u32;
    let mut neg_z_cel_shadow_px = 0u32;
    let mut slot1_cyan_shadow_px = 0u32;
    let mut still_lit_px = 0u32;

    for y in 0..h {
        for x in 0..w {
            let pu = pixel_at(&rgba_un_t0, x, y);
            let ps = pixel_at(&rgba_sh_t0, x, y);
            let r_drop = pu[0].saturating_sub(ps[0]);
            let b_drop = pu[2].saturating_sub(ps[2]);
            let max_drop = r_drop.max(pu[1].saturating_sub(ps[1])).max(b_drop);

            if r_drop >= 24 && y >= h / 2 && x < w / 2 {
                neg_x_shadow_px += 1;
            }
            if r_drop >= 24 && y >= h / 2 && x >= w / 2 {
                pos_x_shadow_px += 1;
            }
            if max_drop >= 24 && y < h / 2 {
                neg_z_cel_shadow_px += 1;
            }
            if b_drop >= 24 && b_drop > r_drop.saturating_add(8) {
                slot1_cyan_shadow_px += 1;
            }
            if max_drop < 12 && ps[0].max(ps[1]).max(ps[2]) >= 85 {
                still_lit_px += 1;
            }
        }
    }

    assert!(
        neg_x_shadow_px >= 350,
        "-X cube face must cast a crisp radial floor shadow leftward (neg_x_shadow_px={neg_x_shadow_px})"
    );
    assert!(
        pos_x_shadow_px >= 350,
        "+X cube face must cast a crisp radial floor shadow rightward (pos_x_shadow_px={pos_x_shadow_px})"
    );
    assert!(
        neg_z_cel_shadow_px >= 250,
        "-Z cube face must cast a crisp shadow onto the Cel back wall (neg_z_cel_shadow_px={neg_z_cel_shadow_px})"
    );
    assert!(
        slot1_cyan_shadow_px >= 300,
        "Slot 1 cyan 360-degree point light must independently cast shadows (slot1_cyan_shadow_px={slot1_cyan_shadow_px})"
    );
    assert!(
        still_lit_px >= 4000,
        "unoccluded room regions must stay brightly illuminated (still_lit_px={still_lit_px})"
    );

    // 3. Bending the GPU-skinned pillar visibly shifts its omnidirectional point-light shadow!
    let scene_un_bent = build_scene([0.0, 0.0, 0.0], false, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_un_bent, None)
        .expect("render unshadowed bent point");
    let rgba_un_bent = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let scene_sh_bent = build_scene([0.0, 0.0, 0.0], true, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_sh_bent, None)
        .expect("render shadowed bent point");
    let rgba_sh_bent = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut skin_shift_px = 0u32;
    for y in 0..h {
        for x in 0..w {
            let u0 = pixel_at(&rgba_un_t0, x, y);
            let s0 = pixel_at(&rgba_sh_t0, x, y);
            let u1 = pixel_at(&rgba_un_bent, x, y);
            let s1 = pixel_at(&rgba_sh_bent, x, y);
            let sh0 = u0[0].saturating_sub(s0[0]).max(u0[2].saturating_sub(s0[2])) >= 22;
            let sh1 = u1[0].saturating_sub(s1[0]).max(u1[2].saturating_sub(s1[2])) >= 22;
            if sh0 != sh1 {
                skin_shift_px += 1;
            }
        }
    }
    assert!(
        skin_shift_px >= 120,
        "bending skinned pillar must visibly deform its omnidirectional point shadow (skin_shift_px={skin_shift_px})"
    );

    // 4. +100 km camera-relative bit-identity across all 12 cube faces!
    let scene_far = build_scene([100_000.0, -5_000.0, 100_000.0], true, 0.75);
    renderer
        .render_frame(&mut gpu, &scene_far, None)
        .expect("render +100km omnidirectional point shadows");
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sh_bent, rgba_far,
        "omnidirectional point-light shadows must be 100% bit-identical at +100 km"
    );

    // 5. Live device-loss recovery reproduces bit-identical 360-degree point-light shadows!
    gpu.recreate_device_blocking()
        .expect("device loss recovery for omnidirectional point shadows");
    renderer
        .render_frame(&mut gpu, &scene_sh_bent, None)
        .expect("render point shadows after recovery");
    let rgba_rec = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sh_bent, rgba_rec,
        "device-loss recovery must reproduce 360-degree point-light shadows bit-identically"
    );

    eprintln!(
        "[gpu_3d_proof] live_point_shadows_ok: backend={:?} active={} draws={} -X={neg_x_shadow_px} +X={pos_x_shadow_px} -Z_cel={neg_z_cel_shadow_px} slot1_cyan={slot1_cyan_shadow_px} lit={still_lit_px} skin_shift={skin_shift_px} 100km_exact=true recovery_exact=true",
        gpu.capabilities().backend,
        stats_sh.point_shadow_lights_active,
        stats_sh.point_shadow_draws,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_gpu_object_id_picking_skinned_instanced_selection_outline_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_gpu_object_id_picking_skinned_instanced_selection_outline_and_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d for GPU picking & selection outline proof");

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "sel_floor", &generate_ground_plane(16.0, 16.0))
        .unwrap();
    let sphere_mesh = renderer
        .upload_mesh(&mut gpu, "sel_sphere", &generate_uv_sphere(0.85, 24, 16))
        .unwrap();
    let cube_mesh = renderer
        .upload_mesh(&mut gpu, "sel_cube", &generate_box([0.9, 0.9, 0.9]))
        .unwrap();
    let (pillar_mesh_data, pillar_skel, _pillar_clip) =
        generate_articulated_pillar(2.4, 0.34, 12, 12);
    let pillar_mesh = renderer
        .upload_mesh(&mut gpu, "sel_skinned_pillar", &pillar_mesh_data)
        .unwrap();

    // Strongly bend joints 1 & 2 toward +X so the skinned tip moves cleanly into open space well away from its rest pose and from instanced cubes!
    let mut bent_locals: Vec<engine_gpu_3d::JointTransform3d> =
        pillar_skel.joints.iter().map(|j| j.rest_local).collect();
    bent_locals[1].rotation = glam::Quat::from_rotation_z(-0.45).to_array();
    bent_locals[2].rotation = glam::Quat::from_rotation_z(-0.45).to_array();
    let mut bent_palette = engine_gpu_3d::SkinPalette3d::default();
    pillar_skel.compute_skin_palette(&bent_locals, &mut bent_palette, 0);
    let bent_tip_local = glam::Mat4::from_cols_array_2d(&bent_palette.joints[2])
        .transform_point3(glam::Vec3::new(0.0, 2.25, 0.0));

    let project_px = |cam: &Camera3d, world_pt: [f64; 3], vw: u32, vh: u32| -> (u32, u32) {
        let proj = cam
            .project_world_to_screen(world_pt, vw, vh)
            .expect("target point must project inside viewport");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let px = proj[0]
            .round()
            .clamp(0.0, f32::from(u16::try_from(vw - 1).unwrap_or(0))) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let py = proj[1]
            .round()
            .clamp(0.0, f32::from(u16::try_from(vh - 1).unwrap_or(0))) as u32;
        (px, py)
    };

    let build_scene = |offset: [f64; 3],
                       selection: engine_gpu_3d::SelectionOutline3dSettings,
                       fxaa_on: bool|
     -> Scene3d {
        let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
        let cam = Camera3d {
            position_world: shift([0.0, 2.4, 8.6]),
            target_world: shift([0.2, 1.3, 0.0]),
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 44.0_f32.to_radians(),
            near: 0.1,
            far: 80.0,
        };
        let floor_mat = Material3d::pbr([0.22, 0.25, 0.30], 0.0, 0.85);
        let sphere_mat = Material3d::pbr([0.18, 0.50, 0.90], 0.15, 0.35);
        let pillar_mat = Material3d::pbr([0.22, 0.72, 0.42], 0.1, 0.40);
        let cube_mat = Material3d::pbr([0.76, 0.28, 0.72], 0.2, 0.45);
        // First 3 instances sit BEHIND the camera (frustum-culled!) to prove pre-cull instance_index
        // survives culling identically for visible instances 3, 4, and 5!
        let batch_instances = vec![
            MeshInstance3d {
                position_world: shift([-2.0, 1.0, 30.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
            },
            MeshInstance3d {
                position_world: shift([0.0, 1.0, 30.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
            },
            MeshInstance3d {
                position_world: shift([2.0, 1.0, 30.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
            },
            MeshInstance3d {
                position_world: shift([2.5, 0.85, 0.0]),
                rotation_y_radians: 0.2,
                scale: [1.0, 1.0, 1.0],
                tint: [1.0, 0.9, 0.9],
            },
            MeshInstance3d {
                position_world: shift([2.5, 2.35, 0.0]),
                rotation_y_radians: 0.5,
                scale: [1.0, 1.0, 1.0],
                tint: [0.9, 1.0, 0.9],
            },
            MeshInstance3d {
                position_world: shift([3.9, 1.20, 0.2]),
                rotation_y_radians: 0.35,
                scale: [1.0, 1.0, 1.0],
                tint: [0.9, 0.95, 1.0],
            },
        ];
        Scene3d {
            camera: cam,
            sun: DirectionalLight3d {
                direction_to_light: [0.4, 0.8, 0.5],
                color: [1.0, 0.97, 0.92],
                intensity: 2.6,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.10, 0.16, 0.28],
            sky_zenith: [0.04, 0.07, 0.16],
            ground_ambient: [0.06, 0.07, 0.09],
            skin_palette: bent_palette,
            fxaa: engine_gpu_3d::Fxaa3dSettings {
                enabled: fxaa_on,
                ..engine_gpu_3d::Fxaa3dSettings::default()
            },
            selection,
            instanced_batches: vec![InstancedBatch3d {
                mesh: cube_mesh,
                material: cube_mat,
                casts_shadow: false,
                instances: batch_instances,
            }],
            items: vec![
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: shift([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: floor_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: shift([-2.5, 1.35, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: sphere_mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: pillar_mesh,
                    position_world: shift([-0.6, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: pillar_mat,
                    casts_shadow: false,
                    skin_joint_base: Some(0),
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. Default scene has selection disabled -> zero lazy allocations!
    let scene_base = build_scene(
        [0.0, 0.0, 0.0],
        engine_gpu_3d::SelectionOutline3dSettings::default(),
        false,
    );
    let (stats_base, _) = renderer
        .render_frame(&mut gpu, &scene_base, None)
        .expect("render base scene without selection");
    assert!(!stats_base.selection_outline_enabled);
    assert!(
        renderer.object_id_texture().is_none(),
        "selection_id GPU resources must remain unallocated until picking or selection outline is used"
    );
    let rgba_base = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // 2. Pixel-exact GPU picking across sky, static sphere, DEFORMED skinned tip, and frustum-surviving instanced cubes!
    let sky_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene_base, 10, 10)
        .expect("pick sky");
    assert_eq!(sky_pick, None, "sky pixel must decode as None");

    let sphere_px = project_px(&scene_base.camera, [-2.5, 1.35, 0.0], w, h);
    let sphere_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene_base, sphere_px.0, sphere_px.1)
        .expect("pick static sphere");
    assert_eq!(
        sphere_pick,
        Some(engine_gpu_3d::GpuObjectPick3d::Item { item_index: 1 }),
        "static sphere at {sphere_px:?} must pick Item 1"
    );

    let bent_tip_world = [
        -0.6 + f64::from(bent_tip_local.x),
        f64::from(bent_tip_local.y),
        f64::from(bent_tip_local.z),
    ];
    let bent_tip_px = project_px(&scene_base.camera, bent_tip_world, w, h);
    let rest_top_px = project_px(&scene_base.camera, [-0.6, 2.30, 0.0], w, h);
    let bent_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene_base, bent_tip_px.0, bent_tip_px.1)
        .expect("pick deformed skinned tip");
    let rest_pick = renderer
        .pick_object_at_pixel(&mut gpu, &scene_base, rest_top_px.0, rest_top_px.1)
        .expect("pick old unbent rest top");
    assert_eq!(
        bent_pick,
        Some(engine_gpu_3d::GpuObjectPick3d::Item { item_index: 2 }),
        "deformed skinned pillar tip at {bent_tip_px:?} must pick Item 2"
    );
    assert_eq!(
        rest_pick, None,
        "old unbent rest-pose top at {rest_top_px:?} must be empty sky after skinning bend"
    );

    let inst3_px = project_px(&scene_base.camera, [2.5, 0.85, 0.0], w, h);
    let inst4_px = project_px(&scene_base.camera, [2.5, 2.35, 0.0], w, h);
    let inst5_px = project_px(&scene_base.camera, [3.9, 1.20, 0.2], w, h);
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_base, inst3_px.0, inst3_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 3,
        }),
        "visible instance #3 must preserve pre-cull index 3 after instances 0..3 were culled"
    );
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_base, inst4_px.0, inst4_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 4,
        }),
    );
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_base, inst5_px.0, inst5_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 5,
        }),
    );

    // 3. Screen-Space Selection Silhouette Outline Pass on skinned Item 2 + InstancedBatch 0!
    let sel_cfg = engine_gpu_3d::SelectionOutline3dSettings {
        enabled: true,
        selected_items: vec![2],
        selected_batches: vec![0],
        outline_color: [1.0, 0.55, 0.05, 1.0],
        outline_width_px: 2.0,
        fill_tint: [1.0, 0.65, 0.15, 0.15],
        ..engine_gpu_3d::SelectionOutline3dSettings::default()
    };
    let scene_sel = build_scene([0.0, 0.0, 0.0], sel_cfg.clone(), false);
    let (stats_sel, _) = renderer
        .render_frame(&mut gpu, &scene_sel, None)
        .expect("render scene with selection outline");
    assert!(stats_sel.selection_outline_enabled);
    let rgba_sel = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let count_orange_outline = |base: &[u8], outlined: &[u8]| -> u32 {
        let mut count = 0u32;
        for (bp, op) in base
            .as_chunks::<4>()
            .0
            .iter()
            .zip(outlined.as_chunks::<4>().0.iter())
        {
            let is_orange = op[0] >= 220 && op[1] >= 110 && op[1] <= 185 && op[2] <= 45;
            let was_orange = bp[0] >= 220 && bp[1] >= 110 && bp[1] <= 185 && bp[2] <= 45;
            if is_orange && !was_orange {
                count += 1;
            }
        }
        count
    };
    let outline_px = count_orange_outline(&rgba_base, &rgba_sel);
    assert!(
        outline_px >= 250,
        "selection silhouette outline must paint crisp orange halo around skinned item 2 & instanced batch 0 (got {outline_px} px)"
    );

    // Unselected static sphere & far-left sky must remain 100% bit-identical to baseline!
    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * w + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    assert_eq!(
        px_at(&rgba_base, sphere_px.0, sphere_px.1),
        px_at(&rgba_sel, sphere_px.0, sphere_px.1),
        "unselected static sphere center must remain bit-identical"
    );
    assert_eq!(
        px_at(&rgba_base, 10, 10),
        px_at(&rgba_sel, 10, 10),
        "far-left sky must remain bit-identical"
    );

    // 3b. Verify FXAA + Selection Outline compose cleanly!
    let scene_fxaa_sel = build_scene([0.0, 0.0, 0.0], sel_cfg.clone(), true);
    let (stats_fxaa_sel, _) = renderer
        .render_frame(&mut gpu, &scene_fxaa_sel, None)
        .expect("render FXAA + selection outline");
    assert!(stats_fxaa_sel.fxaa_enabled && stats_fxaa_sel.selection_outline_enabled);
    let rgba_fxaa_sel = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let fxaa_outline_px = count_orange_outline(&rgba_base, &rgba_fxaa_sel);
    assert!(
        fxaa_outline_px >= 250,
        "FXAA + selection outline must preserve crisp orange silhouette (got {fxaa_outline_px} px)"
    );

    // 4. +100 km camera-relative bit-identity for BOTH GPU picking & selection outline rendering!
    let far_off = [100_000.0, -5_000.0, 100_000.0];
    let scene_far = build_scene(far_off, sel_cfg.clone(), false);
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_far, bent_tip_px.0, bent_tip_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Item { item_index: 2 }),
        "GPU picking of deformed skinned tip must match at +100 km"
    );
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_far, inst5_px.0, inst5_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 5,
        }),
        "GPU picking of instanced cube #5 must match at +100 km"
    );
    renderer
        .render_frame(&mut gpu, &scene_far, None)
        .expect("render +100km selection outline");
    let rgba_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sel, rgba_far,
        "selection outline LDR framebuffer must be 100% bit-identical at +100 km"
    );

    // 5. Live viewport resize() roundtrip (320x180 -> 256x144 -> 320x180)!
    renderer.resize(&mut gpu, 256, 144).expect("resize down");
    let inst5_small_px = project_px(&scene_sel.camera, [3.9, 1.20, 0.2], 256, 144);
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_sel, inst5_small_px.0, inst5_small_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 5,
        }),
        "GPU picking must stay exact after live viewport resize"
    );
    renderer.resize(&mut gpu, w, h).expect("resize back");
    renderer
        .render_frame(&mut gpu, &scene_sel, None)
        .expect("render after resize roundtrip");
    let rgba_resized = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sel, rgba_resized,
        "selection outline must be bit-identical after resize roundtrip"
    );

    // 6. Live device-loss recovery reproduces bit-identical selection outline & exact GPU picking!
    gpu.recreate_device_blocking()
        .expect("device-loss recovery for selection outline");
    renderer
        .render_frame(&mut gpu, &scene_sel, None)
        .expect("render after recovery");
    let rgba_rec = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sel, rgba_rec,
        "selection outline must be bit-identical after live device-loss recovery"
    );
    assert_eq!(
        renderer
            .pick_object_at_pixel(&mut gpu, &scene_sel, bent_tip_px.0, bent_tip_px.1)
            .unwrap(),
        Some(engine_gpu_3d::GpuObjectPick3d::Item { item_index: 2 }),
        "GPU picking must stay exact after live device-loss recovery"
    );

    eprintln!(
        "[gpu_3d_proof] live_gpu_object_id_and_selection_outline_ok: backend={:?} outline_px={outline_px} fxaa_outline_px={fxaa_outline_px} bent_tip_px={bent_tip_px:?} inst5_px={inst5_px:?} 100km_exact=true resize_exact=true recovery_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_pbr_clearcoat_triplanar_and_subsurface_at_100km() {
    let mut gpu = require_gpu(
        "live_3d_pbr_clearcoat_triplanar_and_subsurface_at_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .expect("create Renderer3d for PBR clearcoat/triplanar/subsurface proof");

    let sphere_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "pbr_ext_sphere",
            &generate_uv_sphere(1.05, 32, 24),
        )
        .unwrap();

    // Build a cube whose UVs are ALL collapsed to [0.0, 0.0] (worst-case sheer cliff / procedural mesh!)
    // so ONLY seamless world-space triplanar projection can map textures & bumped normals onto its faces!
    let mut collapsed_uv_box = generate_box([2.2, 2.2, 2.2]);
    for v in &mut collapsed_uv_box.vertices {
        v.uv = [0.0, 0.0];
    }
    let cliff_mesh = renderer
        .upload_mesh(&mut gpu, "triplanar_cliff_box", &collapsed_uv_box)
        .unwrap();

    // High-contrast striped Albedo + strong ridge Normal + varied ORM texture set (64x64)
    let dim = 64u32;
    let mut albedo = Vec::with_capacity(usize::try_from(dim * dim * 4).unwrap());
    let mut normal = Vec::with_capacity(usize::try_from(dim * dim * 4).unwrap());
    let mut orm = Vec::with_capacity(usize::try_from(dim * dim * 4).unwrap());
    for y in 0..dim {
        for x in 0..dim {
            let band = ((x / 16) + (y / 16)) & 1;
            if band == 0 {
                albedo.extend_from_slice(&[235, 190, 80, 255]); // warm ochre rock
                normal.extend_from_slice(&[215, 165, 200, 255]); // tilted normal
                orm.extend_from_slice(&[230, 190, 0, 255]);
            } else {
                albedo.extend_from_slice(&[55, 110, 165, 255]); // slate blue strata
                normal.extend_from_slice(&[45, 95, 200, 255]); // opposing tilted normal
                orm.extend_from_slice(&[210, 130, 0, 255]);
            }
        }
    }
    let tri_tex = renderer
        .upload_pbr_texture_set(
            &mut gpu,
            "triplanar_strata",
            &engine_gpu_3d::PbrTextureSet {
                width: dim,
                height: dim,
                albedo_rgba8: albedo,
                normal_rgba8: normal,
                orm_rgba8: orm,
            },
        )
        .unwrap();

    let count_diff = |a: &[u8], b: &[u8], thresh: u8| -> u32 {
        let mut c = 0u32;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            let d = pa[0]
                .abs_diff(pb[0])
                .max(pa[1].abs_diff(pb[1]))
                .max(pa[2].abs_diff(pb[2]));
            if d >= thresh {
                c += 1;
            }
        }
        c
    };

    // --- PART 1: Physically-Based Clearcoat (glossy lacquer over rough dark-crimson base) ---
    let build_clearcoat_scene =
        |offset: [f64; 3], clearcoat: f32, debug_view: DebugView3d| -> Scene3d {
            let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
            let mat =
                Material3d::pbr([0.08, 0.03, 0.03], 0.0, 0.90).with_clearcoat(clearcoat, 0.12);
            Scene3d {
                camera: Camera3d {
                    position_world: shift([0.0, 0.4, 4.2]),
                    target_world: shift([0.0, 0.0, 0.0]),
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 42.0_f32.to_radians(),
                    near: 0.1,
                    far: 50.0,
                },
                sun: DirectionalLight3d {
                    direction_to_light: [0.25, 0.55, 0.80],
                    color: [1.0, 0.98, 0.95],
                    intensity: 3.4,
                    ..DirectionalLight3d::default()
                },
                sky_horizon: [0.55, 0.72, 0.95],
                sky_zenith: [0.15, 0.35, 0.78],
                ground_ambient: [0.08, 0.09, 0.12],
                debug_view,
                items: vec![DrawItem3d {
                    mesh: sphere_mesh,
                    position_world: shift([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                }],
                ..Scene3d::default()
            }
        };

    renderer
        .render_frame(
            &mut gpu,
            &build_clearcoat_scene([0.0; 3], 0.0, DebugView3d::Lit),
            None,
        )
        .unwrap();
    let rgba_matte = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(
            &mut gpu,
            &build_clearcoat_scene([0.0; 3], 1.0, DebugView3d::Lit),
            None,
        )
        .unwrap();
    let rgba_coat = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Measure peak brightness strictly inside the inscribed disk of the center sphere (excluding sky corners!)
    let mut matte_peak = 0u8;
    let mut coat_peak = 0u8;
    for y in 48..132u32 {
        for x in 118..202u32 {
            let dx = i32::try_from(x).unwrap() - 160;
            let dy = i32::try_from(y).unwrap() - 90;
            if dx * dx + dy * dy > 38 * 38 {
                continue;
            }
            let i = usize::try_from((y * w + x) * 4).unwrap();
            matte_peak = matte_peak
                .max(rgba_matte[i])
                .max(rgba_matte[i + 1])
                .max(rgba_matte[i + 2]);
            coat_peak = coat_peak
                .max(rgba_coat[i])
                .max(rgba_coat[i + 1])
                .max(rgba_coat[i + 2]);
        }
    }
    let coat_peak_gain = coat_peak.saturating_sub(matte_peak);
    assert!(
        coat_peak_gain >= 50,
        "clearcoat must add a bright glossy dielectric specular highlight over rough base (matte_peak={matte_peak}, coat_peak={coat_peak})"
    );

    // Clearcoat must also lift SpecularIbl reflection energy!
    renderer
        .render_frame(
            &mut gpu,
            &build_clearcoat_scene([0.0; 3], 0.0, DebugView3d::SpecularIbl),
            None,
        )
        .unwrap();
    let ibl_matte = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(
            &mut gpu,
            &build_clearcoat_scene([0.0; 3], 1.0, DebugView3d::SpecularIbl),
            None,
        )
        .unwrap();
    let ibl_coat = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let coat_ibl_px = count_diff(&ibl_matte, &ibl_coat, 15);
    assert!(
        coat_ibl_px >= 1_500,
        "clearcoat must visibly boost Split-Sum Specular IBL across sphere (coat_ibl_px={coat_ibl_px})"
    );

    // --- PART 2: World-Space Triplanar Albedo + Whiteout Normal on UV-collapsed cliff box ---
    let build_triplanar_scene =
        |offset: [f64; 3], tri_scale: f32, debug_view: DebugView3d| -> Scene3d {
            let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
            let mat = Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.72)
                .with_textures(tri_tex, 1.0, 1.0, true)
                .with_triplanar(tri_scale, 4.0);
            Scene3d {
                camera: Camera3d {
                    position_world: shift([3.2, 2.6, 3.6]),
                    target_world: shift([0.0, 0.0, 0.0]),
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 44.0_f32.to_radians(),
                    near: 0.1,
                    far: 50.0,
                },
                sun: DirectionalLight3d {
                    direction_to_light: [0.45, 0.75, 0.45],
                    color: [1.0, 0.98, 0.94],
                    intensity: 2.5,
                    ..DirectionalLight3d::default()
                },
                debug_view,
                items: vec![DrawItem3d {
                    mesh: cliff_mesh,
                    position_world: shift([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: mat,
                    casts_shadow: false,
                    skin_joint_base: None,
                }],
                ..Scene3d::default()
            }
        };

    renderer
        .render_frame(
            &mut gpu,
            &build_triplanar_scene([0.0; 3], 0.0, DebugView3d::Lit),
            None,
        )
        .unwrap();
    let rgba_uv_collapsed = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(
            &mut gpu,
            &build_triplanar_scene([0.0; 3], 0.5, DebugView3d::Lit),
            None,
        )
        .unwrap();
    let rgba_tri_lit = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let tri_lit_diff = count_diff(&rgba_uv_collapsed, &rgba_tri_lit, 24);
    assert!(
        tri_lit_diff >= 3_500,
        "triplanar projection must restore crisp strata texture onto UV-collapsed cliff box (tri_lit_diff={tri_lit_diff})"
    );

    // Verify Whiteout Triplanar Normal Blending visibly perturbs WorldNormal across all 3 visible faces!
    renderer
        .render_frame(
            &mut gpu,
            &build_triplanar_scene([0.0; 3], 0.0, DebugView3d::WorldNormal),
            None,
        )
        .unwrap();
    let nrm_uv = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(
            &mut gpu,
            &build_triplanar_scene([0.0; 3], 0.5, DebugView3d::WorldNormal),
            None,
        )
        .unwrap();
    let nrm_tri = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let tri_nrm_diff = count_diff(&nrm_uv, &nrm_tri, 20);
    assert!(
        tri_nrm_diff >= 3_500,
        "Whiteout triplanar normal blending must perturb world normals across UV-collapsed cliff faces (tri_nrm_diff={tri_nrm_diff})"
    );

    // --- PART 3: Warm Backlit Subsurface Scattering (sun BEHIND sphere toward camera!) ---
    let build_sss_scene = |offset: [f64; 3], sss: f32| -> Scene3d {
        let shift = |p: [f64; 3]| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
        let mat = Material3d::pbr([0.90, 0.74, 0.62], 0.0, 0.65).with_subsurface(sss);
        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 0.2, 4.2]),
                target_world: shift([0.0, 0.0, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 42.0_f32.to_radians(),
                near: 0.1,
                far: 50.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.0, 0.15, -1.0],
                color: [1.0, 0.96, 0.88],
                intensity: 3.6,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.06, 0.08, 0.12],
            sky_zenith: [0.02, 0.03, 0.06],
            ground_ambient: [0.03, 0.03, 0.04],
            items: vec![DrawItem3d {
                mesh: sphere_mesh,
                position_world: shift([0.0, 0.0, 0.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: mat,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        }
    };

    renderer
        .render_frame(&mut gpu, &build_sss_scene([0.0; 3], 0.0), None)
        .unwrap();
    let rgba_no_sss = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(&mut gpu, &build_sss_scene([0.0; 3], 1.0), None)
        .unwrap();
    let rgba_sss = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let center_i = usize::try_from(((h / 2) * w + (w / 2)) * 4).unwrap();
    let sss_r_gain = rgba_sss[center_i].saturating_sub(rgba_no_sss[center_i]);
    let sss_b_gain = rgba_sss[center_i + 2].saturating_sub(rgba_no_sss[center_i + 2]);
    let sss_lit_px = count_diff(&rgba_no_sss, &rgba_sss, 20);
    assert!(
        sss_r_gain >= 35 && sss_r_gain > sss_b_gain && sss_lit_px >= 2_500,
        "backlit subsurface scattering must impart warm reddish-amber transmission glow (r_gain={sss_r_gain}, b_gain={sss_b_gain}, sss_lit_px={sss_lit_px})"
    );

    // --- PART 4: Combined +100 km bit-identity & live device-loss recovery! ---
    let far_off = [100_000.0, -5_000.0, 100_000.0];
    let scene_tri_far = build_triplanar_scene(far_off, 0.5, DebugView3d::Lit);
    renderer
        .render_frame(&mut gpu, &scene_tri_far, None)
        .unwrap();
    let rgba_tri_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_tri_lit, rgba_tri_far,
        "world-space triplanar cliff projection must be 100% bit-identical at +100 km"
    );

    let scene_coat_far = build_clearcoat_scene(far_off, 1.0, DebugView3d::Lit);
    renderer
        .render_frame(&mut gpu, &scene_coat_far, None)
        .unwrap();
    let rgba_coat_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_coat, rgba_coat_far,
        "PBR clearcoat rendering must be 100% bit-identical at +100 km"
    );

    let scene_sss_far = build_sss_scene(far_off, 1.0);
    renderer
        .render_frame(&mut gpu, &scene_sss_far, None)
        .unwrap();
    let rgba_sss_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_sss, rgba_sss_far,
        "PBR subsurface scattering must be 100% bit-identical at +100 km"
    );

    gpu.recreate_device_blocking()
        .expect("device-loss recovery for PBR extensions");
    renderer
        .render_frame(
            &mut gpu,
            &build_triplanar_scene([0.0; 3], 0.5, DebugView3d::Lit),
            None,
        )
        .unwrap();
    let rgba_tri_rec = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_tri_lit, rgba_tri_rec,
        "triplanar PBR material must survive live device-loss recovery bit-identically"
    );

    eprintln!(
        "[gpu_3d_proof] live_pbr_extensions_ok: backend={:?} coat_peak={matte_peak}->{coat_peak} coat_ibl_px={coat_ibl_px} tri_lit_px={tri_lit_diff} tri_nrm_px={tri_nrm_diff} sss_rgb_gain=({sss_r_gain},{},{sss_b_gain}) sss_px={sss_lit_px} 100km_exact=true recovery_exact=true",
        gpu.capabilities().backend,
        rgba_sss[center_i + 1].saturating_sub(rgba_no_sss[center_i + 1]),
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_destruction_instanced_debris_budgets_lod_zero_alloc_and_100km() {
    let mut gpu = require_gpu(
        "live_3d_destruction_instanced_debris_budgets_lod_zero_alloc_and_100km",
        &NegotiationPolicy::default(),
    );

    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new for destruction debris proof");

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "debris_floor", &generate_ground_plane(28.0, 28.0))
        .unwrap();
    let lod0_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "debris_chunk_lod0",
            &engine_gpu_3d::generate_fractured_chunk_lod0([0.55, 0.48, 0.52]),
        )
        .unwrap();
    let lod1_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "debris_chunk_lod1",
            &engine_gpu_3d::generate_fractured_chunk_lod1([0.50, 0.44, 0.48]),
        )
        .unwrap();

    let stone_tex = renderer
        .upload_pbr_texture_set(
            &mut gpu,
            "debris_stone",
            &generate_brushed_stone_textures(64),
        )
        .unwrap();
    let metal_tex = renderer
        .upload_pbr_texture_set(
            &mut gpu,
            "debris_metal",
            &generate_riveted_metal_textures(64),
        )
        .unwrap();

    let materials = [
        engine_gpu_3d::DebrisMaterialEntry3d {
            material: Material3d::pbr([0.74, 0.72, 0.69], 0.04, 0.82)
                .with_textures(stone_tex, 1.5, 0.75, true),
            lod0_mesh,
            lod1_mesh,
        },
        engine_gpu_3d::DebrisMaterialEntry3d {
            material: Material3d::pbr([0.66, 0.30, 0.22], 0.02, 0.78)
                .with_textures(stone_tex, 2.0, 0.65, true),
            lod0_mesh,
            lod1_mesh,
        },
        engine_gpu_3d::DebrisMaterialEntry3d {
            material: Material3d::pbr([0.52, 0.36, 0.21], 0.0, 0.72),
            lod0_mesh,
            lod1_mesh,
        },
        engine_gpu_3d::DebrisMaterialEntry3d {
            material: Material3d::pbr([0.46, 0.50, 0.56], 0.85, 0.38)
                .with_textures(metal_tex, 1.5, 0.85, true),
            lod0_mesh,
            lod1_mesh,
        },
    ];

    let build_scene = |world_offset: [f64; 3]| -> Scene3d {
        let shift = |p: [f64; 3]| {
            [
                p[0] + world_offset[0],
                p[1] + world_offset[1],
                p[2] + world_offset[2],
            ]
        };
        let mut floor_mat = Material3d::pbr([0.46, 0.48, 0.52], 0.02, 0.84);
        floor_mat.checker_scale = 18.0;
        Scene3d {
            camera: Camera3d {
                position_world: shift([0.0, 5.4, 14.2]),
                target_world: shift([0.0, 2.1, -2.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 48.0_f32.to_radians(),
                near: 0.15,
                far: 120.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.58, 0.90, 0.40],
                color: [1.0, 0.96, 0.90],
                intensity: 2.9,
                shadow_extent: 10.5,
                shadow_far_extent: 28.0,
                csm_split_distance: 15.0,
                csm_max_distance: 52.0,
                shadow_distance: 28.0,
                shadow_focus_world: shift([0.0, 1.5, -2.0]),
                stabilize_texels: false,
            },
            items: vec![DrawItem3d {
                mesh: floor_mesh,
                position_world: shift([0.0, 0.0, -3.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: floor_mat,
                casts_shadow: false,
                skin_joint_base: None,
            }],
            ..Scene3d::default()
        }
    };

    let count_diff = |a: &[u8], b: &[u8], thresh: u8| -> u32 {
        let mut n = 0u32;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            let d = pa[0]
                .abs_diff(pb[0])
                .max(pa[1].abs_diff(pb[1]))
                .max(pa[2].abs_diff(pb[2]));
            if d >= thresh {
                n = n.saturating_add(1);
            }
        }
        n
    };

    let mut pool = engine_gpu_3d::DebrisBatchPool3d::with_capacity(1_024);
    let scene_origin = build_scene([0.0; 3]);
    let chunks_1024 =
        engine_gpu_3d::generate_reference_collapse_chunks(42, 24, 256, 256, 512, [0.0; 3]);

    // --- PART 1: Strict zero-cost disabled and empty gates (zero GPU allocation, bit-identical) ---
    let (base_stats, _) = renderer
        .render_frame(&mut gpu, &scene_origin, None)
        .unwrap();
    let rgba_baseline = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(!renderer.has_debris_gpu_resources());
    assert_eq!(base_stats.debris_forward_draws, 0);
    assert_eq!(base_stats.debris_shadow_draws, 0);

    let (off_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &engine_gpu_3d::DebrisBudget3d::default(),
        )
        .unwrap();
    let rgba_disabled = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(
        !renderer.has_debris_gpu_resources(),
        "disabled destruction debris must allocate ZERO GPU buffers"
    );
    assert_eq!(off_stats.debris_forward_draws, 0);
    assert_eq!(off_stats.debris_shadow_draws, 0);
    assert_eq!(
        rgba_baseline, rgba_disabled,
        "disabled destruction debris must be 100% bit-identical to baseline"
    );

    let budget_webgpu = engine_gpu_3d::DebrisBudget3d::desktop_webgpu();
    let (empty_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &[],
            &budget_webgpu,
        )
        .unwrap();
    let rgba_empty = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(
        !renderer.has_debris_gpu_resources(),
        "empty active debris slice must allocate ZERO GPU buffers"
    );
    assert_eq!(empty_stats.debris_forward_draws, 0);
    assert_eq!(empty_stats.debris_shadow_draws, 0);
    assert_eq!(
        rgba_baseline, rgba_empty,
        "enabled-but-empty debris must be 100% bit-identical to baseline"
    );

    // --- PART 2: Active 1,024-chunk collapse on Desktop/WebGPU budget (< 50 added draws) ---
    let (webgpu_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &budget_webgpu,
        )
        .unwrap();
    let rgba_collapse = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(renderer.has_debris_gpu_resources());
    let webgpu_total_draws = webgpu_stats.debris_forward_draws + webgpu_stats.debris_shadow_draws;
    assert!(
        webgpu_total_draws > 0 && webgpu_total_draws < 50,
        "Desktop/WebGPU 1,024-chunk collapse must stay strictly under 50 draws (got fwd={} + shd={} = {})",
        webgpu_stats.debris_forward_draws,
        webgpu_stats.debris_shadow_draws,
        webgpu_total_draws
    );
    assert!(
        webgpu_stats.debris_structural_drawn >= 200
            && webgpu_stats.debris_rubble_drawn >= 180
            && webgpu_stats.debris_cosmetic_drawn >= 200,
        "all 3 debris classes must render under Desktop/WebGPU budget: {webgpu_stats:?}"
    );
    assert!(
        webgpu_stats.debris_lod0_drawn > 0 && webgpu_stats.debris_lod1_drawn > 0,
        "both LOD0 and LOD1 debris buckets must be active (lod0={}, lod1={})",
        webgpu_stats.debris_lod0_drawn,
        webgpu_stats.debris_lod1_drawn
    );
    let debris_vis_px = count_diff(&rgba_baseline, &rgba_collapse, 12);
    assert!(
        debris_vis_px >= 4_000,
        "1,024-chunk collapse must visibly cover the viewport (debris_vis_px={debris_vis_px})"
    );

    // Verify debris casts directional CSM shadows onto the floor.
    let mut no_shadow_budget = budget_webgpu;
    no_shadow_budget.shadow_cascade_count = 0;
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &no_shadow_budget,
        )
        .unwrap();
    let rgba_no_shd = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let shadow_diff_px = count_diff(&rgba_no_shd, &rgba_collapse, 10);
    assert!(
        shadow_diff_px >= 400,
        "collapsing structural/rubble chunks must cast visible directional CSM shadows (shadow_diff_px={shadow_diff_px})"
    );

    // --- PART 3: WebGL2 / Compat fallback budget (< 30 draws, cosmetic shed FIRST, structural kept) ---
    let budget_webgl2 = engine_gpu_3d::DebrisBudget3d::webgl2_compat();
    let (webgl2_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &budget_webgl2,
        )
        .unwrap();
    let webgl2_total_draws = webgl2_stats.debris_forward_draws + webgl2_stats.debris_shadow_draws;
    assert!(
        webgl2_total_draws > 0 && webgl2_total_draws < 30,
        "WebGL2 compat 1,024-chunk collapse must stay strictly under 30 draws (got fwd={} + shd={} = {})",
        webgl2_stats.debris_forward_draws,
        webgl2_stats.debris_shadow_draws,
        webgl2_total_draws
    );
    assert!(
        webgl2_stats.debris_cosmetic_dropped > 0,
        "WebGL2 tighter budget must shed CosmeticShard chunks FIRST"
    );
    assert_eq!(
        webgl2_stats.debris_structural_drawn, webgpu_stats.debris_structural_drawn,
        "StructuralPiece chunks must NEVER be sacrificed to cosmetic pressure"
    );

    // --- PART 4: 60-tick steady-state CPU prepare_frame timing & ZERO reallocations ---
    let prebuilt_ticks: Vec<Vec<engine_gpu_3d::DebrisChunkInput3d>> = (0..60u64)
        .map(|t| engine_gpu_3d::generate_reference_collapse_chunks(99, t, 256, 256, 512, [0.0; 3]))
        .collect();
    let vp_origin = scene_origin.camera.view_proj_camera_relative(320.0 / 180.0);
    let frustum_origin = engine_gpu_3d::FrustumPlanes3d::from_view_proj(vp_origin);

    let mut empty_ns_samples = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = std::time::Instant::now();
        let _ = pool.prepare_frame(
            &scene_origin.camera,
            &frustum_origin,
            materials.len(),
            &[],
            &budget_webgpu,
            1,
        );
        empty_ns_samples.push(t0.elapsed().as_nanos());
    }
    let empty_avg_ns: u128 = empty_ns_samples.iter().sum::<u128>() / 60;

    let mut active_ns_samples = Vec::with_capacity(60);
    for tick_chunks in &prebuilt_ticks {
        let t0 = std::time::Instant::now();
        let rep = pool.prepare_frame(
            &scene_origin.camera,
            &frustum_origin,
            materials.len(),
            tick_chunks,
            &budget_webgpu,
            1,
        );
        active_ns_samples.push(t0.elapsed().as_nanos());
        assert_eq!(
            rep.steady_state_reallocations, 0,
            "60-tick steady-state collapse must perform ZERO CPU pool reallocations"
        );
    }
    active_ns_samples.sort_unstable();
    let avg_ns_u64 = u64::try_from(active_ns_samples.iter().sum::<u128>() / 60).unwrap_or(u64::MAX);
    let p95_ns_u64 = u64::try_from(active_ns_samples[56]).unwrap_or(u64::MAX);
    let p99_ns_u64 = u64::try_from(active_ns_samples[59]).unwrap_or(u64::MAX);
    #[allow(clippy::cast_precision_loss)]
    let active_avg_us = (avg_ns_u64 as f64) / 1_000.0;
    #[allow(clippy::cast_precision_loss)]
    let active_p95_us = (p95_ns_u64 as f64) / 1_000.0;
    #[allow(clippy::cast_precision_loss)]
    let active_p99_us = (p99_ns_u64 as f64) / 1_000.0;
    assert_eq!(pool.steady_state_reallocations(), 0);

    // --- PART 5: +100 km camera-relative bit-identity, PieceKey multi-structure permutation
    //     bit-identity, live resize, and device-loss recovery ---
    let mut reversed_auth: Vec<engine_gpu_3d::DebrisChunkInput3d> = chunks_1024
        .iter()
        .copied()
        .filter(|c| c.class != engine_gpu_3d::DebrisClass3d::CosmeticShard)
        .collect();
    reversed_auth.reverse();
    reversed_auth.extend(
        chunks_1024
            .iter()
            .copied()
            .filter(|c| c.class == engine_gpu_3d::DebrisClass3d::CosmeticShard),
    );
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &reversed_auth,
            &budget_webgpu,
        )
        .unwrap();
    let rgba_permuted = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_collapse, rgba_permuted,
        "PieceKey-ordered multi-structure chunks must render 100% bit-identically regardless of submission order"
    );
    assert_eq!(
        pool.steady_state_reallocations(),
        0,
        "multi-structure PieceKey sorting must perform ZERO heap allocations"
    );

    let far_off = [100_000.0, -5_000.0, 100_000.0];
    let scene_far = build_scene(far_off);
    let chunks_far =
        engine_gpu_3d::generate_reference_collapse_chunks(42, 24, 256, 256, 512, far_off);
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_far,
            None,
            &mut pool,
            &materials,
            &chunks_far,
            &budget_webgpu,
        )
        .unwrap();
    let rgba_100km = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_collapse, rgba_100km,
        "instanced destruction debris must be 100% bit-identical at +100 km"
    );

    renderer.resize(&mut gpu, 240, 136).unwrap();
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &budget_webgpu,
        )
        .unwrap();
    renderer.resize(&mut gpu, w, h).unwrap();
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &budget_webgpu,
        )
        .unwrap();
    let rgba_resized = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_collapse, rgba_resized,
        "instanced destruction debris must be 100% bit-identical after resize roundtrip"
    );

    gpu.recreate_device_blocking()
        .expect("device-loss recovery for destruction debris");
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_origin,
            None,
            &mut pool,
            &materials,
            &chunks_1024,
            &budget_webgpu,
        )
        .unwrap();
    let rgba_recovered = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba_collapse, rgba_recovered,
        "instanced destruction debris must survive live device-loss recovery bit-identically"
    );

    eprintln!(
        "[gpu_3d_proof] live_destruction_debris_ok: backend={:?} tier={:?} table={:?} \
         webgpu_draws={} (fwd={} shd={}) webgpu_chunks=(struct={} rubble={} cosm={} lod0={} lod1={}) \
         webgl2_draws={} (fwd={} shd={}) webgl2_chunks=(struct={} rubble={} cosm={} cosm_drop={}) \
         prep_60tick_us=(avg={active_avg_us:.1} p95={active_p95_us:.1} p99={active_p99_us:.1}) \
         empty_avg_ns={empty_avg_ns} steady_reallocs={} vis_px={debris_vis_px} shadow_px={shadow_diff_px} \
         zero_cost_exact=true 100km_exact=true resize_exact=true recovery_exact=true",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
        webgpu_stats.resource_table_mode,
        webgpu_total_draws,
        webgpu_stats.debris_forward_draws,
        webgpu_stats.debris_shadow_draws,
        webgpu_stats.debris_structural_drawn,
        webgpu_stats.debris_rubble_drawn,
        webgpu_stats.debris_cosmetic_drawn,
        webgpu_stats.debris_lod0_drawn,
        webgpu_stats.debris_lod1_drawn,
        webgl2_total_draws,
        webgl2_stats.debris_forward_draws,
        webgl2_stats.debris_shadow_draws,
        webgl2_stats.debris_structural_drawn,
        webgl2_stats.debris_rubble_drawn,
        webgl2_stats.debris_cosmetic_drawn,
        webgl2_stats.debris_cosmetic_dropped,
        pool.steady_state_reallocations(),
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU proofs"
)]
fn live_3d_destruction_chunk3_cues_preset_budgets_and_piece_key_picking() {
    use engine_gpu_3d::{
        Chunk3Input3d, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
        DebrisMaterialEntry3d, DestructionPreset3d, GpuObjectPick3d, PieceKey, PieceState3d,
        SelectionOutline3dSettings, generate_fractured_chunk_lod0, generate_fractured_chunk_lod1,
        generate_reference_collapse_chunks, pick_scene_with_debris_3d,
    };

    let mut gpu = require_gpu(
        "live_3d_destruction_chunk3_cues_preset_budgets_and_piece_key_picking",
        &NegotiationPolicy::default(),
    );
    let w = 320u32;
    let h = 180u32;
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let pillar_mesh_data = generate_box([0.55, 1.8, 0.45]);
    let lod0_mesh_data = generate_fractured_chunk_lod0([1.0, 1.0, 1.0]);
    let lod1_mesh_data = generate_fractured_chunk_lod1([1.0, 1.0, 1.0]);
    let pillar_col = MeshCollider3d::from_mesh(&pillar_mesh_data);
    let lod0_col = MeshCollider3d::from_mesh(&lod0_mesh_data);
    let lod1_col = MeshCollider3d::from_mesh(&lod1_mesh_data);

    let pillar_mesh = renderer
        .upload_mesh(&mut gpu, "pick_pillar", &pillar_mesh_data)
        .unwrap();
    let lod0_mesh = renderer
        .upload_mesh(&mut gpu, "pick_chunk_lod0", &lod0_mesh_data)
        .unwrap();
    let lod1_mesh = renderer
        .upload_mesh(&mut gpu, "pick_chunk_lod1", &lod1_mesh_data)
        .unwrap();

    let materials = [
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.82, 0.80, 0.76], 0.0, 0.75),
            lod0_mesh,
            lod1_mesh,
        },
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.58, 0.50, 0.42], 0.0, 0.85),
            lod0_mesh,
            lod1_mesh,
        },
    ];

    let build_scene = |off: [f64; 3], with_selection: bool| -> Scene3d {
        let mut selection = SelectionOutline3dSettings::default();
        if with_selection {
            selection = SelectionOutline3dSettings::items(vec![0]);
            selection.fill_tint = [0.10, 0.95, 0.20, 0.55];
        }
        Scene3d {
            camera: Camera3d {
                position_world: [off[0], off[1] + 1.6, off[2] + 6.4],
                target_world: [off[0], off[1] + 1.5, off[2]],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.1,
                far: 120.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.35, 0.85, 0.65],
                color: [1.0, 0.98, 0.95],
                intensity: 2.6,
                shadow_focus_world: off,
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            items: vec![DrawItem3d {
                mesh: pillar_mesh,
                position_world: [off[0], off[1] + 1.6, off[2] - 1.8],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.35, 0.40, 0.52], 0.0, 0.8),
                casts_shadow: true,
                skin_joint_base: None,
            }],
            selection,
            ..Scene3d::default()
        }
    };

    let mut pool = DebrisBatchPool3d::with_capacity(512);
    let scene_base = build_scene([0.0, 0.0, 0.0], false);

    // 1. Disabled default budget allocates zero debris GPU resources even during pixel picking.
    let disabled_budget = DebrisBudget3d::default();
    let dummy_chunks = generate_reference_collapse_chunks(7, 10, 8, 8, 16, [0.0, 0.0, 0.0]);
    let center_disabled_pick = renderer
        .pick_object_at_pixel_with_debris(
            &mut gpu,
            &scene_base,
            &mut pool,
            &materials,
            &dummy_chunks,
            &disabled_budget,
            w / 2,
            h / 2,
        )
        .unwrap();
    assert!(
        !renderer.has_debris_gpu_resources(),
        "disabled DebrisBudget3d must allocate zero debris GPU buffers during picking"
    );
    assert_eq!(
        center_disabled_pick,
        Some(GpuObjectPick3d::Item { item_index: 0 })
    );

    // 2. Chunk3Input3d: Gone omission + drawn-only 0.15 m sag & red stress tint cue vs game mode.
    let cue_beam = Chunk3Input3d {
        key: PieceKey::new(0x0001_0000_0000_0010, 3),
        state: PieceState3d::Intact,
        position_world: [0.0, 1.65, 0.4],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_m: [1.1, 0.32, 0.35],
    };
    let gone_piece = Chunk3Input3d {
        key: PieceKey::new(0x0001_0000_0000_0010, 4),
        state: PieceState3d::Gone,
        position_world: [0.0, 1.65, 1.2],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_m: [0.8, 0.8, 0.8],
    };
    let chunks_no_cue: Vec<DebrisChunkInput3d> = [cue_beam, gone_piece]
        .iter()
        .filter_map(|c| c.to_unit_half_extent_debris_chunk(0, 1.0, 1.0, false))
        .collect();
    let chunks_with_cue: Vec<DebrisChunkInput3d> = [cue_beam, gone_piece]
        .iter()
        .filter_map(|c| c.to_unit_half_extent_debris_chunk(0, 1.0, 1.0, true))
        .collect();
    assert_eq!(chunks_no_cue.len(), 1, "PieceState3d::Gone must be omitted");
    assert_eq!(chunks_with_cue.len(), 1);

    let active_budget = DebrisBudget3d::desktop_webgpu();
    let (stats_no_cue, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_base,
            None,
            &mut pool,
            &materials,
            &chunks_no_cue,
            &active_budget,
        )
        .unwrap();
    assert_eq!(stats_no_cue.debris_structural_drawn, 1);
    let rgba_no_cue = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let (stats_with_cue, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_base,
            None,
            &mut pool,
            &materials,
            &chunks_with_cue,
            &active_budget,
        )
        .unwrap();
    assert_eq!(stats_with_cue.debris_structural_drawn, 1);
    let rgba_with_cue = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let sagged_px = scene_base
        .camera
        .project_world_to_screen([0.0, 1.50, 0.4], w, h)
        .unwrap();
    let cue_idx = ((sagged_px[1] as usize) * (w as usize) + (sagged_px[0] as usize)) * 4;
    let px_plain = &rgba_no_cue[cue_idx..cue_idx + 4];
    let px_tinted = &rgba_with_cue[cue_idx..cue_idx + 4];
    assert!(
        px_tinted[0] > px_tinted[1].saturating_add(45)
            && px_plain[1] > px_tinted[1].saturating_add(30),
        "Intact stress=1.0 cue must visibly tint the 3D chunk red: plain={px_plain:?}, tinted={px_tinted:?}"
    );
    let cue_diff_px = rgba_no_cue
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_with_cue.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        cue_diff_px > 200,
        "0.15 m sag + red stress tint must visibly shift/tint pixels, diff_px={cue_diff_px}"
    );

    // 3. DestructionPreset3d active-body caps enforced cleanly on GPU.
    let heavy_chunks = generate_reference_collapse_chunks(99, 18, 120, 120, 180, [0.0, 0.0, 0.0]);
    let mp_weak_budget = DebrisBudget3d::for_preset_3d(DestructionPreset3d::MultiplayerSafe, true);
    let (mp_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_base,
            None,
            &mut pool,
            &materials,
            &heavy_chunks,
            &mp_weak_budget,
        )
        .unwrap();
    assert!(mp_stats.debris_structural_drawn <= 32 && mp_stats.debris_structural_drawn > 0);
    assert!(mp_stats.debris_rubble_drawn <= 32 && mp_stats.debris_rubble_drawn > 0);
    assert!(
        mp_stats.debris_forward_draws + mp_stats.debris_shadow_draws <= 24,
        "MultiplayerSafe weak budget must stay <= 24 draws"
    );

    let cosmetic_budget = DebrisBudget3d::for_preset_3d(DestructionPreset3d::Cosmetic, false);
    let (cosm_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_base,
            None,
            &mut pool,
            &materials,
            &heavy_chunks,
            &cosmetic_budget,
        )
        .unwrap();
    assert_eq!(cosm_stats.debris_structural_drawn, 0);
    assert_eq!(cosm_stats.debris_rubble_drawn, 0);
    assert!(cosm_stats.debris_cosmetic_drawn > 0);

    // 4. GPU Object-ID vs CPU quaternion ray picking -> Option<PieceKey> + selection occlusion + 100 km!
    let struct_key = PieceKey::new(0x0001_0000_0000_0001, 42);
    let rubble_key = PieceKey::new(0x0002_0000_0000_0002, 7);
    let q_tumbled = glam::Quat::from_euler(glam::EulerRot::YXZ, 0.62, -0.45, 0.88).to_array();
    let q_rubble = glam::Quat::from_euler(glam::EulerRot::YXZ, -0.35, 0.22, 0.18).to_array();

    let build_pick_chunks = |off: [f64; 3]| -> Vec<DebrisChunkInput3d> {
        let structural = Chunk3Input3d {
            key: struct_key,
            state: PieceState3d::Falling,
            position_world: [off[0] - 1.65, off[1] + 1.6, off[2] + 0.1],
            rotation: q_tumbled,
            half_m: [0.52, 0.44, 0.48],
        }
        .to_unit_half_extent_debris_chunk(0, 0.0, 0.0, false)
        .unwrap();
        let rubble = Chunk3Input3d {
            key: rubble_key,
            state: PieceState3d::Rubble,
            // Positioned directly in front of DrawItem3d(0) to test foreground debris depth occlusion!
            position_world: [off[0], off[1] + 1.35, off[2] + 0.3],
            rotation: q_rubble,
            half_m: [0.58, 0.46, 0.50],
        }
        .to_unit_half_extent_debris_chunk(1, 0.0, 0.0, false)
        .unwrap();
        let cosmetic = DebrisChunkInput3d {
            key: None,
            class: DebrisClass3d::CosmeticShard,
            material_slot: 0,
            position_world: [off[0] + 1.65, off[1] + 1.55, off[2] + 0.1],
            rotation_quat: q_tumbled,
            scale: [0.48, 0.44, 0.48],
            tint: [0.9, 0.88, 0.84],
            bounding_radius_local: 3.0_f32.sqrt(),
        };
        vec![cosmetic, rubble, structural]
    };

    let collider_lookup = |mh: MeshHandle3d| -> Option<&MeshCollider3d> {
        if mh == pillar_mesh {
            Some(&pillar_col)
        } else if mh == lod0_mesh {
            Some(&lod0_col)
        } else if mh == lod1_mesh {
            Some(&lod1_col)
        } else {
            None
        }
    };

    let scene_sel_origin = build_scene([0.0, 0.0, 0.0], true);
    let pick_chunks_origin = build_pick_chunks([0.0, 0.0, 0.0]);

    // Render full scene with SelectionOutline3dSettings active on background pillar (item 0).
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_sel_origin,
            None,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    let ldr_sel_origin = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Verify foreground rubble center is NOT green-tinted by occluded item 0's fill_tint!
    let rubble_screen = scene_sel_origin
        .camera
        .project_world_to_screen([0.0, 1.35, 0.3], w, h)
        .unwrap();
    let rub_x = rubble_screen[0].floor() as u32;
    let rub_y = rubble_screen[1].floor() as u32;
    let rub_px_i = ((rub_y as usize) * (w as usize) + (rub_x as usize)) * 4;
    let rub_ldr = &ldr_sel_origin[rub_px_i..rub_px_i + 4];
    assert!(
        rub_ldr[0] >= rub_ldr[1],
        "foreground rubble occluding selected item 0 must not receive item 0 green fill_tint: {rub_ldr:?}"
    );

    // Probe 5 screen targets on BOTH GPU Object-ID buffer and CPU quaternion raycast:
    //   1. Tumbled Falling structural chunk -> Some(struct_key)
    //   2. Foreground Rubble chunk occluding Item 0 -> Some(rubble_key)
    //   3. Tumbled CosmeticShard -> debris hit with PieceKey == None
    //   4. Unoccluded top of background Pillar (Item 0) -> Item { item_index: 0 }, PieceKey == None
    //   5. Empty sky corner (4, 4) -> None
    let struct_screen = scene_sel_origin
        .camera
        .project_world_to_screen([-1.65, 1.6, 0.1], w, h)
        .unwrap();
    let cosm_screen = scene_sel_origin
        .camera
        .project_world_to_screen([1.65, 1.55, 0.1], w, h)
        .unwrap();
    let pillar_top_screen = scene_sel_origin
        .camera
        .project_world_to_screen([0.0, 2.95, -1.8], w, h)
        .unwrap();

    for (label, px_u, py_u, expect_debris, expect_key, expect_item0) in [
        (
            "structural_tumbled",
            struct_screen[0].floor() as u32,
            struct_screen[1].floor() as u32,
            true,
            Some(struct_key),
            false,
        ),
        (
            "rubble_occluder",
            rub_x,
            rub_y,
            true,
            Some(rubble_key),
            false,
        ),
        (
            "cosmetic_shard",
            cosm_screen[0].floor() as u32,
            cosm_screen[1].floor() as u32,
            true,
            None,
            false,
        ),
        (
            "background_pillar_top",
            pillar_top_screen[0].floor() as u32,
            pillar_top_screen[1].floor() as u32,
            false,
            None,
            true,
        ),
    ] {
        let gpu_pick = renderer
            .pick_object_at_pixel_with_debris(
                &mut gpu,
                &scene_sel_origin,
                &mut pool,
                &materials,
                &pick_chunks_origin,
                &active_budget,
                px_u,
                py_u,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: expected GPU pick hit at ({px_u}, {py_u})"));
        let ray = scene_sel_origin.camera.screen_pixel_to_ray(
            (px_u as f32) + 0.5,
            (py_u as f32) + 0.5,
            w,
            h,
        );
        let cpu_hit = pick_scene_with_debris_3d(
            &ray,
            &scene_sel_origin,
            Some((&pool, &materials, &pick_chunks_origin)),
            collider_lookup,
            120.0,
        )
        .unwrap_or_else(|| panic!("{label}: expected CPU ray pick hit at ({px_u}, {py_u})"));

        assert_eq!(gpu_pick.is_debris(), expect_debris, "{label} GPU is_debris");
        assert_eq!(
            cpu_hit.target.is_debris(),
            expect_debris,
            "{label} CPU is_debris"
        );
        assert_eq!(
            pool.resolve_gpu_pick(gpu_pick),
            expect_key,
            "{label} GPU PieceKey"
        );
        assert_eq!(
            pool.resolve_cpu_pick(cpu_hit.target),
            expect_key,
            "{label} CPU PieceKey"
        );
        if expect_debris {
            match (gpu_pick, cpu_hit.target) {
                (
                    GpuObjectPick3d::Debris {
                        bucket_index: gb,
                        admitted_index: ga,
                    },
                    PickTarget3d::Debris {
                        bucket_index: cb,
                        admitted_index: ca,
                    },
                ) => {
                    assert_eq!((gb, ga), (cb, ca), "{label} exact bucket & admitted index");
                }
                other => panic!("{label}: expected Debris variants, got {other:?}"),
            }
        } else if expect_item0 {
            assert_eq!(gpu_pick, GpuObjectPick3d::Item { item_index: 0 });
            assert_eq!(cpu_hit.target, PickTarget3d::Item { item_index: 0 });
        }
    }

    // Empty sky corner returns None on both GPU and CPU.
    let sky_gpu = renderer
        .pick_object_at_pixel_with_debris(
            &mut gpu,
            &scene_sel_origin,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
            4,
            4,
        )
        .unwrap();
    let sky_ray = scene_sel_origin.camera.screen_pixel_to_ray(4.5, 4.5, w, h);
    let sky_cpu = pick_scene_with_debris_3d(
        &sky_ray,
        &scene_sel_origin,
        Some((&pool, &materials, &pick_chunks_origin)),
        collider_lookup,
        120.0,
    );
    assert_eq!(sky_gpu, None);
    assert_eq!(sky_cpu, None);

    // +100 km camera-relative invariance for BOTH full Object-ID texture AND rendered LDR frame!
    let id_tex_origin = renderer
        .render_object_id_buffer_with_debris(
            &mut gpu,
            &scene_sel_origin,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    let id_bytes_origin = gpu.readback_rgba8(id_tex_origin).unwrap();

    let far_off = [100_000.0, -5_000.0, 100_000.0];
    let scene_sel_far = build_scene(far_off, true);
    let pick_chunks_far = build_pick_chunks(far_off);
    let id_tex_far = renderer
        .render_object_id_buffer_with_debris(
            &mut gpu,
            &scene_sel_far,
            &mut pool,
            &materials,
            &pick_chunks_far,
            &active_budget,
        )
        .unwrap();
    let id_bytes_far = gpu.readback_rgba8(id_tex_far).unwrap();
    let max_id_diff = id_bytes_origin
        .iter()
        .zip(id_bytes_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_id_diff, 0,
        "GPU Object-ID buffer with 3D debris must be 100% bit-identical at +100 km (max_diff={max_id_diff})!"
    );

    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_sel_far,
            None,
            &mut pool,
            &materials,
            &pick_chunks_far,
            &active_budget,
        )
        .unwrap();
    let ldr_sel_far = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let max_ldr_diff = ldr_sel_origin
        .iter()
        .zip(ldr_sel_far.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_ldr_diff, 0,
        "Selection-outlined 3D debris scene must render 100% bit-identically at +100 km (max_diff={max_ldr_diff})!"
    );

    // 5. Studio selection by individual PieceKey, by whole structure, and by single instance.
    let id_px = |bytes: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y as usize) * (w as usize) + (x as usize)) * 4;
        [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    };
    let sx = struct_screen[0].floor() as u32;
    let sy = struct_screen[1].floor() as u32;
    let cx = cosm_screen[0].floor() as u32;
    let cy = cosm_screen[1].floor() as u32;

    let mut scene_pk = build_scene([0.0, 0.0, 0.0], false);
    scene_pk.selection = SelectionOutline3dSettings::piece_keys(vec![struct_key]);
    let tex_pk = renderer
        .render_object_id_buffer_with_debris(
            &mut gpu,
            &scene_pk,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    let bytes_pk = gpu.readback_rgba8(tex_pk).unwrap();
    let (pk_struct, pk_rubble, pk_cosm) = (
        id_px(&bytes_pk, sx, sy),
        id_px(&bytes_pk, rub_x, rub_y),
        id_px(&bytes_pk, cx, cy),
    );
    assert!(
        pk_struct[0] >= 192 && pk_struct[3] == 255,
        "selected PieceKey chunk must encode selected debris ID: {pk_struct:?}"
    );
    assert!(
        pk_rubble[0] >= 192 && pk_rubble[3] == 128,
        "unselected rubble PieceKey must stay unselected: {pk_rubble:?}"
    );
    assert!(
        pk_cosm[0] >= 192 && pk_cosm[3] == 128,
        "cosmetic shard (no PieceKey) must never be selected: {pk_cosm:?}"
    );

    let mut scene_st = build_scene([0.0, 0.0, 0.0], false);
    scene_st.selection = SelectionOutline3dSettings::structures(vec![rubble_key.structure]);
    let tex_st = renderer
        .render_object_id_buffer_with_debris(
            &mut gpu,
            &scene_st,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    let bytes_st = gpu.readback_rgba8(tex_st).unwrap();
    assert_eq!(id_px(&bytes_st, rub_x, rub_y)[3], 255);
    assert_eq!(id_px(&bytes_st, sx, sy)[3], 128);

    // The rendered outline highlights only the selected chunk: its centre changes, rubble stays exact.
    let scene_none = build_scene([0.0, 0.0, 0.0], false);
    renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_none,
            None,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    let ldr_none = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let (stats_pk, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene_pk,
            None,
            &mut pool,
            &materials,
            &pick_chunks_origin,
            &active_budget,
        )
        .unwrap();
    assert!(stats_pk.selection_outline_enabled);
    let ldr_pk = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_ne!(
        id_px(&ldr_none, sx, sy),
        id_px(&ldr_pk, sx, sy),
        "selected PieceKey chunk must receive the Studio fill tint"
    );
    assert_eq!(
        id_px(&ldr_none, rub_x, rub_y),
        id_px(&ldr_pk, rub_x, rub_y),
        "unselected rubble centre must stay bit-identical"
    );
    let pk_outline_px = ldr_none
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ldr_pk.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        pk_outline_px > 40,
        "PieceKey selection must draw a visible outline, diff_px={pk_outline_px}"
    );

    // Single-instance selection inside an InstancedBatch3d leaves sibling instances unselected.
    let mut scene_inst = build_scene([0.0, 0.0, 0.0], false);
    scene_inst.items.clear();
    scene_inst.instanced_batches = vec![InstancedBatch3d {
        mesh: pillar_mesh,
        material: Material3d::pbr([0.4, 0.5, 0.6], 0.0, 0.8),
        casts_shadow: false,
        instances: vec![
            MeshInstance3d {
                position_world: [-1.4, 1.5, -1.0],
                ..MeshInstance3d::default()
            },
            MeshInstance3d {
                position_world: [1.4, 1.5, -1.0],
                ..MeshInstance3d::default()
            },
        ],
    }];
    scene_inst.selection = SelectionOutline3dSettings::instances(vec![(0, 1)]);
    let tex_inst = renderer
        .render_object_id_buffer(&mut gpu, &scene_inst)
        .unwrap();
    let bytes_inst = gpu.readback_rgba8(tex_inst).unwrap();
    let i0 = scene_inst
        .camera
        .project_world_to_screen([-1.4, 1.5, -1.0], w, h)
        .unwrap();
    let i1 = scene_inst
        .camera
        .project_world_to_screen([1.4, 1.5, -1.0], w, h)
        .unwrap();
    let px_i0 = id_px(&bytes_inst, i0[0].floor() as u32, i0[1].floor() as u32);
    let px_i1 = id_px(&bytes_inst, i1[0].floor() as u32, i1[1].floor() as u32);
    assert_eq!(
        engine_gpu_3d::decode_object_id_rgba8(px_i1),
        Some(GpuObjectPick3d::Instance {
            batch_index: 0,
            instance_index: 1
        })
    );
    assert_eq!(px_i1[3], 255, "selected instance must be marked selected");
    assert_eq!(px_i0[3], 128, "sibling instance must stay unselected");

    eprintln!(
        "[gpu_3d_proof] live_debris_piece_key_picking_ok: backend={:?} tier={:?} cue_diff_px={cue_diff_px} \
         mp_weak=(struct={} rubble={} draws={}) cosm_only_drawn={} gpu_cpu_piece_key_parity=true 100km_id_exact=true \
         piece_key_outline_px={pk_outline_px} structure_and_instance_selection=true",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
        mp_stats.debris_structural_drawn,
        mp_stats.debris_rubble_drawn,
        mp_stats.debris_forward_draws + mp_stats.debris_shadow_draws,
        cosm_stats.debris_cosmetic_drawn,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D GPU proofs"
)]
fn live_3d_cosmetic_destruction_fx_shards_dust_sparks_scorch_reset_and_100km() {
    use engine_gpu_3d::{
        BillboardBatch3d, CosmeticFxBudget3d, CosmeticFxPool3d, DamageKind3d, DebrisBatchPool3d,
        DebrisBudget3d, DebrisChunkInput3d, DebrisMaterialEntry3d, DecalBatch3d,
        DestructionPreset3d, FxEventContext3d, FxJournalEvent3d, MaterialPreset3d,
        generate_fractured_chunk_lod0, generate_fractured_chunk_lod1,
    };

    let mut gpu = require_gpu(
        "live_3d_cosmetic_destruction_fx_shards_dust_sparks_scorch_reset_and_100km",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (320u32, 180u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let floor = renderer
        .upload_mesh(&mut gpu, "fx_floor", &generate_ground_plane(24.0, 4.0))
        .unwrap();
    let wall = renderer
        .upload_mesh(&mut gpu, "fx_wall", &generate_box([1.6, 1.2, 0.25]))
        .unwrap();
    let lod0 = renderer
        .upload_mesh(
            &mut gpu,
            "fx_lod0",
            &generate_fractured_chunk_lod0([1.0, 1.0, 1.0]),
        )
        .unwrap();
    let lod1 = renderer
        .upload_mesh(
            &mut gpu,
            "fx_lod1",
            &generate_fractured_chunk_lod1([1.0, 1.0, 1.0]),
        )
        .unwrap();
    let materials = [
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.78, 0.76, 0.72], 0.0, 0.85),
            lod0_mesh: lod0,
            lod1_mesh: lod1,
        },
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.62, 0.64, 0.68], 0.9, 0.35),
            lod0_mesh: lod0,
            lod1_mesh: lod1,
        },
    ];
    let budget = DebrisBudget3d::for_preset_3d(DestructionPreset3d::Cosmetic, false);
    let wall_structure: u64 = 0x0001_0000_0000_0042;
    let rail_structure: u64 = 0x0002_0000_0000_0007;

    let script = |origin: [f64; 3]| -> Vec<(FxJournalEvent3d, FxEventContext3d)> {
        vec![
            (
                FxJournalEvent3d::Damage {
                    tick: 1,
                    structure: wall_structure,
                    piece: 4,
                    kind: DamageKind3d::Explosive,
                    amount: 900.0,
                    position: [0.0, 1.2, 0.25],
                    direction: [0.0, 0.0, -1.0],
                    source: 7,
                },
                FxEventContext3d {
                    origin_world: origin,
                    material: MaterialPreset3d::Concrete,
                    material_slot: 0,
                    anchor_local: None,
                },
            ),
            (
                FxJournalEvent3d::Damage {
                    tick: 2,
                    structure: rail_structure,
                    piece: 1,
                    kind: DamageKind3d::Bullet,
                    amount: 40.0,
                    position: [1.2, 0.9, 0.3],
                    direction: [-0.3, 0.0, -1.0],
                    source: 8,
                },
                FxEventContext3d {
                    origin_world: origin,
                    material: MaterialPreset3d::Metal,
                    material_slot: 1,
                    anchor_local: None,
                },
            ),
        ]
    };

    let build = |off: [f64; 3], pool: &CosmeticFxPool3d| -> (Scene3d, Vec<DebrisChunkInput3d>) {
        let p = |l: [f64; 3]| [off[0] + l[0], off[1] + l[1], off[2] + l[2]];
        let mut billboards = BillboardBatch3d::default();
        let mut decals = DecalBatch3d::default();
        let mut chunks = Vec::new();
        pool.emit_billboards(&mut billboards);
        pool.emit_decals(&mut decals);
        pool.emit_debris_chunks(&mut chunks);
        let scene = Scene3d {
            camera: Camera3d {
                position_world: p([0.0, 1.6, 5.5]),
                target_world: p([0.0, 1.1, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 50.0_f32.to_radians(),
                near: 0.1,
                far: 80.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.4, 0.85, 0.5],
                intensity: 2.6,
                shadow_focus_world: p([0.0, 1.0, 0.0]),
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            items: vec![
                DrawItem3d {
                    mesh: floor,
                    position_world: p([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.45, 0.47, 0.5], 0.0, 0.9),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: wall,
                    position_world: p([0.0, 1.2, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.72, 0.70, 0.66], 0.0, 0.85),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            billboards,
            decals,
            ..Scene3d::default()
        };
        (scene, chunks)
    };

    let mut debris_pool = DebrisBatchPool3d::with_capacity(512);
    let mut frame = |renderer: &mut Renderer3d,
                     gpu: &mut GpuDevice,
                     scene: &Scene3d,
                     chunks: &[DebrisChunkInput3d]| {
        let (stats, _) = renderer
            .render_frame_with_debris(
                gpu,
                scene,
                None,
                &mut debris_pool,
                &materials,
                chunks,
                &budget,
            )
            .unwrap();
        (
            stats,
            gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap(),
        )
    };

    // 1. Baseline: no effects at all.
    let empty = CosmeticFxPool3d::default();
    let (base_scene, _) = build([0.0; 3], &empty);
    let (_, base_rgba) = frame(&mut renderer, &mut gpu, &base_scene, &[]);

    // 2. Disabled pool ignores the same events: zero cost, bit-identical frame.
    let mut disabled = CosmeticFxPool3d::default();
    for (ev, ctx) in script([0.0; 3]) {
        let _ = disabled.ingest(&ev, &ctx);
    }
    disabled.step_tick();
    let (dis_scene, dis_chunks) = build([0.0; 3], &disabled);
    assert!(dis_chunks.is_empty());
    let (dis_stats, dis_rgba) = frame(&mut renderer, &mut gpu, &dis_scene, &dis_chunks);
    assert_eq!(disabled.reserved_bytes(), 0);
    assert!(!renderer.has_debris_gpu_resources());
    assert_eq!(dis_stats.decals_drawn, 0);
    assert_eq!(dis_stats.billboard_quads_drawn, 0);
    assert_eq!(
        dis_rgba, base_rgba,
        "disabled cosmetic FX must not change one pixel"
    );

    // 3. Enabled pool: shards, dust, sparks and a scorch mark all reach the existing passes.
    let run = |origin: [f64; 3]| {
        let mut pool = CosmeticFxPool3d::new(CosmeticFxBudget3d::desktop_webgpu());
        for (ev, ctx) in script(origin) {
            let _ = pool.ingest(&ev, &ctx);
        }
        for _ in 0..8 {
            pool.step_tick();
        }
        pool
    };
    let pool = run([0.0; 3]);
    let [shards, dust, sparks, scorch] = pool.live_counts();
    assert!(shards > 0 && dust > 0 && sparks > 0 && scorch == 1);
    let (fx_scene, fx_chunks) = build([0.0; 3], &pool);
    let (fx_stats, fx_rgba) = frame(&mut renderer, &mut gpu, &fx_scene, &fx_chunks);
    assert!(fx_stats.debris_cosmetic_drawn > 0);
    assert_eq!(fx_stats.debris_structural_drawn, 0);
    assert!(fx_stats.billboard_quads_drawn > 0);
    assert_eq!(fx_stats.decals_drawn, 1);
    let fx_px = base_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(fx_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0])
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]))
                > 6
        })
        .count();
    assert!(
        fx_px > 300,
        "cosmetic FX must visibly change the frame, fx_px={fx_px}"
    );

    // 4. +100 km: same events at a shifted origin render bit-identically.
    let far = [100_000.0, -5_000.0, 100_000.0];
    let far_pool = run(far);
    assert_eq!(far_pool.state_digest_u64(), pool.state_digest_u64());
    let (far_scene, far_chunks) = build(far, &far_pool);
    let (_, far_rgba) = frame(&mut renderer, &mut gpu, &far_scene, &far_chunks);
    let max_far = fx_rgba
        .iter()
        .zip(far_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(max_far, 0, "cosmetic FX must be bit-identical at +100 km");

    // 5. Reset clears its structure; after both resets the frame is back to the baseline.
    let mut reset_pool = run([0.0; 3]);
    for s in [wall_structure, rail_structure] {
        let rep = reset_pool.ingest(
            &FxJournalEvent3d::Reset {
                tick: 20,
                structure: s,
            },
            &script([0.0; 3])[0].1,
        );
        assert!(rep.reset_removed > 0);
    }
    assert_eq!(reset_pool.live_counts(), [0, 0, 0, 0]);
    let (reset_scene, reset_chunks) = build([0.0; 3], &reset_pool);
    let (_, reset_rgba) = frame(&mut renderer, &mut gpu, &reset_scene, &reset_chunks);
    assert_eq!(
        reset_rgba, base_rgba,
        "reset must remove every cosmetic effect"
    );

    eprintln!(
        "[gpu_3d_proof] live_cosmetic_fx_ok: backend={:?} tier={:?} shards={shards} dust={dust} sparks={sparks} \
         scorch={scorch} drawn=(cosm={} bb={} decals={}) fx_px={fx_px} zero_cost_exact=true 100km_exact=true reset_exact=true",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
        fx_stats.debris_cosmetic_drawn,
        fx_stats.billboard_quads_drawn,
        fx_stats.decals_drawn,
    );
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_upload_pbr_texture_set_error_paths_roll_back_slots_and_leak_zero_textures() {
    let mut gpu = require_gpu(
        "live_3d_upload_pbr_texture_set_error_paths_roll_back_slots_and_leak_zero_textures",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            msaa_samples: 1,
            enable_ssao: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    // 1. Malformed byte slices (both NPOT and POT) in `upload_pbr_texture_set` must return Err
    // and destroy temporary GPU textures!
    let bad_npot = engine_gpu_3d::PbrTextureSet {
        width: 3,
        height: 3,
        albedo_rgba8: vec![255; 4], // expected 36 bytes
        normal_rgba8: vec![128; 36],
        orm_rgba8: vec![255; 36],
    };
    assert!(
        renderer
            .upload_pbr_texture_set(&mut gpu, "bad_npot", &bad_npot)
            .is_err()
    );
    let bad_pot = engine_gpu_3d::PbrTextureSet {
        width: 4,
        height: 4,
        albedo_rgba8: vec![255; 4], // expected 64 bytes
        normal_rgba8: vec![128; 64],
        orm_rgba8: vec![255; 64],
    };
    assert!(
        renderer
            .upload_pbr_texture_set(&mut gpu, "bad_pot", &bad_pot)
            .is_err()
    );

    // 2. Renderer3d::new reserves 1 default PBR set (3 of 31 user slots), so 9 more 3-texture sets
    // reach 30 of 31 slots (1 slot left); the next set inserts `albedo_tex` into slot 31, fails on
    // `normal_tex`, and must roll back `albedo_slot` without leaking any textures!
    let ok_set = engine_gpu_3d::PbrTextureSet {
        width: 2,
        height: 2,
        albedo_rgba8: vec![200; 16],
        normal_rgba8: vec![128; 16],
        orm_rgba8: vec![255; 16],
    };
    for i in 0..9 {
        renderer
            .upload_pbr_texture_set(&mut gpu, &format!("pbr_{i}"), &ok_set)
            .unwrap();
    }
    assert!(
        renderer
            .upload_pbr_texture_set(&mut gpu, "pbr_overflow", &ok_set)
            .is_err(),
        "10th user PBR set (33 user slots > 31 capacity) must return PoolExhausted"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(
        leaked.textures, 0,
        "failed PBR upload leaked textures: {leaked:?}"
    );
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D SSAO skin_joint_base proof"
)]
fn live_3d_ssao_prepass_honors_nonzero_skin_joint_base() {
    let mut gpu = require_gpu(
        "live_3d_ssao_prepass_honors_nonzero_skin_joint_base",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (128u32, 96u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            msaa_samples: 1,
            enable_shadows: false,
            enable_ssao: true,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let floor = renderer
        .upload_mesh(
            &mut gpu,
            "ssao_skin_floor",
            &generate_ground_plane(10.0, 1.0),
        )
        .unwrap();
    let mut box_data = generate_box([0.7, 0.7, 0.7]);
    for v in &mut box_data.vertices {
        v.joints_packed = 0; // local joint 0 within skin_joint_base
        v.weights = [255, 0, 0, 0];
    }
    let skinned_box = renderer
        .upload_mesh(&mut gpu, "ssao_skinned_box", &box_data)
        .unwrap();

    let render_with_base = |renderer: &mut Renderer3d, gpu: &mut GpuDevice, base: u32| -> Vec<u8> {
        let mut skin_palette = SkinPalette3d::default();
        if base > 0 {
            // Poison slot 0 with a +50m translation while keeping `skin_palette.joints[base]`
            // at Identity so any pass ignoring `skin_joint_base` blasts the mesh out of frame!
            skin_palette.joints[0] =
                glam::Mat4::from_translation(glam::Vec3::new(0.0, 50.0, 0.0)).to_cols_array_2d();
        }
        let scene = Scene3d {
            camera: Camera3d {
                position_world: [0.0, 1.8, 3.2],
                target_world: [0.0, 0.35, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 50.0_f32.to_radians(),
                near: 0.1,
                far: 40.0,
            },
            debug_view: DebugView3d::Ssao,
            ssao_radius: 1.1,
            ssao_intensity: 1.5,
            skin_palette,
            items: vec![
                DrawItem3d {
                    mesh: floor,
                    position_world: [0.0, 0.0, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.8),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: skinned_box,
                    position_world: [0.0, 0.7, 0.0],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.8),
                    casts_shadow: false,
                    skin_joint_base: Some(base),
                },
            ],
            ..Scene3d::default()
        };
        let _ = renderer.render_frame(gpu, &scene, None).unwrap();
        gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap()
    };

    let ssao_base0 = render_with_base(&mut renderer, &mut gpu, 0);
    let ssao_base4 = render_with_base(&mut renderer, &mut gpu, 4);
    assert_eq!(
        ssao_base0, ssao_base4,
        "SSAO prepass must honor nonzero skin_joint_base identically to Forward+ pass"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_gpu_emissive_texture_maps_glb_roundtrip_bloom_triplanar_and_recovery() {
    use engine_gpu_3d::{
        EmissiveTextureMap3d, GlbImageRgba8, encode_glb_with_pbr_and_emissive_textures,
        generate_brushed_stone_textures, parse_glb,
    };

    const W: u32 = 96;
    const H: u32 = 64;

    // Build an 8x8 emissive PNG map whose left half (x < 4) is pitch black [0, 0, 0, 255]
    // and right half (x >= 4) is bright fiery neon orange [255, 84, 16, 255].
    let mut em_rgba = vec![0u8; 8 * 8 * 4];
    for y in 0..8usize {
        for x in 0..8usize {
            let i = (y * 8 + x) * 4;
            if x >= 4 {
                em_rgba[i..i + 4].copy_from_slice(&[255, 84, 16, 255]);
            } else {
                em_rgba[i..i + 4].copy_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
    let em_img = GlbImageRgba8 {
        name: "emissive".to_owned(),
        width: 8,
        height: 8,
        rgba8: em_rgba.clone(),
    };
    let box_mesh = generate_box([0.75, 0.70, 0.15]);
    let authored_mat = Material3d::pbr([0.08, 0.08, 0.10], 0.1, 0.7).with_emissive([2.8, 2.8, 2.8]);

    // 1. Round-trip BOTH PBR + emissiveTexture AND standalone emissiveTexture through `.glb`!
    let pbr_set = generate_brushed_stone_textures(16);
    let glb_pbr_emi = encode_glb_with_pbr_and_emissive_textures(
        "emissive_panel",
        &box_mesh,
        &authored_mat,
        Some(&pbr_set),
        Some(&em_img),
        None,
        None,
    );
    let parsed_pbr_emi = parse_glb(&glb_pbr_emi).unwrap();
    let glb_only_emi = encode_glb_with_pbr_and_emissive_textures(
        "emissive_beacon",
        &box_mesh,
        &Material3d::pbr([0.05, 0.05, 0.05], 0.0, 0.8).with_emissive([0.4, 2.4, 2.8]),
        None,
        Some(&em_img),
        None,
        None,
    );
    let parsed_only_emi = parse_glb(&glb_only_emi).unwrap();
    assert!(parsed_only_emi.build_pbr_texture_set(0).is_none());
    assert!(parsed_only_emi.build_emissive_image(0).is_some());

    let mut gpu = require_gpu(
        "live_3d_gpu_emissive_texture_maps_glb_roundtrip_bloom_triplanar_and_recovery",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: W,
            height: H,
            msaa_samples: 1,
            enable_ssao: false,
            enable_bloom: true,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    // Malformed emissive byte length must fail cleanly with 0 slot/texture leaks.
    assert!(
        renderer
            .upload_emissive_texture_set(
                &mut gpu,
                "bad_emissive",
                EmissiveTextureMap3d {
                    width: 4,
                    height: 4,
                    rgba8: &[255; 8],
                },
            )
            .is_err()
    );

    let panel_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "glb_emissive_panel",
            &parsed_pbr_emi.primitives[0].mesh,
        )
        .unwrap();
    let panel_tex = renderer
        .upload_glb_primitive_textures(&mut gpu, "panel_tex", &parsed_pbr_emi, 0)
        .unwrap()
        .expect("PBR + emissive texture set uploaded");
    let beacon_tex = renderer
        .upload_glb_primitive_textures(&mut gpu, "beacon_tex", &parsed_only_emi, 0)
        .unwrap()
        .expect("standalone emissive texture set uploaded");

    let build_dark_emissive_scene = |offset: [f64; 3], triplanar_scale: f32| -> Scene3d {
        let mut mat_left_panel = parsed_pbr_emi.primitives[0]
            .material
            .with_textures(panel_tex, 1.0, 0.5, true);
        let mut mat_right_beacon = parsed_only_emi.primitives[0]
            .material
            .with_textures(beacon_tex, 1.0, 0.0, false);
        if triplanar_scale > 0.0 {
            mat_left_panel = mat_left_panel.with_triplanar(triplanar_scale, 4.0);
            mat_right_beacon = mat_right_beacon.with_triplanar(triplanar_scale, 4.0);
        }
        Scene3d {
            camera: Camera3d {
                position_world: [offset[0], offset[1], offset[2] + 3.6],
                target_world: offset,
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.1,
                far: 40.0,
            },
            sun: DirectionalLight3d {
                intensity: 0.0,
                shadow_focus_world: offset,
                ..DirectionalLight3d::default()
            },
            sky_horizon: [0.0, 0.0, 0.0],
            sky_zenith: [0.0, 0.0, 0.0],
            ground_ambient: [0.0, 0.0, 0.0],
            bloom_threshold: 0.65,
            bloom_intensity: 0.55,
            items: vec![
                DrawItem3d {
                    mesh: panel_mesh,
                    position_world: [offset[0] - 1.05, offset[1], offset[2]],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: mat_left_panel,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: panel_mesh,
                    position_world: [offset[0] + 1.05, offset[1], offset[2]],
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: mat_right_beacon,
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    // 1. First render with `bloom_intensity = 0.0` so the unlit left half is uncontaminated by
    //    half-res horizontal bloom bleed from the 2.8x HDR right half:
    let mut no_bloom_scene = build_dark_emissive_scene([0.0; 3], 0.0);
    no_bloom_scene.bloom_intensity = 0.0;
    let _ = renderer
        .render_frame(&mut gpu, &no_bloom_scene, None)
        .unwrap();
    let no_bloom_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let cam_check = no_bloom_scene.camera;
    let px_of = |wx: f64, wy: f64| -> (u32, u32) {
        let [sx, sy, _] = cam_check
            .project_world_to_screen([wx, wy, 0.15], W, H)
            .unwrap();
        (
            (sx.floor() as u32).min(W - 1),
            (sy.floor() as u32).min(H - 1),
        )
    };
    let (dl_x, dl_y) = px_of(-1.45, 0.0);
    let (ol_x, ol_y) = px_of(-0.65, 0.0);
    let (dr_x, dr_y) = px_of(0.65, 0.0);
    let (or_x, or_y) = px_of(1.45, 0.0);
    let dark_half_clean = rgb_at(&no_bloom_rgba, W, dl_x, dl_y);
    let orange_half_clean = rgb_at(&no_bloom_rgba, W, ol_x, ol_y);
    let beacon_dark_clean = rgb_at(&no_bloom_rgba, W, dr_x, dr_y);
    let beacon_lit_clean = rgb_at(&no_bloom_rgba, W, or_x, or_y);
    assert!(
        dark_half_clean[0] < 20 && dark_half_clean[1] < 20 && dark_half_clean[2] < 24,
        "expected unlit dark left half of emissive panel (bloom off), got {dark_half_clean:?}"
    );
    assert!(
        orange_half_clean[0] > 210
            && orange_half_clean[0] > orange_half_clean[1]
            && orange_half_clean[1] > orange_half_clean[2].saturating_mul(4),
        "expected bright HDR orange right half on PBR+emissive panel, got {orange_half_clean:?}"
    );
    assert!(
        beacon_dark_clean[0] < 20 && beacon_dark_clean[1] < 20,
        "expected dark left half on standalone emissive beacon (bloom off), got {beacon_dark_clean:?}"
    );
    assert!(
        beacon_lit_clean[0] > 120 && beacon_lit_clean[1] > 120,
        "expected bright emissive right half on standalone emissive beacon, got {beacon_lit_clean:?}"
    );

    // 2. Now render with `bloom_intensity = 0.55` to prove HDR emissive texels feed HDR Bloom!
    let _ = renderer
        .render_frame(&mut gpu, &build_dark_emissive_scene([0.0; 3], 0.0), None)
        .unwrap();
    let origin_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // HDR Bloom halo outside top silhouette (`wy = 0.86 > 0.70` panel top) above glowing vs dark half:
    let (glow_sky_x, glow_sky_y) = px_of(-0.65, 0.86);
    let (dark_sky_x, dark_sky_y) = px_of(-1.55, 0.86);
    let sky_above_glow = rgb_at(&origin_rgba, W, glow_sky_x, glow_sky_y);
    let sky_above_dark = rgb_at(&origin_rgba, W, dark_sky_x, dark_sky_y);
    assert!(
        sky_above_glow[0] > sky_above_dark[0],
        "HDR emissive map must feed bloom halo above glowing half: glow={sky_above_glow:?} vs dark={sky_above_dark:?}"
    );

    // `+100 km` camera-relative f64 invariance (both UV and world-locked triplanar emissive!):
    let shift = [100_000.0, -5_000.0, 100_000.0];
    let _ = renderer
        .render_frame(&mut gpu, &build_dark_emissive_scene(shift, 0.0), None)
        .unwrap();
    let shifted_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, shifted_rgba,
        "GPU emissive texture map shading + bloom must be bit-identical at +100 km"
    );

    let _ = renderer
        .render_frame(&mut gpu, &build_dark_emissive_scene([0.0; 3], 0.5), None)
        .unwrap();
    let tri_origin = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_dark_emissive_scene(shift, 0.5), None)
        .unwrap();
    let tri_shifted = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        tri_origin, tri_shifted,
        "triplanar GPU emissive texture projection must be bit-identical at +100 km"
    );

    // Live device-loss recovery (`recreate_device_blocking`) must preserve emissive mip chains & slots!
    gpu.recreate_device_blocking().unwrap();
    let _ = renderer
        .render_frame(&mut gpu, &build_dark_emissive_scene([0.0; 3], 0.0), None)
        .unwrap();
    let recovered_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        origin_rgba, recovered_rgba,
        "GPU emissive texture sets must survive device-loss recovery bit-identically"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_mirrored_negative_scale_frontface_cw_normal_maps_shadows_picking_and_transforms() {
    use engine_gpu_3d::{
        GlbSceneMeshInput, GlbSceneNodeInput, GpuObjectPick3d, InstancedBatch3d, MeshCollider3d,
        MeshData3d, MeshInstance3d, PickTarget3d, PointLight3d, SpotLight3d, Transform3dOverride,
        Vertex3d, encode_glb_scene, is_model_mirrored_3d, parse_glb, pick_scene_3d,
    };

    const W: u32 = 128;
    const H: u32 = 80;

    // Single-face +Z quad (CCW when unmirrored, CW when mirrored with scale [-1, 1, 1]!)
    // so if FrontFace::Cw were missing, single-sided (`double_sided = false`) would cull 100% of it!
    let single_face_quad = MeshData3d {
        vertices: vec![
            Vertex3d {
                position: [-0.8, -0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [0.8, -0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [0.8, 0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
            Vertex3d {
                position: [-0.8, 0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            },
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let quad_collider = MeshCollider3d::from_mesh(&single_face_quad);
    let box_data = generate_box([0.42, 0.65, 0.42]);
    let box_collider = MeshCollider3d::from_mesh(&box_data);
    let floor_data = generate_ground_plane(10.0, 2.0);
    let floor_collider = MeshCollider3d::from_mesh(&floor_data);

    // Uniform tangent-space normal map tilted strongly along +V (`ts.y > 0`, `ts.x = 0`, `ts.z > 0`):
    // note that `single_face_quad` has `v = 1` at `y = -0.8` and `v = 0` at `y = +0.8`, so
    // `b_ortho = cross((0,0,1), (1,0,0)) * (+1) = (0, +1, 0)` on the unmirrored quad!
    // Under X-mirror `[-1, 1, 1]`, Y is NOT flipped, so a uniform `+ts.y` normal map MUST STILL
    // produce `+Y` (`G > 150`) in `DebugView3d::WorldNormal` (would invert to `G < 105` without `in.tangent.w * det_sign`!).
    let mut slope_normal = Vec::with_capacity(8 * 8 * 4);
    for _ in 0..64 {
        slope_normal.extend_from_slice(&[128, 224, 180, 255]);
    }
    let slope_pbr = engine_gpu_3d::PbrTextureSet {
        width: 8,
        height: 8,
        albedo_rgba8: vec![255; 8 * 8 * 4],
        normal_rgba8: slope_normal,
        orm_rgba8: vec![255; 8 * 8 * 4],
    };

    // Composed glTF 2.0 sheared + mirrored parent-child hierarchy:
    // Parent node has negative non-uniform scale `[-1.5, 0.8, 1.0]` (`det < 0`), child has 35-deg Z rotation -> shear + mirror!
    let child_q = glam::Quat::from_rotation_z(35.0_f32.to_radians()).to_array();
    let glb_hier = encode_glb_scene(
        &[GlbSceneMeshInput {
            name: "mirrored_box",
            mesh: &box_data,
            material: &Material3d::cel([0.24, 0.82, 0.96], [0.9, 0.98, 1.0], 0.9),
        }],
        &[
            GlbSceneNodeInput {
                name: "mirror_parent",
                mesh_index: None,
                parent: None,
                translation: [1.6, 0.85, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [-1.35, 0.85, 1.0],
            },
            GlbSceneNodeInput {
                name: "rotated_child",
                mesh_index: Some(0),
                parent: Some(0),
                translation: [0.0, 0.0, 0.0],
                rotation: child_q,
                scale: [1.0, 1.0, 1.0],
            },
        ],
    );
    let parsed_hier = parse_glb(&glb_hier).unwrap();
    let resolved_insts = parsed_hier.resolve_scene_instances().unwrap();
    assert_eq!(resolved_insts.len(), 1);
    assert!(resolved_insts[0].is_mirrored_winding);
    let hier_wm = resolved_insts[0].world_matrix;
    let hier_override = Transform3dOverride::from_world_matrix_cols(&hier_wm);

    let mut gpu = require_gpu(
        "live_3d_mirrored_negative_scale_frontface_cw_normal_maps_shadows_picking_and_transforms",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: W,
            height: H,
            msaa_samples: 1,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: true,
            enable_cel_outlines: true,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let quad_h = renderer
        .upload_mesh(&mut gpu, "single_face_quad", &single_face_quad)
        .unwrap();
    let box_h = renderer
        .upload_mesh(&mut gpu, "mirrored_box_mesh", &box_data)
        .unwrap();
    let floor_h = renderer
        .upload_mesh(&mut gpu, "floor_mesh", &floor_data)
        .unwrap();
    let slope_tex = renderer
        .upload_pbr_texture_set(&mut gpu, "slope_normal_set", &slope_pbr)
        .unwrap();

    // 1. Verify `DebugView3d::WorldNormal` parity across:
    //    - Item 0 (`x = -2.0`): unmirrored `[1, 1, 1]` single-sided quad (`FrontFace::Ccw`)
    //    - Item 1 (`x =  0.0`): mirrored `[-1, 1, 1]` single-sided quad (`FrontFace::Cw`, NOT culled!)
    //    - Item 2 (`x = +2.0`): mirrored `[-1, 1, 1]` double-sided quad (`CullMode::None` + `FrontFace::Cw`,
    //      so outward +Z face still gets `front_facing == true` -> `B > 180` and `+Y` slope `G > 155`!)
    let slope_mat_ss =
        Material3d::pbr([0.9, 0.9, 0.9], 0.0, 0.5).with_textures(slope_tex, 1.0, 1.0, false);
    let slope_mat_ds = slope_mat_ss.with_double_sided(true);
    let normal_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 4.4],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 46.0_f32.to_radians(),
            near: 0.1,
            far: 30.0,
        },
        debug_view: DebugView3d::WorldNormal,
        items: vec![
            DrawItem3d {
                mesh: quad_h,
                position_world: [-2.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: slope_mat_ss,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: quad_h,
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [-1.0, 1.0, 1.0],
                material: slope_mat_ss,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: quad_h,
                position_world: [2.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [-1.0, 1.0, 1.0],
                material: slope_mat_ds,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        ..Scene3d::default()
    };
    assert!(!is_model_mirrored_3d(
        normal_scene.item_model_matrix_camera_relative(0)
    ));
    assert!(is_model_mirrored_3d(
        normal_scene.item_model_matrix_camera_relative(1)
    ));
    assert!(is_model_mirrored_3d(
        normal_scene.item_model_matrix_camera_relative(2)
    ));

    let _ = renderer
        .render_frame(&mut gpu, &normal_scene, None)
        .unwrap();
    let n_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let n_ccw = rgb_at(&n_rgba, W, 24, H / 2);
    let n_cw_ss = rgb_at(&n_rgba, W, W / 2, H / 2);
    let n_cw_ds = rgb_at(&n_rgba, W, W - 24, H / 2);
    for (label, px) in [
        ("ccw_single_sided", n_ccw),
        ("cw_mirrored_single_sided", n_cw_ss),
        ("cw_mirrored_double_sided", n_cw_ds),
    ] {
        assert!(
            px[1] > 165 && px[2] > 165,
            "{label} must NOT be culled and must preserve outward +Z normal & +Y tangent-space bitangent slope, got {px:?}"
        );
    }
    assert!(
        n_ccw[1].abs_diff(n_cw_ss[1]) <= 2 && n_ccw[2].abs_diff(n_cw_ss[2]) <= 2,
        "mirrored single-sided WorldNormal {n_cw_ss:?} must match unmirrored {n_ccw:?}"
    );
    assert!(
        n_ccw[1].abs_diff(n_cw_ds[1]) <= 2 && n_ccw[2].abs_diff(n_cw_ds[2]) <= 2,
        "mirrored double-sided WorldNormal {n_cw_ds:?} must match unmirrored {n_ccw:?}"
    );

    // 2. Full lit scene with:
    //    - Mirrored single-sided quad (`item 1`, `scale = [-1, 1, 1]`) casting CSM, spot, and point shadows!
    //    - Sheared + mirrored glTF child (`item 2`, `Transform3dOverride::Linear3x3` + Cel outline)!
    //    - Mixed-chirality `InstancedBatch3d` (`instance 0` `Quat` tilted CCW, `instance 1` mirrored `[-1, 1, 1]` CW)
    //      verifying exact pre-cull `instance_index` preservation across GPU & CPU picking and `+100 km` invariance!
    let tilted_quat = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.25, -0.35, 0.20).to_array();
    let build_lit_scene = |off: [f64; 3]| -> Scene3d {
        let s = |p: [f64; 3]| [p[0] + off[0], p[1] + off[1], p[2] + off[2]];
        Scene3d {
            camera: Camera3d {
                position_world: s([0.0, 2.1, 5.8]),
                target_world: s([0.0, 0.7, 0.0]),
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 45.0_f32.to_radians(),
                near: 0.15,
                far: 60.0,
            },
            sun: DirectionalLight3d {
                direction_to_light: [0.0, 0.75, 0.66],
                intensity: 2.4,
                shadow_focus_world: s([0.0, 0.5, 0.0]),
                stabilize_texels: false,
                ..DirectionalLight3d::default()
            },
            spot_lights: vec![SpotLight3d {
                position_world: s([-1.6, 2.6, 2.8]),
                direction: [0.0, -0.65, -0.76],
                range: 12.0,
                color: [1.0, 0.9, 0.75],
                intensity: 14.0,
                inner_angle_rad: 18.0_f32.to_radians(),
                outer_angle_rad: 34.0_f32.to_radians(),
                casts_shadow: true,
                shadow_bias: 0.003,
            }],
            point_lights: vec![PointLight3d {
                position_world: s([0.0, 2.4, 2.2]),
                color: [0.85, 0.92, 1.0],
                intensity: 8.0,
                radius: 9.0,
                casts_shadow: true,
                shadow_bias: 0.003,
            }],
            items: vec![
                DrawItem3d {
                    mesh: floor_h,
                    position_world: s([0.0, 0.0, 0.0]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.75, 0.77, 0.80], 0.05, 0.45),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: quad_h,
                    position_world: s([-1.55, 0.9, 0.2]),
                    rotation_y_radians: 0.0,
                    scale: [-1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.92, 0.30, 0.24], 0.1, 0.45),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: box_h,
                    position_world: s([
                        f64::from(hier_wm[3][0]),
                        f64::from(hier_wm[3][1]),
                        f64::from(hier_wm[3][2]),
                    ]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::cel([0.24, 0.82, 0.96], [0.9, 0.98, 1.0], 0.9),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            item_transforms: vec![None, None, Some(hier_override)],
            instanced_batches: vec![InstancedBatch3d {
                mesh: quad_h,
                material: Material3d::pbr([0.28, 0.88, 0.44], 0.1, 0.5),
                casts_shadow: true,
                instances: vec![
                    MeshInstance3d {
                        position_world: s([-0.35, 0.9, -0.3]),
                        rotation_y_radians: 0.0,
                        scale: [0.55, 0.55, 0.55],
                        tint: [1.0, 1.0, 1.0],
                    },
                    MeshInstance3d {
                        position_world: s([0.45, 0.9, 0.25]),
                        rotation_y_radians: 0.0,
                        scale: [-0.55, 0.55, 0.55],
                        tint: [1.0, 0.85, 0.35],
                    },
                ],
            }],
            batch_instance_transforms: vec![vec![
                Some(Transform3dOverride::Quat(tilted_quat)),
                None,
            ]],
            ..Scene3d::default()
        }
    };

    let scene0 = build_lit_scene([0.0; 3]);
    let (stats0, _) = renderer.render_frame(&mut gpu, &scene0, None).unwrap();
    assert!(stats0.shadow_draws > 0);
    assert!(stats0.spot_shadow_draws > 0);
    assert!(stats0.point_shadow_draws > 0);
    assert!(stats0.outline_draws > 0);
    let lit0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // Verify the mirrored single-sided quad (`item 1`) actually casts a dark shadow on the floor behind it
    // (compare against a scene where `item 1` has `casts_shadow = false`)!
    let mut scene_no_mirror_shadow = scene0.clone();
    scene_no_mirror_shadow.items[1].casts_shadow = false;
    let _ = renderer
        .render_frame(&mut gpu, &scene_no_mirror_shadow, None)
        .unwrap();
    let lit_unshadowed = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_ne!(
        lit0, lit_unshadowed,
        "mirrored single-sided DrawItem3d (scale=[-1,1,1]) must cast directional/spot/point shadows via FrontFace::Cw"
    );

    // Verify GPU `pick_object_at_pixel` AND CPU `pick_scene_3d` agree on:
    //  - `item 1` (mirrored single-sided quad at `[-1.55, 0.9, 0.2]`)
    //  - `item 2` (sheared + mirrored glTF `Linear3x3` box at `[1.6, 0.85, 0.0]`)
    //  - `InstancedBatch3d` `instance 0` (`Quat` override) AND `instance 1` (mirrored `[-0.55, 0.55, 0.55]`,
    //    preserving exact pre-cull `instance_index == 1` even after CCW/CW batch partitioning!)
    let colliders = |mh: engine_gpu_3d::MeshHandle3d| -> Option<&MeshCollider3d> {
        if mh == quad_h {
            Some(&quad_collider)
        } else if mh == box_h {
            Some(&box_collider)
        } else if mh == floor_h {
            Some(&floor_collider)
        } else {
            None
        }
    };
    for (world_pt, expected_gpu, expected_cpu) in [
        (
            [-1.55, 0.9, 0.2],
            GpuObjectPick3d::Item { item_index: 1 },
            PickTarget3d::Item { item_index: 1 },
        ),
        (
            [1.6, 0.85, 0.0],
            GpuObjectPick3d::Item { item_index: 2 },
            PickTarget3d::Item { item_index: 2 },
        ),
        (
            [-0.35, 0.9, -0.3],
            GpuObjectPick3d::Instance {
                batch_index: 0,
                instance_index: 0,
            },
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 0,
            },
        ),
        (
            [0.45, 0.9, 0.25],
            GpuObjectPick3d::Instance {
                batch_index: 0,
                instance_index: 1,
            },
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 1,
            },
        ),
    ] {
        let [sx, sy, _] = scene0
            .camera
            .project_world_to_screen(world_pt, W, H)
            .expect("target in front of camera");
        let px_x = (sx.floor() as u32).min(W - 1);
        let px_y = (sy.floor() as u32).min(H - 1);
        let gpu_pick = renderer
            .pick_object_at_pixel(&mut gpu, &scene0, px_x, px_y)
            .unwrap();
        assert_eq!(
            gpu_pick,
            Some(expected_gpu),
            "GPU Object-ID pick mismatch at pixel ({px_x}, {px_y}) for world_pt={world_pt:?}"
        );
        let ray = scene0
            .camera
            .screen_pixel_to_ray(px_x as f32 + 0.5, px_y as f32 + 0.5, W, H);
        let cpu_pick = pick_scene_3d(&ray, &scene0, colliders, 50.0).map(|h| h.target);
        assert_eq!(
            cpu_pick,
            Some(expected_cpu),
            "CPU pick_scene_3d mismatch at pixel ({px_x}, {px_y}) for world_pt={world_pt:?}"
        );
    }

    // `+100 km` camera-relative f64 bit-identity + device-loss recovery!
    let scene_100km = build_lit_scene([100_000.0, -5_000.0, 100_000.0]);
    let _ = renderer.render_frame(&mut gpu, &scene_100km, None).unwrap();
    let lit_100km = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        lit0, lit_100km,
        "mirrored FrontFace::Cw + Transform3dOverride scene must render bit-identically at +100 km"
    );

    gpu.recreate_device_blocking().unwrap();
    let _ = renderer.render_frame(&mut gpu, &scene0, None).unwrap();
    let lit_recovered = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        lit0, lit_recovered,
        "all FrontFace::Cw pipeline variants must survive device-loss recovery bit-identically"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_infinite_triplanar_scale_falls_back_cleanly_to_uv_sampling() {
    const W: u32 = 32;
    const H: u32 = 32;
    let mut gpu = require_gpu(
        "live_3d_infinite_triplanar_scale_falls_back_cleanly_to_uv_sampling",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: W,
            height: H,
            msaa_samples: 1,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let box_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "inf_tri_box",
            &engine_gpu_3d::generate_box([1.0, 1.0, 0.2]),
        )
        .unwrap();
    let tex_set = engine_gpu_3d::PbrTextureSet {
        width: 2,
        height: 2,
        albedo_rgba8: vec![
            240, 30, 30, 255, 20, 220, 240, 255, //
            20, 220, 240, 255, 240, 30, 30, 255,
        ],
        normal_rgba8: [128, 128, 255, 255].repeat(4),
        orm_rgba8: [255, 128, 0, 255].repeat(4),
    };
    let tex_h = renderer
        .upload_pbr_texture_set(&mut gpu, "inf_tri_checker", &tex_set)
        .unwrap();

    // Non-finite `triplanar_scale = f32::INFINITY` must fall back to `0.0` (standard UV sampling)
    // rather than packing `INFINITY` / `NaN` phase into `ObjectUniform3d`!
    let mut scene_uv = Scene3d::default();
    scene_uv.camera.position_world = [12.5, 3.25, 4.0];
    scene_uv.camera.target_world = [12.5, 3.25, 0.0];
    scene_uv.items.push(DrawItem3d {
        mesh: box_mesh,
        position_world: [12.5, 3.25, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5).with_textures(tex_h, 1.0, 0.0, false),
        casts_shadow: false,
        skin_joint_base: None,
    });
    let _ = renderer.render_frame(&mut gpu, &scene_uv, None).unwrap();
    let expected_uv_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut scene_inf = scene_uv.clone();
    scene_inf.items[0].material = scene_uv.items[0]
        .material
        .with_triplanar(f32::INFINITY, 4.0);
    let _ = renderer.render_frame(&mut gpu, &scene_inf, None).unwrap();
    let inf_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        inf_rgba, expected_uv_rgba,
        "non-finite triplanar_scale = INFINITY must fall back cleanly to 0.0 (standard UV sampling)"
    );

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_cutout_mask_shadows_upstream_pancaking_unlit_and_uv_transform_parity() {
    use engine_gpu_3d::{
        AlphaMode3d, PbrTextureSet, PointLight3d, ShadingStyle3d, SpotLight3d,
        encode_glb_with_textures, generate_box, parse_glb,
    };

    const W: u32 = 96;
    const H: u32 = 96;

    let mut gpu = require_gpu(
        "live_3d_cutout_mask_shadows_upstream_pancaking_unlit_and_uv_transform_parity",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: W,
            height: H,
            shadow_map_size: 512,
            msaa_samples: 1,
            enable_ssao: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "cutout_floor", &generate_box([4.0, 0.15, 4.0]))
        .unwrap();
    let panel_mesh = renderer
        .upload_mesh(&mut gpu, "cutout_panel", &generate_box([1.2, 1.2, 0.04]))
        .unwrap();
    let tower_mesh = renderer
        .upload_mesh(&mut gpu, "upstream_tower", &generate_box([1.1, 1.1, 1.1]))
        .unwrap();

    // 4x4 window-frame cutout texture: outer 1-texel ring has alpha=255, center 2x2 hole has alpha=0!
    let mut window_albedo = vec![0u8; 4 * 4 * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let is_hole = (1..=2).contains(&x) && (1..=2).contains(&y);
            let i = (y * 4 + x) * 4;
            window_albedo[i..i + 4].copy_from_slice(&[220, 180, 90, if is_hole { 0 } else { 255 }]);
        }
    }
    let window_tex_set = PbrTextureSet {
        width: 4,
        height: 4,
        albedo_rgba8: window_albedo,
        normal_rgba8: [128, 128, 255, 255].repeat(16),
        orm_rgba8: [255, 180, 0, 255].repeat(16),
    };
    let window_tex = renderer
        .upload_pbr_texture_set(&mut gpu, "window_cutout_4x4", &window_tex_set)
        .unwrap();

    let px_at_world = |cam: &Camera3d, pt: [f64; 3]| -> (u32, u32) {
        let [sx, sy, _] = cam.project_world_to_screen(pt, W, H).unwrap();
        (
            (sx.floor() as u32).min(W - 1),
            (sy.floor() as u32).min(H - 1),
        )
    };
    let luma_at = |rgba: &[u8], x: u32, y: u32| -> u32 {
        let i = ((y * W + x) * 4) as usize;
        u32::from(rgba[i]) + u32::from(rgba[i + 1]) + u32::from(rgba[i + 2])
    };

    // --- 1. Directional CSM Orthographic Upstream Pancaking (`clip_pos.z = max(clip_pos.z, 0.0)`) ---
    // Default Cascade 0 `shadow_extent = 4.5` places the orthographic light eye at `dist = 13.5` m.
    // A tall occluder placed 42 m upstream along `+Y` (straight overhead sun `[0, 1, 0]`) has
    // `clip_pos.z < 0.0` and would be near-plane clipped without vertex pancaking!
    let mut base_csm_scene = Scene3d::default();
    base_csm_scene.camera.position_world = [0.0, 4.5, 5.5];
    base_csm_scene.camera.target_world = [0.0, 0.0, 0.0];
    base_csm_scene.sun.direction_to_light = [0.02, 1.0, 0.02];
    base_csm_scene.sun.intensity = 4.0;
    base_csm_scene.sun.stabilize_texels = false;
    base_csm_scene.sky_horizon = [0.04, 0.04, 0.05];
    base_csm_scene.sky_zenith = [0.04, 0.04, 0.05];
    base_csm_scene.ground_ambient = [0.02, 0.02, 0.03];
    base_csm_scene.items.push(DrawItem3d {
        mesh: floor_mesh,
        position_world: [0.0, -0.15, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([0.85, 0.85, 0.85], 0.0, 0.85),
        casts_shadow: false,
        skin_joint_base: None,
    });

    let _ = renderer
        .render_frame(&mut gpu, &base_csm_scene, None)
        .unwrap();
    let unoccluded_floor = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let (cx, cy) = px_at_world(&base_csm_scene.camera, [0.0, 0.0, 0.0]);
    let unoccluded_center_luma = luma_at(&unoccluded_floor, cx, cy);

    let mut pancaked_scene = base_csm_scene.clone();
    pancaked_scene.items.push(DrawItem3d {
        mesh: tower_mesh,
        // 42 m upstream along sun direction [0.02, 1.0, 0.02] (normalized ~ [0.01999, 0.9996, 0.01999]):
        position_world: [0.84, 42.0, 0.84],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([0.5, 0.5, 0.5], 0.0, 0.8),
        casts_shadow: true,
        skin_joint_base: None,
    });
    let _ = renderer
        .render_frame(&mut gpu, &pancaked_scene, None)
        .unwrap();
    let pancaked_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let pancaked_center_luma = luma_at(&pancaked_rgba, cx, cy);
    assert!(
        pancaked_center_luma + 120 < unoccluded_center_luma,
        "42m upstream directional occluder must cast pancaked CSM shadow onto floor: shadowed={pancaked_center_luma} vs unoccluded={unoccluded_center_luma}"
    );

    // --- 2. Perforated `AlphaMode3d::Mask` Cutout Shadows (Directional CSM + SpotLight + PointLight) ---
    // 2a. Directional CSM: horizontal cutout window (`90 deg` X pitch via `Transform3dOverride::Quat`)
    //     suspended at `y = 1.6` above the floor (`[-1.2..1.2, -1.2..1.2]`):
    //     center `[0, 0, 0]` lies under the `alpha = 0` 2x2 hole (SUNLIT!), while `[0.9, 0, 0]` lies
    //     under the `alpha = 255` outer frame (SHADOWED!).
    let mut mask_mat =
        Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.7).with_textures(window_tex, 1.0, 0.0, false);
    mask_mat.alpha_mode = AlphaMode3d::Mask { cutoff: 0.5 };
    mask_mat.double_sided = false;

    let build_csm_cutout_scene = |offset: [f64; 3], mirrored_x: bool, uv_off_x: f32| -> Scene3d {
        let mut sc = base_csm_scene.clone();
        sc.camera.position_world = [offset[0], 3.2 + offset[1], 5.6 + offset[2]];
        sc.camera.target_world = [offset[0], offset[1], offset[2]];
        sc.sun.shadow_focus_world = offset;
        sc.items[0].position_world = [offset[0], -0.15 + offset[1], offset[2]];
        let mut m = mask_mat;
        if uv_off_x != 0.0 {
            m = m.with_uv_transform([1.0, 1.0], [uv_off_x, 0.0]);
        }
        sc.items.push(DrawItem3d {
            mesh: panel_mesh,
            position_world: [offset[0], 1.6 + offset[1], offset[2]],
            rotation_y_radians: 0.0,
            scale: [if mirrored_x { -1.0 } else { 1.0 }, 1.0, 1.0],
            material: m,
            casts_shadow: true,
            skin_joint_base: None,
        });
        // Rotate `-90 deg` around X so the `+Z` front face of `panel_mesh` points `+Y` toward the overhead sun!
        let q = glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        sc.item_transforms = vec![
            None,
            Some(engine_gpu_3d::Transform3dOverride::Quat(q.to_array())),
        ];
        sc
    };

    let csm_cut0 = build_csm_cutout_scene([0.0; 3], false, 0.0);
    let _ = renderer.render_frame(&mut gpu, &csm_cut0, None).unwrap();
    let csm_cut_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let (hx, hy) = px_at_world(&csm_cut0.camera, [0.0, 0.0, 0.0]);
    let (fx, fy) = px_at_world(&csm_cut0.camera, [0.90, 0.0, 0.0]);
    let hole_luma = luma_at(&csm_cut_rgba, hx, hy);
    let frame_luma = luma_at(&csm_cut_rgba, fx, fy);
    assert!(
        hole_luma > frame_luma + 120,
        "directional CSM cutout hole must stay sunlit while frame casts shadow: hole={hole_luma} vs frame={frame_luma}"
    );

    // Mirrored negative-scale `[-1, 1, 1]` (`FrontFace::Cw`) cutout shadow caster must preserve identical symmetric shadow!
    let csm_cut_cw = build_csm_cutout_scene([0.0; 3], true, 0.0);
    let _ = renderer.render_frame(&mut gpu, &csm_cut_cw, None).unwrap();
    let csm_cw_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(
        luma_at(&csm_cw_rgba, hx, hy) > luma_at(&csm_cw_rgba, fx, fy) + 120,
        "FrontFace::Cw negative-scale AlphaMode3d::Mask caster must cast perforated directional shadow"
    );

    // Shifting `uv_offset.x = 0.5` wraps the `alpha = 255` vertical frame bar directly over `[0, 0, 0]`!
    let csm_shifted_uv = build_csm_cutout_scene([0.0; 3], false, 0.5);
    let _ = renderer
        .render_frame(&mut gpu, &csm_shifted_uv, None)
        .unwrap();
    let csm_uv_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let shifted_center_luma = luma_at(&csm_uv_rgba, hx, hy);
    assert!(
        shifted_center_luma + 100 < hole_luma,
        "uv_offset=[0.5, 0.0] must shift opaque cutout frame over floor center: shifted={shifted_center_luma} vs hole={hole_luma}"
    );

    // `+100 km` bit-identity on directional cutout shadow casting:
    let csm_cut_100km = build_csm_cutout_scene([100_000.0, -5_000.0, 100_000.0], false, 0.0);
    let _ = renderer
        .render_frame(&mut gpu, &csm_cut_100km, None)
        .unwrap();
    let csm_100km_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        csm_cut_rgba, csm_100km_rgba,
        "AlphaMode3d::Mask cutout shadow casting must render bit-identically at +100 km"
    );

    // 2b. Perspective `SpotLight3d` perforated cutout shadow onto the floor under the `y = 1.6` canopy!
    // Camera sits at `y = 1.0 < 1.6` looking slightly down at `y = 0.0`, so `panel_mesh` at `y = 1.6`
    // never blocks any camera ray to the floor while the overhead spotlight at `y = 3.8` shines
    // straight down (`3.8 / 2.2 = 1.727x` magnification: hole `[-1.03..1.03]`, frame `[1.03..2.07]`)!
    let mut spot_scene = Scene3d::default();
    spot_scene.camera.position_world = [0.0, 1.0, 4.4];
    spot_scene.camera.target_world = [0.0, 0.0, 0.0];
    spot_scene.sun.intensity = 0.0;
    spot_scene.sky_horizon = [0.0, 0.0, 0.0];
    spot_scene.sky_zenith = [0.0, 0.0, 0.0];
    spot_scene.ground_ambient = [0.0, 0.0, 0.0];
    spot_scene.items.push(DrawItem3d {
        mesh: floor_mesh,
        position_world: [0.0, -0.15, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: Material3d::pbr([0.9, 0.9, 0.9], 0.0, 0.9),
        casts_shadow: false,
        skin_joint_base: None,
    });
    spot_scene.items.push(DrawItem3d {
        mesh: panel_mesh,
        position_world: [0.0, 1.6, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: mask_mat.with_double_sided(true),
        casts_shadow: true,
        skin_joint_base: None,
    });
    let canopy_q = glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    spot_scene.item_transforms = vec![
        None,
        Some(engine_gpu_3d::Transform3dOverride::Quat(
            canopy_q.to_array(),
        )),
    ];
    spot_scene.spot_lights.push(SpotLight3d {
        position_world: [0.0, 3.8, 0.0],
        direction: [0.0, -1.0, 0.0],
        color: [1.0, 0.95, 0.85],
        intensity: 48.0,
        range: 14.0,
        inner_angle_rad: 0.65,
        outer_angle_rad: 0.92,
        casts_shadow: true,
        shadow_bias: 0.0025,
    });
    let _ = renderer.render_frame(&mut gpu, &spot_scene, None).unwrap();
    let spot_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let (shx, shy) = px_at_world(&spot_scene.camera, [0.0, 0.0, 0.0]);
    let (sfx, sfy) = px_at_world(&spot_scene.camera, [1.55, 0.0, 0.0]);
    assert!(
        luma_at(&spot_rgba, shx, shy) > luma_at(&spot_rgba, sfx, sfy) + 80,
        "SpotLight3d cutout shadow must pass light through center hole and block behind frame: hole={} vs frame={}",
        luma_at(&spot_rgba, shx, shy),
        luma_at(&spot_rgba, sfx, sfy)
    );

    // 2c. Omnidirectional 360-degree `PointLight3d` perforated cutout shadow onto the same floor!
    let mut point_scene = spot_scene.clone();
    point_scene.spot_lights.clear();
    point_scene.point_lights.push(PointLight3d {
        position_world: [0.0, 3.8, 0.0],
        color: [0.85, 0.95, 1.0],
        intensity: 48.0,
        radius: 14.0,
        casts_shadow: true,
        shadow_bias: 0.0025,
    });
    let _ = renderer.render_frame(&mut gpu, &point_scene, None).unwrap();
    let point_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert!(
        luma_at(&point_rgba, shx, shy) > luma_at(&point_rgba, sfx, sfy) + 80,
        "PointLight3d 360-deg cutout shadow must pass light through center hole and block behind frame: hole={} vs frame={}",
        luma_at(&point_rgba, shx, shy),
        luma_at(&point_rgba, sfx, sfy)
    );

    // --- 3. `ShadingStyle3d::Unlit` (`KHR_materials_unlit`) + `KHR_texture_transform` Vertical Flip ---
    // Top row red [235, 35, 45], bottom row cyan [30, 225, 235] -> vertical flip `scale=[1, -1], offset=[0, 1]`
    // puts CYAN on top and RED on bottom, completely invariant to pitch-black vs blazing scene lighting!
    let split_tex_set = PbrTextureSet {
        width: 2,
        height: 2,
        albedo_rgba8: vec![
            235, 35, 45, 255, 235, 35, 45, 255, // v in [0.0, 0.5): red
            30, 225, 235, 255, 30, 225, 235, 255, // v in [0.5, 1.0]: cyan
        ],
        normal_rgba8: [128, 128, 255, 255].repeat(4),
        orm_rgba8: [255, 255, 0, 255].repeat(4),
    };
    let unlit_src_mat =
        Material3d::unlit([1.0, 1.0, 1.0]).with_uv_transform([1.0, -1.0], [0.0, 1.0]);
    let glb_bytes = encode_glb_with_textures(
        "unlit_flipped_card",
        &generate_box([1.0, 1.0, 0.05]),
        &unlit_src_mat,
        Some(&split_tex_set),
        None,
        None,
    );
    let parsed_unlit = parse_glb(&glb_bytes).unwrap();
    assert_eq!(
        parsed_unlit.primitives[0].material.style,
        ShadingStyle3d::Unlit
    );
    let unlit_tex_h = renderer
        .upload_glb_primitive_textures(&mut gpu, "unlit_flipped_glb", &parsed_unlit, 0)
        .unwrap()
        .unwrap();
    let unlit_mesh_h = renderer
        .upload_mesh(
            &mut gpu,
            "unlit_flipped_mesh",
            &parsed_unlit.primitives[0].mesh,
        )
        .unwrap();
    let mut imported_unlit_mat = parsed_unlit.primitives[0].material;
    imported_unlit_mat.textures = unlit_tex_h;

    let mut unlit_dark_scene = Scene3d::default();
    unlit_dark_scene.camera.position_world = [0.0, 0.0, 3.2];
    unlit_dark_scene.camera.target_world = [0.0, 0.0, 0.0];
    unlit_dark_scene.sun.intensity = 0.0;
    unlit_dark_scene.sky_horizon = [0.0, 0.0, 0.0];
    unlit_dark_scene.sky_zenith = [0.0, 0.0, 0.0];
    unlit_dark_scene.ground_ambient = [0.0, 0.0, 0.0];
    unlit_dark_scene.items.push(DrawItem3d {
        mesh: unlit_mesh_h,
        position_world: [0.0, 0.0, 0.0],
        rotation_y_radians: 0.0,
        scale: [1.0, 1.0, 1.0],
        material: imported_unlit_mat,
        casts_shadow: false,
        skin_joint_base: None,
    });
    let _ = renderer
        .render_frame(&mut gpu, &unlit_dark_scene, None)
        .unwrap();
    let unlit_dark_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let mut unlit_blazing_scene = unlit_dark_scene.clone();
    unlit_blazing_scene.sun.intensity = 8.0;
    unlit_blazing_scene.point_lights.push(PointLight3d {
        position_world: [0.0, 0.0, 1.5],
        color: [1.0, 0.8, 0.4],
        intensity: 40.0,
        radius: 10.0,
        casts_shadow: false,
        shadow_bias: 0.0025,
    });
    let _ = renderer
        .render_frame(&mut gpu, &unlit_blazing_scene, None)
        .unwrap();
    let unlit_blazing_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let (top_x, top_y) = px_at_world(&unlit_dark_scene.camera, [0.0, 0.55, 0.05]);
    let (bot_x, bot_y) = px_at_world(&unlit_dark_scene.camera, [0.0, -0.55, 0.05]);
    let top_dark_i = ((top_y * W + top_x) * 4) as usize;
    let bot_dark_i = ((bot_y * W + bot_x) * 4) as usize;
    assert_eq!(
        &unlit_dark_rgba[top_dark_i..top_dark_i + 4],
        &unlit_blazing_rgba[top_dark_i..top_dark_i + 4],
        "ShadingStyle3d::Unlit must be 100% invariant to direct sun + point lights"
    );
    assert_eq!(
        &unlit_dark_rgba[bot_dark_i..bot_dark_i + 4],
        &unlit_blazing_rgba[bot_dark_i..bot_dark_i + 4],
        "ShadingStyle3d::Unlit bottom half must be 100% invariant to direct sun + point lights"
    );
    // Because `scale=[1.0, -1.0], offset=[0.0, 1.0]` flipped V, top (`v=0 -> v'=1`) is CYAN (`B > R`)
    // and bottom (`v=1 -> v'=0`) is RED (`R > B`)!
    assert!(
        unlit_dark_rgba[top_dark_i + 2] > unlit_dark_rgba[top_dark_i].saturating_mul(2),
        "KHR_texture_transform V-flip must place cyan row at top of quad: {:?}",
        &unlit_dark_rgba[top_dark_i..top_dark_i + 4]
    );
    assert!(
        unlit_dark_rgba[bot_dark_i] > unlit_dark_rgba[bot_dark_i + 2].saturating_mul(2),
        "KHR_texture_transform V-flip must place red row at bottom of quad: {:?}",
        &unlit_dark_rgba[bot_dark_i..bot_dark_i + 4]
    );

    // Device-loss recovery (`recreate_device_blocking`) must preserve cutout shadow pipelines & textures!
    gpu.recreate_device_blocking().unwrap();
    let _ = renderer.render_frame(&mut gpu, &csm_cut0, None).unwrap();
    let csm_recovered_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        csm_cut_rgba, csm_recovered_rgba,
        "cutout shadow pipelines must survive device-loss recovery bit-identically"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_tonemap_mode_none_clamped_linear_to_srgb_bypass_parity() {
    let mut gpu = require_gpu(
        "live_3d_tonemap_mode_none_clamped_linear_to_srgb_bypass_parity",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (64_u32, 64_u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_bloom: false,
            enable_ssao: false,
            enable_ssr: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let quad = renderer
        .upload_mesh(
            &mut gpu,
            "tonemap_none_quad",
            &generate_box([4.0, 4.0, 0.2]),
        )
        .unwrap();
    let mut unlit_mat = Material3d::unlit([0.75, 0.25, 0.0]);
    unlit_mat.emissive_or_rim = [0.50, 0.0, 0.0];

    let build_scene = |tonemap_mode: TonemapMode| Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 3.0],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.1,
            far: 20.0,
        },
        tonemap_mode,
        exposure: 1.0,
        items: vec![DrawItem3d {
            mesh: quad,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: unlit_mat,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };

    renderer
        .render_frame(&mut gpu, &build_scene(TonemapMode::None), None)
        .unwrap();
    let rgba_none = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    renderer
        .render_frame(&mut gpu, &build_scene(TonemapMode::AcesFitted), None)
        .unwrap();
    let rgba_aces = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    let ci = usize::try_from((32 * w + 32) * 4).unwrap();
    let px_none = [
        rgba_none[ci],
        rgba_none[ci + 1],
        rgba_none[ci + 2],
        rgba_none[ci + 3],
    ];
    let px_aces = [
        rgba_aces[ci],
        rgba_aces[ci + 1],
        rgba_aces[ci + 2],
        rgba_aces[ci + 3],
    ];
    assert_eq!(
        px_none[0], 255,
        "TonemapMode::None must clamp linear 1.25 directly to 1.0 -> sRGB 255 without filmic shoulder compression, got {px_none:?}"
    );
    assert!(
        px_none[1].abs_diff(137) <= 2 && px_none[2] == 0,
        "TonemapMode::None must encode linear 0.25 to exact sRGB ~137 and 0.0 to 0, got {px_none:?}"
    );
    assert!(
        px_aces[0] < 248,
        "AcesFitted must compress linear 1.25 below clamped 255 (got {px_aces:?})"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D analytical height fog and NPOT cutout mip proof"
)]
fn live_3d_analytical_height_fog_cpu_parity_100km_and_npot_alpha_weighted_cutout_mips() {
    use engine_gpu_3d::{PbrTextureSet, linear_channel_to_srgb_3d};

    let mut gpu = require_gpu(
        "live_3d_analytical_height_fog_cpu_parity_100km_and_npot_alpha_weighted_cutout_mips",
        &NegotiationPolicy::default(),
    );
    let (w, h) = (64_u32, 64_u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: w,
            height: h,
            enable_shadows: false,
            enable_bloom: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    // 1. Slanted downward ray from camera `y = 14 m, z = 18 m` onto an unlit dark wall at `y = -2 m, z = -12 m`
    //    through analytical exponential height fog (`TonemapMode::None`, `exposure = 1.0`).
    let wall = renderer
        .upload_mesh(&mut gpu, "fog_test_wall", &generate_box([18.0, 18.0, 0.2]))
        .unwrap();
    let surf_lin = [0.08_f32, 0.12, 0.06];
    let sun_dir_to_light = [0.0_f32, 0.35, -0.936_749_7];
    let build_fog_scene = |shift: [f64; 3]| Scene3d {
        camera: Camera3d {
            position_world: [shift[0], shift[1] + 14.0, shift[2] + 18.0],
            target_world: [shift[0], shift[1] - 2.0, shift[2] - 12.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 35.0_f32.to_radians(),
            near: 0.5,
            far: 120.0,
        },
        sun: DirectionalLight3d {
            direction_to_light: sun_dir_to_light,
            color: [1.0, 0.92, 0.78],
            intensity: 1.0,
            ..DirectionalLight3d::default()
        },
        fog: Fog3dSettings {
            enabled: true,
            color: [0.32, 0.48, 0.72],
            sun_inscatter_color: [0.90, 0.72, 0.45],
            density: 0.055,
            start_distance: 2.5,
            height_base_world: shift[1] + 1.0,
            height_falloff: 0.22,
            max_opacity: 0.92,
            sun_inscatter_strength: 0.40,
        },
        tonemap_mode: TonemapMode::None,
        exposure: 1.0,
        items: vec![DrawItem3d {
            mesh: wall,
            position_world: [shift[0], shift[1] - 2.0, shift[2] - 12.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::unlit(surf_lin),
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };

    let scene0 = build_fog_scene([0.0, 0.0, 0.0]);
    renderer.render_frame(&mut gpu, &scene0, None).unwrap();
    let rgba0 = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();

    // +100 km world-shift invariance (including `height_base_world = shift.y + 1.0`!):
    let scene_100km = build_fog_scene([100_000.0, 25_000.0, -100_000.0]);
    renderer.render_frame(&mut gpu, &scene_100km, None).unwrap();
    let rgba_100km = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    assert_eq!(
        rgba0, rgba_100km,
        "3D analytical height fog must be bit-identical under (+100 km, +25 km, -100 km) world shift"
    );

    // Compare center pixel `(32, 32)` against CPU `Fog3dSettings::evaluate_world_cpu`!
    // The front face of `generate_box([18.0, 18.0, 0.2])` (`half_extents` -> z_front = -12.0 + 0.2 = -11.8)
    // is hit along the camera's optical axis at `(0.0, -2.0, -12.0)` (within ~0.1 m of front face).
    let ray = scene0.camera.screen_pixel_to_ray(32.5, 32.5, w, h);
    // Front plane of `generate_box([18, 18, 0.2])` centered at `z = -12.0` is `z = -11.8`.
    let t_hit = (-11.8 - ray.origin_world[2]) / f64::from(ray.direction[2]);
    let hit_world = [
        ray.origin_world[0] + f64::from(ray.direction[0]) * t_hit,
        ray.origin_world[1] + f64::from(ray.direction[1]) * t_hit,
        ray.origin_world[2] + f64::from(ray.direction[2]) * t_hit,
    ];
    let (inscatter_lin, fog_f) =
        scene0
            .fog
            .evaluate_world_cpu(scene0.camera.position_world, hit_world, sun_dir_to_light);
    assert!(
        fog_f > 0.30 && fog_f < 0.90,
        "slanted valley ray must accumulate nontrivial analytical height fog, got fog_f={fog_f}"
    );
    let expected_srgb: [u8; 3] = std::array::from_fn(|k| {
        let lin = surf_lin[k] * (1.0 - fog_f) + inscatter_lin[k] * fog_f;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let b = (linear_channel_to_srgb_3d(lin) * 255.0).round() as u8;
        b
    });
    let ci = usize::try_from((32 * w + 32) * 4).unwrap();
    let got_rgb = [rgba0[ci], rgba0[ci + 1], rgba0[ci + 2]];
    for k in 0..3 {
        assert!(
            got_rgb[k].abs_diff(expected_srgb[k]) <= 2,
            "3D analytical height fog GPU vs CPU parity mismatch on channel {k}: got={got_rgb:?} expected={expected_srgb:?} (fog_f={fog_f})"
        );
    }

    // 2. NPOT `6x6` alpha-cutout `PbrTextureSet`: opaque vivid green `[0, 255, 0, 255]` leaf texels
    //    alternating with transparent black `[0, 0, 0, 0]` neighbors rendered at minified distance.
    //    Without NPOT alpha-weighted mip generation, minification either lacked mips on NPOT textures
    //    or bled `[0, 0, 0, 0]` black into green RGB!
    let mut albedo_6x6 = Vec::with_capacity(6 * 6 * 4);
    for y in 0..6_u32 {
        for x in 0..6_u32 {
            if (x + y) % 2 == 0 {
                albedo_6x6.extend_from_slice(&[0, 255, 0, 255]);
            } else {
                albedo_6x6.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let npot_set = PbrTextureSet {
        width: 6,
        height: 6,
        albedo_rgba8: albedo_6x6,
        normal_rgba8: [128_u8, 128, 255, 255].repeat(36),
        orm_rgba8: [255_u8, 200, 0, 255].repeat(36),
    };
    let npot_tex = renderer
        .upload_pbr_texture_set(&mut gpu, "npot_6x6_leaf_cutout", &npot_set)
        .expect("NPOT 6x6 PBR texture set must upload full mip chain cleanly");

    // `uv_scale = 12.0` tiles `72x72` texels across the ~13x13-pixel projected card (~5.5 texels/px ->
    // mip level 2 = 1x1 of the 6x6 NPOT chain), proving real GPU trilinear minification samples our
    // alpha-weighted `[0, 255, 0, 128]` NPOT mip instead of mip-0 bilinear `[0, 155, 0]` fringe bleed!
    let mut leaf_mat = Material3d::unlit([1.0, 1.0, 1.0]).with_textures(npot_tex, 12.0, 0.0, false);
    leaf_mat.alpha_mode = AlphaMode3d::Mask { cutoff: 0.25 };
    let leaf_quad = renderer
        .upload_mesh(&mut gpu, "npot_leaf_card", &generate_box([0.5, 0.5, 0.05]))
        .unwrap();
    let leaf_scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 0.0, 9.0],
            target_world: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 30.0_f32.to_radians(),
            near: 0.1,
            far: 40.0,
        },
        sky_horizon: [0.0, 0.0, 0.0],
        sky_zenith: [0.0, 0.0, 0.0],
        tonemap_mode: TonemapMode::None,
        exposure: 1.0,
        items: vec![DrawItem3d {
            mesh: leaf_quad,
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: leaf_mat,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    renderer.render_frame(&mut gpu, &leaf_scene, None).unwrap();
    let leaf_rgba = gpu.readback_rgba8(renderer.ldr_output_texture()).unwrap();
    let leaf_center = [leaf_rgba[ci], leaf_rgba[ci + 1], leaf_rgba[ci + 2]];
    assert!(
        leaf_center[1] >= 245 && leaf_center[0] <= 5 && leaf_center[2] <= 5,
        "minified NPOT 6x6 alpha-cutout texture must preserve pure vivid green without black fringe bleed, got {leaf_center:?}"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn live_3d_gpu_encode_to_target_subviewport_load_margin_srgb_parity_stylized_banded_and_25d_bridge()
{
    use engine_gpu::{
        ClearColor, ColorAttachment, GpuError, RenderPassDesc, TextureDesc, TextureUsage,
    };
    use engine_gpu_3d::{
        ExternalTarget3d, PixelsPerMeter3d, ShadingStyle3d, TargetLoadOp3d,
        directional_light_from_2d_az_el,
    };

    let mut gpu = require_gpu(
        "live_3d_gpu_encode_to_target_subviewport_load_margin_srgb_parity_stylized_banded_and_25d_bridge",
        &NegotiationPolicy::default(),
    );
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 80,
            height: 60,
            shadow_map_size: 256,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: true,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new for encode_to_target proof");

    let sphere = renderer
        .upload_mesh(
            &mut gpu,
            "stylized_sphere",
            &generate_uv_sphere(1.2, 24, 16),
        )
        .unwrap();
    let ground = renderer
        .upload_mesh(&mut gpu, "stylized_ground", &generate_box([6.0, 0.15, 6.0]))
        .unwrap();

    // 1. Route A2 `(64 + 2) x (36 + 2)` `SceneTarget` with `1 px` scroll margin (`TargetLoadOp3d::Load`):
    //    Pre-fill with exact sentinel `[17, 29, 43, 255]`, encode 3D into `[1, 1, 64, 36]`, and prove
    //    every single `1 px` outer border texel stays `[17, 29, 43, 255]` bit-identically while the
    //    interior 3D sphere renders lit!
    let a2_w = 66_u32;
    let a2_h = 38_u32;
    let a2_tex = gpu
        .create_texture(&TextureDesc {
            label: "route_a2_scene_target".to_owned(),
            width: a2_w,
            height: a2_h,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC
                | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let sentinel = [17_u8, 29, 43, 255];
    let sentinel_buf = sentinel.repeat(usize::try_from(a2_w * a2_h).unwrap());
    gpu.write_texture_2d(a2_tex, &sentinel_buf).unwrap();

    // Structured error validation on mismatched format and OOB viewport:
    let mut bad_enc = gpu.create_encoder("bad_target_checks");
    let err_fmt = renderer
        .encode_to_target(
            &mut gpu,
            &mut bad_enc,
            &Scene3d::default(),
            ExternalTarget3d {
                texture: a2_tex,
                format: TextureFormat::Rgba8UnormSrgb,
                target_size_px: [a2_w, a2_h],
                viewport_rect_px: [1, 1, 64, 36],
                load_op: TargetLoadOp3d::Load,
            },
        )
        .unwrap_err();
    assert!(
        matches!(
            err_fmt,
            GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.format",
                ..
            }
        ),
        "expected ExternalTarget3d.format error, got {err_fmt:?}"
    );
    let err_oob = renderer
        .encode_to_target(
            &mut gpu,
            &mut bad_enc,
            &Scene3d::default(),
            ExternalTarget3d {
                texture: a2_tex,
                format: TextureFormat::Rgba8Unorm,
                target_size_px: [a2_w, a2_h],
                viewport_rect_px: [3, 1, 64, 36],
                load_op: TargetLoadOp3d::Load,
            },
        )
        .unwrap_err();
    assert!(
        matches!(
            err_oob,
            GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.viewport_rect_px",
                ..
            }
        ),
        "expected ExternalTarget3d.viewport_rect_px error, got {err_oob:?}"
    );
    gpu.try_submit(bad_enc).unwrap();

    let ppm = PixelsPerMeter3d::DEFAULT_32;
    let build_25d_scene = |offset_xy_px: [f64; 2], lamp_scale: f32| -> Scene3d {
        let (cam, proj) = ppm.oblique_camera_from_2d_view(offset_xy_px, 0.0, 36, 1.0);
        let focus_m = ppm.xyh_px_to_yup_meters([offset_xy_px[0], offset_xy_px[1], 0.0]);
        let mut sun =
            directional_light_from_2d_az_el(225.0, 52.0, [1.0, 0.96, 0.90], 1.15, focus_m);
        sun.stabilize_texels = false;
        let lamp = ppm.point_light_from_xyh_px(
            [offset_xy_px[0] + 24.0, offset_xy_px[1] + 20.0, 44.0],
            160.0,
            [1.0, 0.55, 0.18],
            6.0,
            false,
        );
        let mut sphere_mat = Material3d::stylized_banded([0.78, 0.34, 0.26], 4, 0.25, 0.35);
        assert!(matches!(
            sphere_mat.style,
            ShadingStyle3d::StylizedBanded {
                bands: 4,
                wrap_milli: 250
            }
        ));
        sphere_mat.emissive_or_rim = [0.06, 0.02, 0.01];
        Scene3d {
            camera: cam,
            projection: proj,
            sun,
            sky_horizon: [0.08, 0.10, 0.16],
            sky_zenith: [0.04, 0.06, 0.12],
            ground_ambient: [0.08, 0.09, 0.12],
            tonemap_mode: TonemapMode::StylizedCel,
            exposure: 1.0,
            point_lights: vec![lamp],
            global_lamp_scale: lamp_scale,
            stylized_ref_ratio: 0.78,
            stylized_max_gain: 2.5,
            items: vec![
                DrawItem3d {
                    mesh: sphere,
                    position_world: ppm.xyh_px_to_yup_meters([
                        offset_xy_px[0],
                        offset_xy_px[1],
                        38.0,
                    ]),
                    rotation_y_radians: 0.0,
                    scale: [0.42, 0.42, 0.42],
                    material: sphere_mat,
                    casts_shadow: true,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: ground,
                    position_world: ppm.xyh_px_to_yup_meters([
                        offset_xy_px[0],
                        offset_xy_px[1],
                        -5.0,
                    ]),
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::stylized_banded([0.28, 0.42, 0.32], 3, 0.20, 0.0),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let scene_origin = build_25d_scene([0.0, 0.0], 1.0);
    let mut enc_a2 = gpu.create_encoder("route_a2_encode");
    let stats_a2 = renderer
        .encode_to_target(
            &mut gpu,
            &mut enc_a2,
            &scene_origin,
            ExternalTarget3d {
                texture: a2_tex,
                format: TextureFormat::Rgba8Unorm,
                target_size_px: [a2_w, a2_h],
                viewport_rect_px: [1, 1, 64, 36],
                load_op: TargetLoadOp3d::Load,
            },
        )
        .unwrap();
    assert!(stats_a2.forward_draws >= 2);
    gpu.try_submit(enc_a2).unwrap();

    let a2_rgba = gpu.readback_rgba8(a2_tex).unwrap();
    for y in 0..a2_h {
        for x in 0..a2_w {
            let is_border = x == 0 || x + 1 == a2_w || y == 0 || y + 1 == a2_h;
            let idx = usize::try_from((y * a2_w + x) * 4).unwrap();
            let px = [
                a2_rgba[idx],
                a2_rgba[idx + 1],
                a2_rgba[idx + 2],
                a2_rgba[idx + 3],
            ];
            if is_border {
                assert_eq!(
                    px, sentinel,
                    "Route A2 1 px margin texel ({x}, {y}) must stay untouched under TargetLoadOp3d::Load"
                );
            }
        }
    }
    let center_idx = usize::try_from(((1 + 18) * a2_w + (1 + 32)) * 4).unwrap();
    assert_ne!(
        &a2_rgba[center_idx..center_idx + 4],
        &sentinel,
        "Route A2 interior must contain rendered 3D scene"
    );

    // +100 km (`3_200_000 px` at `32 ppm`) 2.5D bridge camera-relative invariance:
    let scene_100km = build_25d_scene([3_200_000.0, -3_200_000.0], 1.0);
    gpu.write_texture_2d(a2_tex, &sentinel_buf).unwrap();
    let mut enc_far = gpu.create_encoder("route_a2_encode_100km");
    renderer
        .encode_to_target(
            &mut gpu,
            &mut enc_far,
            &scene_100km,
            ExternalTarget3d {
                texture: a2_tex,
                format: TextureFormat::Rgba8Unorm,
                target_size_px: [a2_w, a2_h],
                viewport_rect_px: [1, 1, 64, 36],
                load_op: TargetLoadOp3d::Load,
            },
        )
        .unwrap();
    gpu.try_submit(enc_far).unwrap();
    let a2_far_rgba = gpu.readback_rgba8(a2_tex).unwrap();
    assert_eq!(
        a2_rgba, a2_far_rgba,
        "2.5D bridge + StylizedBanded encode_to_target must be bit-identical at +100 km (3.2e6 px)"
    );

    // Prove `global_lamp_scale` (`0.0` vs `1.0` vs `2.0`) modulates local lamp + emissive energy monotonically:
    let eval_luma_sum = |lamp_scale: f32, renderer: &mut Renderer3d, gpu: &mut GpuDevice| -> u64 {
        let sc = build_25d_scene([0.0, 0.0], lamp_scale);
        let mut e = gpu.create_encoder("lamp_scale_eval");
        renderer
            .encode_to_target(
                gpu,
                &mut e,
                &sc,
                ExternalTarget3d {
                    texture: a2_tex,
                    format: TextureFormat::Rgba8Unorm,
                    target_size_px: [a2_w, a2_h],
                    viewport_rect_px: [1, 1, 64, 36],
                    load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
                },
            )
            .unwrap();
        gpu.try_submit(e).unwrap();
        let bytes = gpu.readback_rgba8(a2_tex).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
            .sum()
    };
    let luma_g0 = eval_luma_sum(0.0, &mut renderer, &mut gpu);
    let luma_g1 = eval_luma_sum(1.0, &mut renderer, &mut gpu);
    let luma_g2 = eval_luma_sum(2.0, &mut renderer, &mut gpu);
    assert!(
        luma_g0 < luma_g1 && luma_g1 < luma_g2,
        "global_lamp_scale must monotonically increase local lamp + emissive energy: g0={luma_g0}, g1={luma_g1}, g2={luma_g2}"
    );
    gpu.destroy_texture(a2_tex).unwrap();

    // 2. Route B `96 x 72` letterbox target (`viewport_rect_px = [0, 10, 96, 52]`, `TargetLoadOp3d::Load`)
    //    across `Rgba8Unorm` vs hardware `Rgba8UnormSrgb` for all 3 terminal passes:
    //    (a) Tonemap-only, (b) FXAA, and (c) SelectionOutline!
    let rb_w = 96_u32;
    let rb_h = 72_u32;
    let tex_unorm = gpu
        .create_texture(&TextureDesc {
            label: "route_b_unorm".to_owned(),
            width: rb_w,
            height: rb_h,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let tex_srgb = gpu
        .create_texture(&TextureDesc {
            label: "route_b_srgb".to_owned(),
            width: rb_w,
            height: rb_h,
            mip_levels: 1,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();

    for (mode_name, use_fxaa, use_selection) in [
        ("tonemap_terminal", false, false),
        ("fxaa_terminal", true, false),
        ("selection_outline_terminal", true, true),
    ] {
        let mut mode_scene = build_25d_scene([0.0, 0.0], 1.0);
        mode_scene.fxaa.enabled = use_fxaa;
        mode_scene.selection.enabled = use_selection;
        if use_selection {
            mode_scene.selection.selected_items = vec![0];
            mode_scene.selection.outline_color = [1.0, 0.78, 0.15, 1.0];
        }

        let mut enc_b = gpu.create_encoder("route_b_pair");
        // Clear both targets to pure black letterbox bars first, then encode sub-viewport with `Load`!
        for (lbl, tex) in [("clear_unorm", tex_unorm), ("clear_srgb", tex_srgb)] {
            let clear_desc = RenderPassDesc {
                label: lbl.to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(tex, ClearColor::BLACK)],
                depth_attachment: None,
            };
            enc_b
                .render_pass(&gpu, None, &clear_desc, |_| Ok(()))
                .unwrap();
        }
        gpu.try_submit(enc_b).unwrap();

        for (tex, fmt) in [
            (tex_unorm, TextureFormat::Rgba8Unorm),
            (tex_srgb, TextureFormat::Rgba8UnormSrgb),
        ] {
            let mut e = gpu.create_encoder(mode_name);
            renderer
                .encode_to_target(
                    &mut gpu,
                    &mut e,
                    &mode_scene,
                    ExternalTarget3d {
                        texture: tex,
                        format: fmt,
                        target_size_px: [rb_w, rb_h],
                        viewport_rect_px: [0, 10, 96, 52],
                        load_op: TargetLoadOp3d::Load,
                    },
                )
                .unwrap();
            gpu.try_submit(e).unwrap();
        }

        let px_unorm = gpu.readback_rgba8(tex_unorm).unwrap();
        let px_srgb = gpu.readback_rgba8(tex_srgb).unwrap();

        let mut max_diff = 0_u8;
        let mut lit_interior_pixels = 0_u32;
        for y in 0..rb_h {
            for x in 0..rb_w {
                let idx = usize::try_from((y * rb_w + x) * 4).unwrap();
                let u_px = [
                    px_unorm[idx],
                    px_unorm[idx + 1],
                    px_unorm[idx + 2],
                    px_unorm[idx + 3],
                ];
                let s_px = [
                    px_srgb[idx],
                    px_srgb[idx + 1],
                    px_srgb[idx + 2],
                    px_srgb[idx + 3],
                ];
                if !(10..62).contains(&y) {
                    assert_eq!(
                        u_px,
                        [0, 0, 0, 255],
                        "{mode_name}: Route B letterbox bar at ({x}, {y}) must stay black (unorm)"
                    );
                    assert_eq!(
                        s_px,
                        [0, 0, 0, 255],
                        "{mode_name}: Route B letterbox bar at ({x}, {y}) must stay black (srgb)"
                    );
                } else {
                    if u_px[0] > 40 || u_px[1] > 40 || u_px[2] > 40 {
                        lit_interior_pixels += 1;
                    }
                    for c in 0..4 {
                        max_diff = max_diff.max(u_px[c].abs_diff(s_px[c]));
                    }
                }
            }
        }
        assert!(
            lit_interior_pixels >= 100,
            "{mode_name}: interior must contain lit 3D pixels, got {lit_interior_pixels}"
        );
        assert!(
            max_diff <= 2,
            "{mode_name}: Rgba8Unorm vs Rgba8UnormSrgb must match within <= 2/255 (no double-gamma), got max_diff={max_diff}"
        );
    }

    gpu.destroy_texture(tex_unorm).unwrap();
    gpu.destroy_texture(tex_srgb).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
fn unproject_pixel_depth_3d_exact_at_100km_across_perspective_ortho_and_oblique() {
    use engine_gpu_3d::{
        Camera3d, ProjectionMode3d, decode_depth_u24_rgba8, encode_depth_u24_rgba8,
        unproject_pixel_depth_3d,
    };

    let sky_enc = encode_depth_u24_rgba8(0.42, false);
    assert_eq!(decode_depth_u24_rgba8(sky_enc), (1.0, false));
    let hit_enc = encode_depth_u24_rgba8(0.345_678_9, true);
    let (dec_z, dec_hit) = decode_depth_u24_rgba8(hit_enc);
    assert!(dec_hit);
    assert!((dec_z - 0.345_678_9).abs() < 1.0e-7);

    let cam = Camera3d {
        position_world: [100_000.0, -50_000.0 + 3.0, 100_008.0],
        target_world: [100_000.0, -50_000.0, 100_000.0],
        up: [0.0, 1.0, 0.0],
        fov_y_radians: 45.0_f32.to_radians(),
        near: 0.2,
        far: 120.0,
    };
    let vp_size = [320_u32, 180_u32];
    let aspect = (vp_size[0] as f32) / (vp_size[1] as f32);
    let world_pt = [100_001.25_f64, -49_999.40, 100_001.75];

    for mode in [
        ProjectionMode3d::Perspective,
        ProjectionMode3d::Orthographic {
            vertical_size: 12.0,
        },
        ProjectionMode3d::Oblique2p5d {
            vertical_size: 14.0,
            height_range_meters: 64.0,
        },
    ] {
        let vp = cam.view_proj_camera_relative_with_projection(aspect, mode);
        let rel = cam.relative_position(world_pt);
        let clip = vp * glam::Vec4::new(rel.x, rel.y, rel.z, 1.0);
        let ndc = clip.truncate() / clip.w;
        let px_x = (f64::from(ndc.x) * 0.5 + 0.5) * f64::from(vp_size[0]);
        let px_y = (0.5 - f64::from(ndc.y) * 0.5) * f64::from(vp_size[1]);
        let recovered =
            unproject_pixel_depth_3d([px_x, px_y], vp_size, f64::from(ndc.z), &cam, mode)
                .expect("point inside frustum must unproject");
        for axis in 0..3 {
            let err = (recovered[axis] - world_pt[axis]).abs();
            assert!(
                err < 1.0e-4,
                "mode={mode:?} axis={axis}: +100 km unprojection error {err} m (got {recovered:?}, expected {world_pt:?})"
            );
        }
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D capture and +100 km depth pin proof"
)]
fn live_3d_clean_capture_s1_ring_and_100km_scissored_depth_pin_unprojection() {
    use engine_gpu::CaptureRing;
    use engine_gpu_3d::{
        Camera3d, CaptureMode3d, DebugLine3d, DebugView3d, DrawItem3d, GpuObjectPick3d, Material3d,
        Renderer3d, Renderer3dConfig, Scene3d, generate_box,
    };

    let mut gpu = require_gpu(
        "live_3d_clean_capture_s1_ring_and_100km_scissored_depth_pin_unprojection",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();

    let (vw, vh) = (96_u32, 72_u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: vw,
            height: vh,
            msaa_samples: 1,
            enable_shadows: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            enable_cel_outlines: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    assert_eq!(renderer.viewport_size_px(), [vw, vh]);
    assert!(
        renderer.depth_pin_texture().is_none(),
        "depth_pin_texture must remain unallocated until sample_pin_at_pixel is used"
    );

    // 2.0 x 2.0 x 2.0 box (`half_extents = [1.0, 1.0, 1.0]`) centered at `[100_000.0, 0.0, 100_000.0]`
    // -> front face sits at exact `z = 100_001.0`!
    let box_mesh = renderer
        .upload_mesh(&mut gpu, "s43_pin_box", &generate_box([1.0, 1.0, 1.0]))
        .unwrap();

    let mut scene = Scene3d {
        camera: Camera3d {
            position_world: [100_000.0, 0.0, 100_006.0],
            target_world: [100_000.0, 0.0, 100_000.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.5,
            far: 50.0,
        },
        items: vec![DrawItem3d {
            mesh: box_mesh,
            position_world: [100_000.0, 0.0, 100_000.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([0.18, 0.36, 0.82], 0.0, 0.6),
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };
    // Enable Studio selection outline + X-ray green debug line across center on `DebugView3d::Lit`:
    scene.selection.enabled = true;
    scene.selection.selected_items = vec![0];
    scene.selection.outline_color = [1.0, 0.55, 0.05, 1.0];
    scene.selection.fill_tint = [1.0, 0.50, 0.0, 0.45];
    scene.debug_lines.overlay.push(DebugLine3d {
        start_world: [99_997.0, 0.0, 100_002.0],
        end_world: [100_003.0, 0.0, 100_002.0],
        color: [0.0, 1.0, 0.0, 1.0],
    });
    scene.debug_view = DebugView3d::Lit;

    let cap_tex = Renderer3d::create_capture_target(&mut gpu, [vw, vh], false).unwrap();

    // 1. `CaptureMode3d::CleanTonemapped` (`ADR-0011` `S1` default) suppresses selection outline,
    //    `debug_lines`, and diagnostic `DebugView3d` modes without mutating `scene`!
    let (clean_stats, clean_img) = renderer
        .capture_frame_rgba8(&mut gpu, cap_tex, &scene, CaptureMode3d::CleanTonemapped)
        .unwrap();
    assert!(
        scene.selection.enabled,
        "caller Scene3d must not be mutated"
    );
    assert!(!clean_stats.selection_outline_enabled);
    assert_eq!(clean_stats.debug_line_segments_drawn, 0);

    let (dbg_stats, dbg_img) = renderer
        .capture_frame_rgba8(
            &mut gpu,
            cap_tex,
            &scene,
            CaptureMode3d::WithDebugAndSelection,
        )
        .unwrap();
    assert!(dbg_stats.selection_outline_enabled);
    assert_eq!(dbg_stats.debug_line_segments_drawn, 1);
    assert_ne!(
        clean_img.sha256_hex(),
        dbg_img.sha256_hex(),
        "CleanTonemapped must differ from WithDebugAndSelection when selection/gizmos are active"
    );

    // Also verify `DebugView3d::WorldNormal` is forced back to `DebugView3d::Lit` by `CleanTonemapped`!
    scene.debug_view = DebugView3d::WorldNormal;
    let (_, clean_from_diag) = renderer
        .capture_frame_rgba8(&mut gpu, cap_tex, &scene, CaptureMode3d::CleanTonemapped)
        .unwrap();
    assert_eq!(scene.debug_view, DebugView3d::WorldNormal);
    assert_eq!(clean_from_diag, clean_img);

    // 2. Rolling `CaptureRing` (`encode_and_enqueue_capture`) + lossless PNG decode parity!
    let mut ring = CaptureRing::new(2);
    let (_, enq) = renderer
        .encode_and_enqueue_capture(
            &mut gpu,
            &mut ring,
            cap_tex,
            &scene,
            CaptureMode3d::CleanTonemapped,
            5,
            50,
        )
        .unwrap();
    assert!(enq);
    let completed = ring.flush_ready_blocking(&gpu).unwrap();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].image, clean_img);
    let png = completed[0].image.encode_png_rgba8().unwrap();
    let dec = png::Decoder::new(std::io::Cursor::new(&png));
    let mut rdr = dec.read_info().unwrap();
    let mut decoded = vec![0_u8; rdr.output_buffer_size().unwrap()];
    let pinfo = rdr.next_frame(&mut decoded).unwrap();
    assert_eq!((pinfo.width, pinfo.height), (vw, vh));
    assert_eq!(&decoded[..pinfo.buffer_size()], clean_img.rgba8.as_slice());

    // 3. `sample_pin_at_pixel` at `+100 km`: center `(48, 36)` hits box front face `z = 100_001.0`,
    //    corner `(2, 2)` hits empty sky (`hit_geometry = false, picked_object = None, ndc_depth = 1.0`)!
    let center_pin = renderer
        .sample_pin_at_pixel(&mut gpu, &scene, vw / 2, vh / 2)
        .unwrap()
        .expect("in-bounds pixel must return Some(PinSample3d)");
    assert!(renderer.depth_pin_texture().is_some());
    assert!(center_pin.hit_geometry);
    assert_eq!(
        center_pin.picked_object,
        Some(GpuObjectPick3d::Item { item_index: 0 })
    );
    assert!(
        (center_pin.world_pos_m[0] - 100_000.0).abs() < 0.08
            && (center_pin.world_pos_m[1] - 0.0).abs() < 0.08
            && (center_pin.world_pos_m[2] - 100_001.0).abs() < 0.02,
        "+100 km 3D pin sample must recover front face [100_000.0, 0.0, 100_001.0] accurately, got {:?}",
        center_pin.world_pos_m
    );

    let sky_pin = renderer
        .sample_pin_at_pixel(&mut gpu, &scene, 2, 2)
        .unwrap()
        .unwrap();
    assert!(!sky_pin.hit_geometry);
    assert_eq!(sky_pin.picked_object, None);
    assert!((sky_pin.ndc_depth - 1.0).abs() < 1.0e-6);
    assert!(
        renderer
            .sample_pin_at_pixel(&mut gpu, &scene, vw, vh)
            .unwrap()
            .is_none()
    );

    ring.destroy(&mut gpu);
    gpu.destroy_texture(cap_tex).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D shared-depth +100 km lamp_share MRT and stencil proof"
)]
fn proof_s44_renderer3d_oblique_shared_depth_100km_lamp_share_mrt_stencil_and_4way_occlusion() {
    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTarget, ColorTargetState, ColorWriteMask,
        CompareOp, CullMode, DepthAttachment, DepthState, LoadOp, NegotiationPolicy,
        PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, RenderPipelineExt, ShaderDesc,
        StencilOps, StencilState, StoreOp, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_3d::{
        AlphaMode3d, DrawItem3d, Material3d, PixelsPerMeter3d, PointLight3d, Renderer3d,
        Renderer3dConfig, Scene3d, SharedDepthPhase3d, SharedDepthTarget3d, generate_box,
    };

    let mut gpu = require_gpu(
        "proof_s44_renderer3d_oblique_shared_depth_100km_lamp_share_mrt_stencil_and_4way_occlusion",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();

    let (tw, th) = (98_u32, 74_u32);
    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 64,
            height: 64,
            shadow_map_size: 256,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();

    let color_tex = gpu
        .create_texture(&TextureDesc {
            label: "s44_3d_shared_color".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let share_tex = gpu
        .create_texture(&TextureDesc {
            label: "s44_3d_shared_lamp_share".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let ds_tex = gpu
        .create_texture(&TextureDesc {
            label: "s44_3d_shared_depth_stencil".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();

    // +100 km 2.5D scene origin (`3_200_000 px = 100_000.0 m` at `32 ppm`):
    let ppm = PixelsPerMeter3d::DEFAULT_32;
    let origin_texels = [3_200_000_i64 - 49, 3_200_000_i64 - 37];
    let (camera, projection) =
        ppm.oblique_camera_for_scene_target_2d([tw, th], origin_texels, 1, 1);

    let pillar_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "s44_shared_pillar",
            &generate_box([0.5, 0.75, 0.25]),
        )
        .unwrap();
    let glass_mesh = renderer
        .upload_mesh(
            &mut gpu,
            "s44_shared_glass",
            &generate_box([0.75, 0.75, 0.05]),
        )
        .unwrap();

    let mut glass_mat = Material3d::unlit([0.0, 0.92, 1.0]);
    glass_mat.alpha_mode = AlphaMode3d::Blend;
    glass_mat.opacity = 0.60;

    let scene = Scene3d {
        camera,
        projection,
        items: vec![
            // Opaque crimson stone pillar at `[3_200_000 px, 3_200_000 px, H=24 px]` (`Y = 3_200_000`):
            DrawItem3d {
                mesh: pillar_mesh,
                position_world: ppm.xyh_px_to_yup_meters([3_200_000.0, 3_200_000.0, 24.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.85, 0.12, 0.15], 0.0, 0.7),
                casts_shadow: true,
                skin_joint_base: None,
            },
            // Translucent cyan glass shield 16 px south (`Y = 3_200_016 px > 3_200_000 px`):
            DrawItem3d {
                mesh: glass_mesh,
                position_world: ppm.xyh_px_to_yup_meters([3_200_000.0, 3_200_016.0, 24.0]),
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: glass_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        point_lights: vec![PointLight3d {
            position_world: ppm.xyh_px_to_yup_meters([3_200_000.0, 3_200_018.0, 28.0]),
            color: [1.0, 0.85, 0.55],
            intensity: 14.0,
            radius: 4.0,
            casts_shadow: false,
            ..PointLight3d::default()
        }],
        ..Scene3d::default()
    };

    // Foreground 2D depth-writing card pipeline (`Y = 3_200_032 px > Y_glass = 3_200_016 px`) covering
    // right half (`ndc_x in [0.0..0.45], ndc_y in [-0.45..0.55]`), gated by stencil bit `0x04`!
    let z_front_card = ppm.oblique_depth_ndc_for_xyh_px(
        [3_200_008.0, 3_200_032.0, 24.0],
        [tw, th],
        origin_texels,
        1,
        1,
    );
    let card_sh = gpu
        .create_shader(&ShaderDesc {
            label: "s44_3d_stencil_card_sh".to_owned(),
            wgsl: format!(
                r#"
@vertex
fn vs_mask(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.5, 1.0);
}}
@fragment
fn fs_mask() -> @location(0) vec4<f32> {{
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}}
@vertex
fn vs_card(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(0.0,  0.55),
        vec2<f32>(0.45, 0.55),
        vec2<f32>(0.0, -0.45),
        vec2<f32>(0.0, -0.45),
        vec2<f32>(0.45, 0.55),
        vec2<f32>(0.45,-0.45),
    );
    return vec4<f32>(pos[vi], {z_front_card:.8}, 1.0);
}}
struct CardMrt {{
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
}};
@fragment
fn fs_card() -> CardMrt {{
    return CardMrt(vec4<f32>(0.96, 0.82, 0.08, 1.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
}}
"#
            ),
        })
        .unwrap();
    let stencil_write_pipe = gpu
        .create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: "s44_3d_stencil_write_pipe".to_owned(),
                shader: card_sh,
                vertex_entry: "vs_mask".to_owned(),
                fragment_entry: Some("fs_mask".to_owned()),
                bind_group_layouts: Vec::new(),
                vertex_buffers: Vec::new(),
                color_targets: vec![
                    ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    },
                    ColorTargetState {
                        format: TextureFormat::R8Unorm,
                        blend: BlendMode::Opaque,
                    },
                ],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24PlusStencil8,
                    depth_write: false,
                    depth_compare: CompareOp::Always,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::write_reference(0x04),
                color_write_mask: ColorWriteMask::NONE,
                ..RenderPipelineExt::default()
            },
        )
        .unwrap();
    let card_pipe = gpu
        .create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: "s44_3d_front_card_pipe".to_owned(),
                shader: card_sh,
                vertex_entry: "vs_card".to_owned(),
                fragment_entry: Some("fs_card".to_owned()),
                bind_group_layouts: Vec::new(),
                vertex_buffers: Vec::new(),
                color_targets: vec![
                    ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    },
                    ColorTargetState {
                        format: TextureFormat::R8Unorm,
                        blend: BlendMode::Opaque,
                    },
                ],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24PlusStencil8,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::test_equal(0x04),
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )
        .unwrap();

    let mut enc = gpu.create_encoder("s44_3d_shared_depth_proof");
    // Sub-pass 1: Clear 2D ground to meadow green + lamp_share=0 + depth=1.0 + write stencil 0x04!
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "s44_ground_and_stencil_init".to_owned(),
            color_attachments: vec![
                ColorAttachment::clear_texture(
                    color_tex,
                    ClearColor {
                        r: 0.12,
                        g: 0.62,
                        b: 0.22,
                        a: 1.0,
                    },
                ),
                ColorAttachment::clear_texture(share_tex, ClearColor::TRANSPARENT),
            ],
            depth_attachment: Some(DepthAttachment {
                texture: ds_tex,
                load: LoadOp::Clear(1.0),
                store: StoreOp::Store,
                stencil: Some(StencilOps {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Store,
                }),
            }),
        },
        |rp| {
            rp.set_pipeline(stencil_write_pipe)?;
            rp.set_stencil_reference(0xFF);
            rp.draw(0..3, 0..1);
            Ok(())
        },
    )
    .unwrap();

    let shared_target = SharedDepthTarget3d {
        color: color_tex,
        lamp_share: Some(share_tex),
        depth_stencil: ds_tex,
        target_size_px: [tw, th],
        viewport_rect_px: None,
        scissor_rect_px: None,
        clear_color: None,
        clear_depth: None,
    };

    // Sub-pass 2: 3D `OpaqueAndMask` (`LoadOp::Load` preserves meadow ground & stencil 0x04!).
    let opaque_stats = renderer
        .encode_oblique_shared_depth(
            &mut gpu,
            &mut enc,
            &scene,
            shared_target,
            SharedDepthPhase3d::OpaqueAndMask,
        )
        .unwrap();
    assert_eq!(opaque_stats.forward_draws, 1);
    assert_eq!(opaque_stats.transparent_draws, 0);

    // Sub-pass 3: Stencil-tested (`== 0x04`) foreground 2D gold card on right side (`x >= 49`), writing `z_front_card`!
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "s44_2d_front_card_subpass".to_owned(),
            color_attachments: vec![
                ColorAttachment {
                    target: ColorTarget::Texture(color_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
                ColorAttachment {
                    target: ColorTarget::Texture(share_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            ],
            depth_attachment: Some(DepthAttachment {
                texture: ds_tex,
                load: LoadOp::Load,
                store: StoreOp::Store,
                stencil: Some(StencilOps {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
            }),
        },
        |rp| {
            rp.set_pipeline(card_pipe)?;
            rp.set_stencil_reference(0x04);
            rp.draw(0..6, 0..1);
            Ok(())
        },
    )
    .unwrap();

    // Sub-pass 4: 3D `Transparent` (reuses cached frame state -> `0` redundant shadow draws!).
    let trans_stats = renderer
        .encode_oblique_shared_depth(
            &mut gpu,
            &mut enc,
            &scene,
            shared_target,
            SharedDepthPhase3d::Transparent,
        )
        .unwrap();
    assert_eq!(trans_stats.shadow_draws, 0);
    assert_eq!(trans_stats.forward_draws, 0);
    assert_eq!(trans_stats.transparent_draws, 1);

    gpu.try_submit(enc).unwrap();

    let rgba = gpu.readback_rgba8(color_tex).unwrap();
    let share_r8 = gpu.readback_texture_bytes(share_tex).unwrap();
    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * tw + x) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    let share_at = |x: u32, y: u32| -> u8 { share_r8[(y * tw + x) as usize] };

    // 1. Corner `(6, 6)` keeps untouched 2D meadow green (`LoadOp::Load`, no 3D sky pass!) and `lamp_share == 0`:
    let corner = px(6, 6);
    assert!(
        corner[1] > 140 && corner[0] < 45 && share_at(6, 6) == 0,
        "corner={corner:?}, share={}",
        share_at(6, 6)
    );

    // 2. Left side of 3D pillar `(43, 28)` (`x < 49`, not covered by right-side 2D card) has cyan glass
    //    blended over 3D point-lit crimson pillar AND non-zero `@location(1)` `R8Unorm` `lamp_share`!
    let left_pillar = px(43, 28);
    let left_share = share_at(43, 28);
    assert!(
        left_pillar[2] > 120 && left_pillar[0] > 40 && left_share > 20,
        "+100km shared-depth 3D pillar + glass + lamp_share MRT expected at (43, 28): px={left_pillar:?}, share={left_share}"
    );

    // 3. Right side `(54, 28)` covered by stencil-tested (`0x04`) foreground 2D gold card (`Y = 3_200_032 > Y_glass = 3_200_016`)
    //    must stay pure untinted gold (`R > 230, G > 195, B < 40`), proving stencil preservation AND 3D glass occlusion!
    let right_card = px(54, 28);
    assert!(
        right_card[0] > 230 && right_card[1] > 195 && right_card[2] < 40,
        "stencil-tested foreground 2D card must survive 3D OpaqueAndMask stencil and occlude 3D Transparent glass, got {right_card:?}"
    );

    gpu.destroy_render_pipeline(card_pipe).unwrap();
    gpu.destroy_render_pipeline(stencil_write_pipe).unwrap();
    gpu.destroy_shader(card_sh).unwrap();
    gpu.destroy_texture(ds_tex).unwrap();
    gpu.destroy_texture(share_tex).unwrap();
    gpu.destroy_texture(color_tex).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn proof_s45_adr0011_3d_100km_multiprojection_forward_pin_annotate_diff_and_zip_bundle() {
    use engine_gpu::{
        CaptureAnnotationSpec, CaptureBundleEntry, PinMarkerKind, encode_capture_bundle_zip,
    };
    use engine_gpu_3d::{
        CaptureMode3d, DrawItem3d, GpuObjectPick3d, Material3d, ProjectionMode3d, Renderer3d,
        Renderer3dConfig, Scene3d, generate_box, project_world_aabb_to_viewport_3d,
        project_world_to_pixel_3d, unproject_pixel_depth_3d,
    };

    let mut gpu = require_gpu(
        "proof_s45_adr0011_3d_100km_multiprojection_forward_pin_annotate_diff_and_zip_bundle",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();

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
    let cube_mesh = renderer
        .upload_mesh(&mut gpu, "s45_3d_cube", &generate_box([1.2, 1.2, 1.2]))
        .unwrap();
    let target = Renderer3d::create_capture_target(&mut gpu, [128, 96], true).unwrap();

    for proj in [
        ProjectionMode3d::Perspective,
        ProjectionMode3d::Orthographic {
            vertical_size: 10.0,
        },
        ProjectionMode3d::Oblique2p5d {
            vertical_size: 10.0,
            height_range_meters: 32.0,
        },
    ] {
        let build_at = |offset_m: f64| -> Scene3d {
            let mut s = Scene3d {
                projection: proj,
                ..Scene3d::default()
            };
            s.camera.position_world = [offset_m, 3.0, offset_m + 7.0];
            s.camera.target_world = [offset_m, 1.0, offset_m];
            s.items.push(DrawItem3d {
                mesh: cube_mesh,
                position_world: [offset_m, 1.2, offset_m],
                rotation_y_radians: 0.25,
                scale: [1.0, 1.0, 1.0],
                material: Material3d::pbr([0.88, 0.34, 0.22], 0.1, 0.45),
                casts_shadow: true,
                skin_joint_base: None,
            });
            s
        };

        let s_origin = build_at(0.0);
        let s_100km = build_at(100_000.0);
        let (_, img_0) = renderer
            .capture_frame_rgba8(&mut gpu, target, &s_origin, CaptureMode3d::CleanTonemapped)
            .unwrap();
        let (_, img_far) = renderer
            .capture_frame_rgba8(&mut gpu, target, &s_100km, CaptureMode3d::CleanTonemapped)
            .unwrap();

        let diff = img_far.diff_against(&img_0, 0).unwrap();
        assert_eq!(
            diff.max_channel_abs_diff, 0,
            "3D +100km capture drifted under {proj:?}: {diff:?}"
        );

        let pin = renderer
            .sample_pin_at_pixel(&mut gpu, &s_100km, 64, 48)
            .unwrap()
            .unwrap();
        assert!(pin.hit_geometry);
        assert_eq!(
            pin.picked_object,
            Some(GpuObjectPick3d::Item { item_index: 0 })
        );

        let (proj_px, proj_ndc_z) =
            project_world_to_pixel_3d(pin.world_pos_m, [128, 96], &s_100km.camera, proj).unwrap();
        assert!(
            (proj_px[0] - 64.5).abs() < 1.0e-8
                && (proj_px[1] - 48.5).abs() < 1.0e-8
                && (proj_ndc_z - pin.ndc_depth).abs() < 1.0e-8,
            "3D +100km forward/inverse pin mismatch under {proj:?}: proj=({proj_px:?}, {proj_ndc_z}), pin={pin:?}"
        );
        let back_world =
            unproject_pixel_depth_3d(proj_px, [128, 96], proj_ndc_z, &s_100km.camera, proj)
                .unwrap();
        for (&got, &exp) in back_world.iter().zip(pin.world_pos_m.iter()) {
            assert!((got - exp).abs() < 1.0e-7);
        }

        // Project both the cube AABB and a near-plane-straddling floor AABB (`z` extending behind camera!):
        let cube_aabb = project_world_aabb_to_viewport_3d(
            [100_000.0 - 1.2, 0.0, 100_000.0 - 1.2],
            [100_000.0 + 1.2, 2.4, 100_000.0 + 1.2],
            [128, 96],
            &s_100km.camera,
            proj,
        )
        .unwrap();
        assert!(cube_aabb[0] < 64.5 && cube_aabb[2] > 64.5);

        let straddling_floor_aabb = project_world_aabb_to_viewport_3d(
            [100_000.0 - 50.0, -0.5, 100_000.0 - 50.0],
            [100_000.0 + 50.0, 0.0, 100_000.0 + 50.0],
            [128, 96],
            &s_100km.camera,
            proj,
        )
        .unwrap();
        assert!(
            straddling_floor_aabb[2] > straddling_floor_aabb[0]
                && straddling_floor_aabb[3] > straddling_floor_aabb[1],
            "near-plane-straddling floor AABB failed under {proj:?}: {straddling_floor_aabb:?}"
        );

        let annotated = img_far.annotate_pin(&CaptureAnnotationSpec {
            kind: PinMarkerKind::Point,
            anchor_px: proj_px,
            region_box_px: None,
            hit_aabb_px: Some(cube_aabb),
            foot_contact_px: None,
            badge_text: "DBG-S45-3D | ITEM 0".to_owned(),
        });
        assert_eq!(
            annotated.pixel_rgba8(64, 48),
            img_far.pixel_rgba8(64, 48),
            "3px center gap must remain clean at pinned 3D pixel"
        );
        let heatmap_png = annotated
            .diff_heatmap(&img_far, 0)
            .unwrap()
            .encode_png_rgba8()
            .unwrap();
        let clean_png = img_far.encode_png_rgba8().unwrap();
        let ann_png = annotated.encode_png_rgba8().unwrap();
        let zip = encode_capture_bundle_zip(&[
            CaptureBundleEntry {
                filename: "frame_diff.png",
                bytes: &heatmap_png,
            },
            CaptureBundleEntry {
                filename: "frame_clean.png",
                bytes: &clean_png,
            },
            CaptureBundleEntry {
                filename: "frame_annotated.png",
                bytes: &ann_png,
            },
            CaptureBundleEntry {
                filename: "comment.json",
                bytes: br#"{"id":"DBG-S45-3D","hit":"SceneItem(0)"}"#,
            },
        ])
        .unwrap();
        assert_eq!(
            zip.included_files,
            vec![
                "comment.json",
                "frame_clean.png",
                "frame_annotated.png",
                "frame_diff.png"
            ]
        );
    }

    gpu.destroy_texture(target).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn proof_s46_rolling_profiler_async_timestamps_budget_breach_and_3d_hud_capture() {
    use engine_gpu::{
        AsyncTimestampRing, BudgetBreachKind, ClearColor, FrameBudgetPolicy, HudOverlaySpec,
        RollingFrameProfiler, TextureDesc, TextureFormat, TextureUsage, evaluate_frame_budget,
        render_diagnostics_hud_rgba8,
    };
    use engine_gpu_3d::{
        Camera3d, CaptureMode3d, DrawItem3d, ExternalTarget3d, Material3d, Renderer3d,
        Renderer3dConfig, Scene3d, TargetLoadOp3d, generate_box,
    };

    let mut gpu = require_gpu(
        "proof_s46_rolling_profiler_async_timestamps_budget_breach_and_3d_hud_capture",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);

    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 240,
            height: 135,
            msaa_samples: 1,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "s46_3d_offscreen".to_owned(),
            width: 240,
            height: 135,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let box_h = renderer
        .upload_mesh(&mut gpu, "s46_3d_box", &generate_box([1.8, 1.8, 1.8]))
        .unwrap();

    let mem_before_reset = gpu.memory_stats();
    assert!(mem_before_reset.live_buffer_bytes > 0);
    assert!(mem_before_reset.live_texture_bytes > 0);
    assert!(mem_before_reset.peak_texture_bytes >= mem_before_reset.live_texture_bytes);
    gpu.reset_memory_peaks();
    assert_eq!(
        gpu.memory_stats().peak_texture_bytes,
        gpu.memory_stats().live_texture_bytes
    );

    let scene = Scene3d {
        camera: Camera3d {
            position_world: [0.0, 2.2, 5.5],
            target_world: [0.0, 0.5, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.1,
            far: 100.0,
        },
        items: vec![DrawItem3d {
            mesh: box_h,
            position_world: [0.0, 0.9, 0.0],
            rotation_y_radians: 0.35,
            scale: [1.0, 1.0, 1.0],
            material: Material3d::pbr([0.82, 0.38, 0.24], 0.15, 0.45),
            casts_shadow: true,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    };

    let mut async_ring = AsyncTimestampRing::new(3);
    let mut profiler = RollingFrameProfiler::new(60);
    let mut last_stats = None;
    let mut harvested = Vec::new();

    for frame_i in 0..6_u64 {
        let mut enc = gpu.create_encoder("s46_3d_timed_enc");
        let st = renderer
            .encode_to_target(
                &mut gpu,
                &mut enc,
                &scene,
                ExternalTarget3d {
                    texture: target,
                    format: TextureFormat::Rgba8Unorm,
                    target_size_px: [240, 135],
                    viewport_rect_px: [0, 0, 240, 135],
                    load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
                },
            )
            .unwrap();
        let queued = async_ring.submit_timed_async(&gpu, frame_i, enc).unwrap();
        if !queued {
            harvested.extend(async_ring.flush_blocking(&gpu).unwrap());
        } else {
            harvested.extend(async_ring.poll_completed(&gpu).unwrap());
        }
        last_stats = Some(st);
    }
    harvested.extend(async_ring.flush_blocking(&gpu).unwrap());
    assert!(
        harvested.len() >= 3,
        "AsyncTimestampRing must resolve submitted frames without stalling (got {})",
        harvested.len()
    );
    for (tag, ft) in &harvested {
        profiler.record_frame_timings(ft, Some((tag + 4) * 1_000_000));
    }
    assert_eq!(profiler.history_ns().len(), harvested.len());

    let stats = last_stats.unwrap();
    let total_draws = stats.total_draw_calls();
    assert!(total_draws >= 2);
    let snap = profiler.snapshot_diagnostics(&gpu, Vec::new(), Vec::new(), total_draws);
    assert_eq!(snap.draw_calls_last_frame, total_draws);
    let json = serde_json::to_string(&snap).unwrap();
    let snap_rt: engine_gpu::GpuDiagnosticsSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(snap_rt.state_digest_u64(), snap.state_digest_u64());

    // Strict budget check proves structured actionable breach reporting (`AGENTS.md` Rule #9):
    let mut strict_budget = FrameBudgetPolicy::desktop_60hz();
    strict_budget.max_draw_calls = 1;
    strict_budget.max_vram_bytes = 1_024;
    let strict_rep = evaluate_frame_budget(&snap, &strict_budget);
    assert!(!strict_rep.within_budget);
    assert!(
        strict_rep
            .breaches
            .iter()
            .any(|b| b.code == BudgetBreachKind::DrawCallsExceeded && !b.fix_hint.is_empty())
    );
    assert!(
        strict_rep
            .breaches
            .iter()
            .any(|b| b.code == BudgetBreachKind::VramBytesExceeded && !b.fix_hint.is_empty())
    );

    // Clean 3D capture (`ADR-0011` `S1`) stays 100% HUD-free, while HUD-composited diagnostics image
    // renders the 5x7 HUD + 60-frame sparkline cleanly inside `spec.anchor_px`:
    let (_, clean_3d) = renderer
        .capture_frame_rgba8(&mut gpu, target, &scene, CaptureMode3d::CleanTonemapped)
        .unwrap();
    let mut hud_3d = clean_3d.clone();
    let hud_spec = HudOverlaySpec {
        anchor_px: [8, 8],
        scale: 1,
        show_recording_pill: true,
    };
    render_diagnostics_hud_rgba8(
        &mut hud_3d,
        &snap,
        &profiler.history_ns(),
        &strict_budget,
        &hud_spec,
    );
    assert!(
        hud_3d.diff_against(&clean_3d, 0).unwrap().exact_diff_pixels > 4_000,
        "3D HUD diagnostics overlay must render crisp text, border, and sparkline"
    );
    assert_eq!(
        hud_3d.pixel_rgba8(220, 120),
        clean_3d.pixel_rgba8(220, 120),
        "exterior 3D scene pixel outside HUD rect must stay 0-bit identical"
    );

    async_ring.destroy();
    gpu.destroy_texture(target).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 3D renderer proof"
)]
fn proof_s47_hybrid_2p5d_pin_100km_and_rolling_prv1_capture() {
    use engine_gpu::{
        CaptureRing, DEFAULT_ROLLING_HISTORY_MAX_BYTES, NegotiationPolicy, RollingCaptureHistory,
        TextureDesc, TextureFormat, TextureUsage, build_allowlisted_debug_bundle_zip, sha256_bytes,
    };
    use engine_gpu_3d::{
        CaptureMode3d, DirectionalLight3d, DrawItem3d, GpuObjectPick3d, Material3d,
        PixelsPerMeter3d, Renderer3d, Renderer3dConfig, Scene3d, generate_box,
        generate_ground_plane,
    };

    let mut gpu = require_gpu(
        "proof_s47_hybrid_2p5d_pin_100km_and_rolling_prv1_capture",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);

    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: 240,
            height: 180,
            msaa_samples: 1,
            enable_ssao: false,
            enable_ssr: false,
            enable_bloom: false,
            ..Renderer3dConfig::default()
        },
    )
    .unwrap();
    let floor_mesh = renderer
        .upload_mesh(&mut gpu, "s47_3d_floor", &generate_ground_plane(16.0, 16.0))
        .unwrap();
    // `generate_box(half_extents)`: half_extents `[1.0, 0.75, 1.0]` centered at `y = 0.75` puts
    // the roof top face at `y_up = 1.50 m` (`H = 48.0 px` at `32.0 px/m`)!
    let roof_box = renderer
        .upload_mesh(&mut gpu, "s47_3d_roof_box", &generate_box([1.0, 0.75, 1.0]))
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "s47_3d_capture_target".to_owned(),
            width: 240,
            height: 180,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();

    let ppm = PixelsPerMeter3d::DEFAULT_32;
    let build_scene = |shift_xy_px: [f64; 2]| -> Scene3d {
        // Aim the 2.5D oblique camera so the roof top center `(X = shift_x, Y = shift_y, H = 48 px)`
        // (`plane_px = [shift_x, shift_y - 48.0]`) lands dead-center on viewport pixel `(120, 90)`:
        let view_center_xy_px = [shift_xy_px[0], shift_xy_px[1] - 48.0];
        let (camera, projection) =
            ppm.oblique_camera_from_2d_view(view_center_xy_px, 0.0, 180, 1.0);
        let floor_yup = ppm.xyh_px_to_yup_meters([shift_xy_px[0], shift_xy_px[1], 0.0]);
        let box_yup = ppm.xyh_px_to_yup_meters([shift_xy_px[0], shift_xy_px[1], 24.0]); // center y=0.75m -> top y=1.5m (48 px)
        Scene3d {
            camera,
            projection,
            sun: DirectionalLight3d {
                direction_to_light: [0.45, 0.80, 0.38],
                shadow_focus_world: floor_yup,
                ..DirectionalLight3d::default()
            },
            items: vec![
                DrawItem3d {
                    mesh: floor_mesh,
                    position_world: floor_yup,
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.55, 0.62, 0.52], 0.0, 0.85),
                    casts_shadow: false,
                    skin_joint_base: None,
                },
                DrawItem3d {
                    mesh: roof_box,
                    position_world: box_yup,
                    rotation_y_radians: 0.0,
                    scale: [1.0, 1.0, 1.0],
                    material: Material3d::pbr([0.86, 0.38, 0.24], 0.05, 0.45),
                    casts_shadow: true,
                    skin_joint_base: None,
                },
            ],
            ..Scene3d::default()
        }
    };

    let scene_origin = build_scene([0.0, 0.0]);
    let scene_100km = build_scene([3_200_000.0, 3_200_000.0]); // +100,000 m at 32 px/m!

    let sample_origin = renderer
        .sample_pin_at_pixel(&mut gpu, &scene_origin, 120, 90)
        .unwrap()
        .unwrap();
    let sample_100km = renderer
        .sample_pin_at_pixel(&mut gpu, &scene_100km, 120, 90)
        .unwrap()
        .unwrap();

    let pin_origin = ppm.pin_sample_to_2p5d_px(&sample_origin);
    let pin_100km = ppm.pin_sample_to_2p5d_px(&sample_100km);

    assert!(pin_origin.hit_geometry && pin_100km.hit_geometry);
    assert_eq!(
        pin_origin.picked_object,
        Some(GpuObjectPick3d::Item { item_index: 1 })
    );
    assert_eq!(pin_100km.picked_object, pin_origin.picked_object);
    assert!(
        (pin_origin.world_xyh_px[2] - 48.0).abs() < 0.5,
        "expected H ~= 48.0 px on roof top at origin, got {:?}",
        pin_origin.world_xyh_px
    );
    assert!(
        (pin_100km.world_xyh_px[2] - 48.0).abs() < 0.5,
        "expected H ~= 48.0 px on roof top at +100 km, got {:?}",
        pin_100km.world_xyh_px
    );
    assert!(
        ((pin_100km.world_xyh_px[0] - 3_200_000.0) - pin_origin.world_xyh_px[0]).abs() < 0.05
            && ((pin_100km.world_xyh_px[1] - 3_200_000.0) - pin_origin.world_xyh_px[1]).abs()
                < 0.05
            && (pin_100km.world_xyh_px[2] - pin_origin.world_xyh_px[2]).abs() < 0.05,
        "+100 km hybrid 2.5D pin drifted from origin: origin={:?} far={:?}",
        pin_origin.world_xyh_px,
        pin_100km.world_xyh_px
    );
    assert!(
        (pin_100km.plane_px[0] - pin_100km.world_xyh_px[0]).abs() < 1.0e-9
            && (pin_100km.plane_px[1] - (pin_100km.world_xyh_px[1] - pin_100km.world_xyh_px[2]))
                .abs()
                < 1.0e-9
    );

    // Capture 3 clean 3D frames at +100 km into `CaptureRing` -> `RollingCaptureHistory` -> `PRV1` -> `.zip`:
    let mut ring = CaptureRing::new(3);
    let mut history = RollingCaptureHistory::new(DEFAULT_ROLLING_HISTORY_MAX_BYTES, 900).unwrap();
    for i in 0..3_u64 {
        let (_, queued) = renderer
            .encode_and_enqueue_capture(
                &mut gpu,
                &mut ring,
                target,
                &scene_100km,
                CaptureMode3d::CleanTonemapped,
                i,
                i,
            )
            .unwrap();
        assert!(queued);
        for cap in ring.flush_ready_blocking(&gpu).unwrap() {
            history.push_completed(&cap, i * 33_333_333).unwrap();
        }
    }
    assert_eq!(history.frame_count(), 3);
    assert!(history.used_bytes() < 24 * 1024 * 1024);

    let prv1 = history.encode_prv1_segment().unwrap();
    let decoded = RollingCaptureHistory::decode_prv1_segment(&prv1).unwrap();
    assert_eq!(decoded.len(), 3);
    let clean_3d = history.decode_frame(2).unwrap();
    assert_eq!(sha256_bytes(&clean_3d.rgba8), decoded[2].raw_rgba8_sha256);

    let clean_png = clean_3d.encode_png_rgba8().unwrap();
    let (zip_bytes, refs) = build_allowlisted_debug_bundle_zip(&[
        (
            "comment.json",
            br#"{"pin_space":"world_25d_oblique"}"#,
            None,
        ),
        ("frame_clean.png", &clean_png, None),
        ("rolling_clip.prv1", &prv1, None),
    ])
    .unwrap();
    assert_eq!(&zip_bytes[..4], b"PK\x03\x04");
    assert_eq!(refs.len(), 3);

    ring.destroy(&mut gpu);
    gpu.destroy_texture(target).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);
}
