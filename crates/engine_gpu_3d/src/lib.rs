//! Standalone lean Clustered Forward+ 3D proof built exclusively on `engine_gpu`.
//!
//! **Zero direct `wgpu` dependency:** this crate proves `engine_gpu`'s safe generational
//! handle boundary can drive a real Clustered Forward+ 3D renderer supporting:
//! - **Camera-relative `f64` world coordinates:** large world shifts (e.g. `+100_000.0` m)
//!   produce bit-identical GPU transforms and frames.
//! - **Dual-tier 3D froxel light clustering (`8 x 4 x 8 = 256` clusters):**
//!   - `Tier1WebGpuCore+` (Vulkan / Browser WebGPU): `@compute @workgroup_size(64)` light
//!     culling writing `var<storage, read_write>` consumed directly by the Forward+ pass.
//!   - `Tier0WebGl2Compat` (GL / Browser WebGL2): identical CPU froxel culling uploaded via
//!     `var<uniform>` so WebGL2 remains a genuine fallback without capping modern tiers.
//! - **Textured Normal-Mapped PBR + Cel-Banded shading across all 3 `TextureTable` lowerings:**
//!   - Procedural or custom Albedo + Tangent-Space Normal + ORM (Occlusion/Roughness/Metallic)
//!     maps driven through `engine_gpu::TextureTable`: `NativeBindingArray` binds all material
//!     textures in 1 bind-group switch on `Tier3NativeModern`, while `WebGpuBounded` and
//!     `CompatBatched` lower identically on WebGPU/WebGL2/GL.
//! - **Hardened zero-dependency glTF 2.0 `.glb` importer/encoder + GPU skeletal skinning:**
//!   - Linear-blend skinning (`MAX_JOINTS_3D = 64`) deforms vertices, normals, and tangents
//!     identically across directional shadow depth, Forward+ PBR+Cel, and Cel ink outlines.
//!   - Deterministic TRS + quaternion SLERP skeletal keyframe playback (`Skeleton3d`, `AnimationClip3d`).
//! - **Negotiated MSAA 4× HDR Forward Resolve:** automatically resolves 4× multisampled
//!   `Rgba16Float` HDR into single-sample HDR for Bloom + Tonemap when `max_msaa_samples_hdr >= 4`.
//! - **Coarse removable `RenderFeature` plugins (`RenderFeatureRegistry`):**
//!   - [`DirectionalShadow3dFeature`], [`CelOutline3dFeature`], [`HdrBloom3dFeature`].
//! - **Live [`DebugView3d`] modes:** `Lit`, `Albedo`, `WorldNormal`, `ClusterHeatmap`, `ShadowFactor`.

#![forbid(unsafe_code)]
#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

pub mod bridge25d;
pub mod camera3d;
pub mod capture3d;
pub mod cluster;
pub mod culling;
pub mod debris3d;
pub mod debug_lines;
pub mod decals;
pub mod destruction_fx3d;
pub mod dof_fxaa;
pub mod fog3d;
pub mod foliage3d;
pub mod geometry;
pub mod gltf_glb;
pub mod ibl;
pub mod lut3d;
pub mod morph;
pub mod particles3d;
pub mod picking;
pub mod point_shadows;
pub mod renderer3d;
pub mod selection3d;
pub mod skinning;
pub mod sky3d;
pub mod spot_shadows;
pub mod ssao;
pub mod ssr;
pub mod terrain;
pub mod textures;
pub mod volumetric;
pub mod water3d;

pub use bridge25d::{
    HybridPin2p5d, PixelsPerMeter3d, XYH_YUP_REFLECTION_MATRIX_3D, directional_light_from_2d_az_el,
    quat_xyh_to_yup, quat_yup_to_xyh,
};
pub use camera3d::{
    Camera3d, DirectionalLight3d, Fog3dSettings, OBLIQUE_HEIGHT_RANGE_3D, PointLight3d,
    ProjectionMode3d, SpotLight3d, normal_matrix_from_model, oblique_view_proj_xyh,
    oblique_view_proj_yup_meters,
};
pub use capture3d::{
    CaptureMode3d, PinSample3d, decode_depth_u24_rgba8, decode_pin_sample_rgba8_3d,
    encode_depth_u24_rgba8, project_world_aabb_to_viewport_3d, project_world_to_pixel_3d,
    unproject_pixel_depth_3d,
};
pub use cluster::{
    CLUSTER_COUNT, CLUSTER_CULL_COMPUTE_WGSL, CLUSTER_PACKED_VEC4S, CLUSTER_X, CLUSTER_Y,
    CLUSTER_Z, ClusterCullUniform3d, ClusterMasks3d, MAX_POINT_LIGHTS_3D, PointLightGpu3d,
    PointLightTable3d, assign_clusters_cpu, assign_clusters_cpu_with_projection, cluster_index,
    cluster_view_aabb_with_mode,
};
pub use culling::{
    CullObjectGpu3d, CullObjectTable3d, DEFAULT_HIZ_DEPTH_BIAS, FRUSTUM_CULL_COMPUTE_WGSL,
    FrustumCullUniform3d, FrustumPlanes3d, HIZ_BASE_DIM, HIZ_BUFFER_SIZE_BYTES,
    HIZ_BUILD_COMPUTE_WGSL, HIZ_LEVEL_COUNT, HIZ_LEVEL_DIMS, HIZ_LEVEL_OFFSETS, HIZ_TOTAL_TEXELS,
    HiZBuildUniform3d, HiZPyramid3d, IndirectBatch3d, MAX_CULL_OBJECTS_3D, cull_objects_cpu,
    cull_objects_with_hiz_cpu, world_bounding_sphere_from_model, world_bounding_sphere_skinned,
};
pub use debris3d::{
    BlastPush3d, Chunk3Input3d, DEBRIS_PICK_BATCH_BASE_3D, DEFAULT_ANALYSIS_UNITS_PER_TICK_3D,
    DEFAULT_BLAST_PUSH_3D, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisClass3d,
    DebrisDrawBucket3d, DebrisMaterialEntry3d, DebrisPrepareReport3d, DestructionPreset3d,
    DestructionPresetBudgets3d, MAX_BLAST_SPEED_MPS_3D, MAX_DEBRIS_BUCKETS_3D,
    MAX_DEBRIS_CHUNKS_3D, MAX_DEBRIS_MATERIAL_SLOTS_3D, MULTIPLAYER_SAFE_BODIES_3D, PieceKey,
    PieceState3d, SAG_DRAW_M_3D, WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_3D, debug_piece_colour_rgba8,
    generate_fractured_chunk_lod0, generate_fractured_chunk_lod1,
    generate_reference_collapse_chunks, srgb_u8_to_linear_f32, stress_tint_linear_rgb,
    stress_tint_rgba8,
};
pub use debug_lines::{
    DEBUG_LINES_WGSL, DebugLine3d, DebugLineVertex3d, DebugLines3d, MAX_DEBUG_LINE_SEGMENTS,
    SkeletonDebugStyle3d,
};
pub use decals::{
    DECAL_3D_WGSL, Decal3d, DecalBatch3d, DecalBlend3d, DecalGpu3d, DecalPassUniform3d,
    DecalShape3d, DecalTable3d, MAX_DECALS_3D, decal_unit_cube_geometry,
};
pub use destruction_fx3d::{
    COSMETIC_FX_TICK_SECONDS, CosmeticFxBudget3d, CosmeticFxPool3d, DamageKind3d,
    EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D, FX_JOURNAL_FORMAT_VERSION_3D, FX_JOURNAL_MAGIC_3D,
    FxEventContext3d, FxIngestReport3d, FxJournalEvent3d, FxJournalWireError3d,
    MAX_FX_JOURNAL_EVENTS_3D, MAX_FX_JOURNAL_ISLAND_PIECES_3D, MaterialPreset3d,
    cosmetic_fx_golden_digest, decode_fx_journal_pdj1, encode_fx_journal_pdj1,
};
pub use dof_fxaa::{
    DOF_BOKEH_3D_WGSL, DOF_PREPASS_3D_WGSL, DOF_PREPASS_BINDING_ARRAY_3D_WGSL,
    DepthOfField3dSettings, DofUniform3d, FXAA_3D_WGSL, Fxaa3dSettings, FxaaUniform3d,
};
pub use fog3d::{
    HeightFogEvalParams3d, HeightFogSample3d, HeightFogSettings3d,
    compute_base_fog_inscatter_linear, evaluate_exponential_height_fog_cpu,
    expm1_neg_abs_over_abs_3d, linear_channel_to_srgb_3d, srgb_channel_to_linear_3d,
};
pub use foliage3d::{
    FOLIAGE_3D_WGSL, FoliageField3d, FoliageInstance3d, FoliageInstanceGpu3d,
    FoliageScatterConfig3d, FoliageUniform3d, FoliageVertex3d, MAX_FOLIAGE_INSTANCES_3D,
    generate_grass_tuft_mesh_3d,
};
pub use geometry::{MeshData3d, Vertex3d, generate_box, generate_ground_plane, generate_uv_sphere};
pub use gltf_glb::{
    GlbAsset3d, GlbError, GlbImageRgba8, GlbMaterialTextures3d, GlbNode3d, GlbPrimitive3d,
    GlbSceneInstance3d, GlbSceneMeshInput, GlbSceneNodeInput, MAX_GLB_ANIM_CHANNELS,
    MAX_GLB_ANIM_KEYFRAMES, MAX_GLB_ANIMATIONS, MAX_GLB_BYTES, MAX_GLB_IMAGE_BYTES,
    MAX_GLB_IMAGE_DIM, MAX_GLB_IMAGES, MAX_GLB_INDICES, MAX_GLB_JSON_BYTES, MAX_GLB_NODES,
    MAX_GLB_PRIMITIVES, MAX_GLB_SCENE_DEPTH, MAX_GLB_SCENE_INSTANCES, MAX_GLB_TOTAL_ANIM_KEYFRAMES,
    MAX_GLB_TOTAL_IMAGE_BYTES, MAX_GLB_TOTAL_INDICES, MAX_GLB_TOTAL_MORPH_DELTAS,
    MAX_GLB_TOTAL_VERTICES, MAX_GLB_VERTICES, encode_glb, encode_glb_scene,
    encode_glb_with_morph_targets, encode_glb_with_pbr_and_emissive_textures,
    encode_glb_with_textures, is_mirrored_winding, parse_glb,
};
pub use ibl::{
    BRDF_LUT_DIM, BrdfLut3d, PREFILTER_ENV_BASE_DIM, PREFILTER_ENV_COMPUTE_WGSL,
    PREFILTER_ENV_FRAG_WGSL, PREFILTER_ENV_MIP_LEVELS, PREFILTER_ENV_ROW_STRIDE_TEXELS,
    PROBE_FACE_TO_OCT_WGSL, PrefilterIblReport3d, PrefilterIblUniform3d, PrefilteredEnvMap3d,
    ProbeCapture3dConfig, ProbeCaptureReport3d, ProbeStitchUniform3d, ShIrradianceL2,
    cube_face_cameras_3d, decode_hdr_reinhard_f32, encode_hdr_reinhard_u8, oct_decode_dir,
    oct_encode_dir,
};
pub use lut3d::{
    COLOR_LUT_DIM_3D, COLOR_LUT_STRIP_BYTES_3D, COLOR_LUT_STRIP_HEIGHT_3D,
    COLOR_LUT_STRIP_WIDTH_3D, ColorLut3d, ColorLutError3d, ColorLutPreset3d, MAX_CUBE_LUT_BYTES_3D,
    MAX_CUBE_LUT_DIM_3D,
};
pub use morph::{
    MAX_MORPH_TARGETS_3D, MorphClip3d, MorphMesh3d, MorphTarget3d, MorphWeightKeyframe3d,
};
pub use particles3d::{
    BILLBOARD_3D_WGSL, Billboard3d, BillboardBatch3d, BillboardBlend3d, BillboardOrientation3d,
    BillboardShape3d, BillboardVertex3d, MAX_BILLBOARD_QUADS_3D, Particle3d,
    ParticleEmitter3dConfig, ParticlePool3d, RibbonTrail3d, TrailPoint3d,
};
pub use picking::{
    ANALYTIC_TRIANGLE_INDEX, Aabb3d, MeshCollider3d, PickTarget3d, Ray3d, RayHit3d, ScenePickHit3d,
    pick_scene_3d, pick_scene_all_3d, pick_scene_all_with_debris_3d, pick_scene_with_debris_3d,
    ray_intersect_aabb_local, ray_intersect_mesh, ray_intersect_mesh_quat,
    ray_intersect_mesh_rot_scale, ray_intersect_plane, ray_intersect_sphere,
    ray_intersect_triangle_local,
};
pub use point_shadows::{
    MAX_SHADOW_POINT_LIGHTS_3D, POINT_SHADOW_ATLAS_HEIGHT_3D, POINT_SHADOW_ATLAS_WIDTH_3D,
    POINT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL, POINT_SHADOW_CUTOUT_BOUNDED_WGSL,
    POINT_SHADOW_DEPTH_WGSL, POINT_SHADOW_TILE_DIM_3D, POINT_SHADOW_TOTAL_TILES_3D,
    PointShadowFaceUniform3d, PointShadowTable3d, point_light_cube_face_view_projs,
    point_light_shadow_clip_planes, point_shadow_analytic_face_uv_depth,
};
pub use renderer3d::{
    AlphaMode3d, BLOOM_BLUR_WGSL, BLOOM_EXTRACT_WGSL, BloomUniform3d, CEL_OUTLINE_WGSL,
    CelOutline3dFeature, CoreForwardPlus3dFeature, DebugView3d, DirectionalShadow3dFeature,
    DrawItem3d, EXPECTED_CROSS_WIDTH_DIGEST, EmissiveTextureMap3d, ExternalTarget3d,
    FORWARD_PLUS_BINDING_ARRAY_WGSL, FORWARD_PLUS_STORAGE_WGSL, FORWARD_PLUS_UNIFORM_WGSL,
    Frame3dStats, FrameUniform3d, HdrBloom3dFeature, InstanceGpu3d, InstancedBatch3d,
    MAX_OBJECTS_3D, Material3d, MaterialTexturesHandle3d, MeshHandle3d, MeshInstance3d,
    ObjectTable3d, ObjectUniform3d, PostFx3dSettings, Renderer3d, Renderer3dConfig,
    SHADOW_CUTOUT_BINDING_ARRAY_WGSL, SHADOW_CUTOUT_BOUNDED_WGSL, SKY_WGSL, Scene3d,
    ShadingStyle3d, ShadowCascadeUniform3d, SharedDepthPhase3d, SharedDepthTarget3d, SkyUniform3d,
    TargetLoadOp3d, Tonemap3dFeature, TonemapMode, TonemapUniform3d, Transform3dOverride,
    cross_width_golden_digest, is_model_mirrored_3d,
};
pub use selection3d::{
    GpuObjectPick3d, OBJECT_ID_3D_WGSL, OBJECT_ID_BINDING_ARRAY_3D_WGSL, ObjectIdPassUniform3d,
    SELECTION_OUTLINE_3D_WGSL, SelectionOutline3dSettings, SelectionOutlineUniform3d,
    decode_object_id_rgba8, encode_debris_id_rgba8, encode_debris_id_rgba8_with_selection,
    encode_instance_id_rgba8, encode_item_id_rgba8,
};
pub use skinning::{
    AnimationBlender3d, AnimationClip3d, AnimationLayer3d, BlendLayerMode3d, FabrikIk3d,
    FabrikIkResult3d, Joint3d, JointChannel3d, JointTransform3d, MAX_JOINTS_3D, Skeleton3d,
    SkinPalette3d, TrackInterpolation3d, TwoBoneIk3d, TwoBoneIkResult3d, apply_additive_pose,
    blend_poses, generate_articulated_pillar, pack_joint_indices, pack_joint_weights,
    solve_fabrik_ik, solve_two_bone_ik,
};
pub use sky3d::SkyAtmosphere3d;
pub use spot_shadows::{
    MAX_SHADOW_SPOT_LIGHTS_3D, SPOT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL,
    SPOT_SHADOW_CUTOUT_BOUNDED_WGSL, SPOT_SHADOW_DEPTH_WGSL, SPOT_SHADOW_TILE_DIM_3D,
    SpotShadowSlotUniform3d, SpotShadowTable3d, spot_light_view_proj_camera_relative,
};
pub use ssao::{
    SSAO_BLUR_WGSL, SSAO_OCCLUSION_WGSL, SSAO_PREPASS_WGSL, Ssao3dFeature, SsaoBlurUniform3d,
    SsaoUniform3d,
};
pub use ssr::{SSR_PREPASS_WGSL, SSR_TRACE_WGSL, Ssr3dFeature, SsrUniform3d};
pub use terrain::{Heightfield3d, MAX_TERRAIN_DIM, TerrainChunkConfig3d, TerrainError};
pub use textures::{
    MAX_NORMAL_MAP_DIM_3D, PbrTextureSet, generate_brushed_stone_textures,
    generate_painted_cel_textures, generate_riveted_metal_textures, heightfield_to_normal_rgba8,
};
pub use volumetric::{
    MAX_VOLUMETRIC_STEPS_3D, MIN_VOLUMETRIC_STEPS_3D, VOLUMETRIC_COMPOSITE_3D_WGSL,
    VOLUMETRIC_RAYMARCH_3D_WGSL, VolumetricCompositeUniform3d, VolumetricLight3dSettings,
    VolumetricRaymarchUniform3d,
};
pub use water3d::{
    MAX_WATER_PLANES_3D, WATER_3D_GRID_SEGMENTS, WATER_3D_WGSL, Water3dUniform, WaterPlane3d,
    WaterWave3d, generate_water_grid_3d,
};
