//! Standalone Clustered Forward+ 3D renderer (Clean PBR + Cel-Banded) over `engine_gpu`.
//!
//! Uses ZERO direct `wgpu` types. Registers:
//! - [`CoreForwardPlus3dFeature`] (non-removable core Forward+ cluster + HDR + tonemap pipeline)
//! - [`DirectionalShadow3dFeature`] (removable 2x2 PCF directional shadow-map pass)

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindingKind, BindingResource, BlendMode, BufferHandle, BufferRingDesc,
    BufferUsage, ClearColor, ColorAttachment, ColorTarget, ColorTargetState, CompareOp,
    CompiledFeaturePlan, ComputePipelineDesc, ComputePipelineHandle, CullMode, DeclaredPass,
    DeclaredTarget, DepthAttachment, DepthBias, DepthState, DynamicBufferRing, FeatureManifest,
    FeatureStatus, FilterMode, FrameEncoder, FrameTimings, FrontFace, GpuDevice, GpuError, GpuTier,
    IndexFormat, LoadOp, MipFilterMode, PassKind, PrimitiveTopology, RenderFeature,
    RenderFeatureRegistry, RenderPassDesc, RenderPipelineDesc, RenderPipelineExt,
    RenderPipelineHandle, ResourceTableMode, SamplerDesc, SamplerHandle, ShaderDesc, ShaderHandle,
    ShaderStages, StoreOp, SurfaceFrame, TextureDesc, TextureFormat, TextureHandle,
    TextureSlotHandle, TextureTable, TextureTableDesc, TextureUsage, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStepMode, generate_rgba8_mip_chain,
};
use glam::{DVec4, Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::{
    Camera3d, DirectionalLight3d, Fog3dSettings, PointLight3d, ProjectionMode3d, SpotLight3d,
    f64_to_f32_camera_rel, normal_matrix_from_model,
};
use crate::cluster::{
    CLUSTER_COUNT, CLUSTER_CULL_COMPUTE_WGSL, CLUSTER_X, CLUSTER_Y, CLUSTER_Z,
    ClusterCullUniform3d, ClusterMasks3d, MAX_POINT_LIGHTS_3D, PointLightGpu3d, PointLightTable3d,
    assign_clusters_cpu, assign_clusters_cpu_with_projection,
};
use crate::culling::{
    CullObjectGpu3d, CullObjectTable3d, DEFAULT_HIZ_DEPTH_BIAS, FRUSTUM_CULL_COMPUTE_WGSL,
    FrustumCullUniform3d, FrustumPlanes3d, HIZ_BASE_DIM, HIZ_BUILD_COMPUTE_WGSL, HIZ_LEVEL_DIMS,
    HIZ_LEVEL_OFFSETS, HIZ_TOTAL_TEXELS, HiZBuildUniform3d, IndirectBatch3d, cull_objects_cpu,
    world_bounding_sphere_from_model, world_bounding_sphere_skinned,
};
use crate::debris3d::{
    DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisDrawBucket3d,
    DebrisMaterialEntry3d, DebrisPrepareReport3d, MAX_DEBRIS_BUCKETS_3D, MAX_DEBRIS_CHUNKS_3D,
    MAX_DEBRIS_MATERIAL_SLOTS_3D,
};
use crate::debug_lines::{
    DEBUG_LINES_WGSL, DebugLineVertex3d, DebugLines3d, MAX_DEBUG_LINE_SEGMENTS,
};
use crate::decals::{
    DECAL_3D_WGSL, DecalBatch3d, DecalBlend3d, DecalPassUniform3d, DecalShape3d, DecalTable3d,
    MAX_DECALS_3D, decal_unit_cube_geometry,
};
use crate::dof_fxaa::{
    DOF_BOKEH_3D_WGSL, DOF_PREPASS_3D_WGSL, DOF_PREPASS_BINDING_ARRAY_3D_WGSL,
    DepthOfField3dSettings, DofUniform3d, FXAA_3D_WGSL, Fxaa3dSettings, FxaaUniform3d,
};
use crate::foliage3d::{
    FOLIAGE_3D_WGSL, FoliageField3d, FoliageInstanceGpu3d, FoliageUniform3d, FoliageVertex3d,
    MAX_FOLIAGE_INSTANCES_3D, generate_grass_tuft_mesh_3d,
};
use crate::geometry::{MeshData3d, Vertex3d};
use crate::gltf_glb::{GlbAsset3d, GlbImageRgba8};
use crate::ibl::{
    BRDF_LUT_DIM, BrdfLut3d, PREFILTER_ENV_BASE_DIM, PREFILTER_ENV_COMPUTE_WGSL,
    PREFILTER_ENV_FRAG_WGSL, PREFILTER_ENV_MIP_LEVELS, PREFILTER_ENV_ROW_STRIDE_TEXELS,
    PROBE_FACE_TO_OCT_WGSL, PrefilterIblReport3d, PrefilterIblUniform3d, PrefilteredEnvMap3d,
    ProbeCapture3dConfig, ProbeCaptureReport3d, ProbeStitchUniform3d, ShIrradianceL2,
    cube_face_cameras_3d,
};
use crate::lut3d::{COLOR_LUT_STRIP_HEIGHT_3D, COLOR_LUT_STRIP_WIDTH_3D, ColorLut3d};
use crate::particles3d::{
    BILLBOARD_3D_WGSL, BillboardBatch3d, BillboardVertex3d, MAX_BILLBOARD_QUADS_3D,
};
use crate::point_shadows::{
    MAX_SHADOW_POINT_LIGHTS_3D, POINT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL,
    POINT_SHADOW_CUTOUT_BOUNDED_WGSL, POINT_SHADOW_DEPTH_WGSL, POINT_SHADOW_TILE_DIM_3D,
    POINT_SHADOW_TOTAL_TILES_3D, PointShadowFaceUniform3d, PointShadowTable3d,
    point_light_cube_face_view_projs, point_light_shadow_clip_planes,
};
#[cfg(not(target_family = "wasm"))]
use crate::selection3d::{GpuObjectPick3d, decode_object_id_rgba8};
use crate::selection3d::{
    OBJECT_ID_3D_WGSL, OBJECT_ID_BINDING_ARRAY_3D_WGSL, ObjectIdPassUniform3d,
    SELECTION_OUTLINE_3D_WGSL, SelectionOutline3dSettings, SelectionOutlineUniform3d,
};
use crate::skinning::SkinPalette3d;
use crate::sky3d::SkyAtmosphere3d;
use crate::spot_shadows::{
    MAX_SHADOW_SPOT_LIGHTS_3D, SPOT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL,
    SPOT_SHADOW_CUTOUT_BOUNDED_WGSL, SPOT_SHADOW_DEPTH_WGSL, SPOT_SHADOW_TILE_DIM_3D,
    SpotShadowSlotUniform3d, SpotShadowTable3d, spot_light_view_proj_camera_relative,
};
use crate::ssao::{
    SSAO_BLUR_WGSL, SSAO_OCCLUSION_WGSL, SSAO_PREPASS_WGSL, Ssao3dFeature, SsaoBlurUniform3d,
    SsaoUniform3d,
};
use crate::ssr::{SSR_PREPASS_WGSL, SSR_TRACE_WGSL, Ssr3dFeature, SsrUniform3d};
use crate::textures::PbrTextureSet;
use crate::volumetric::{
    VOLUMETRIC_COMPOSITE_3D_WGSL, VOLUMETRIC_RAYMARCH_3D_WGSL, VolumetricCompositeUniform3d,
    VolumetricLight3dSettings, VolumetricRaymarchUniform3d,
};
use crate::water3d::{
    MAX_WATER_PLANES_3D, WATER_3D_GRID_SEGMENTS, WATER_3D_WGSL, Water3dUniform, WaterPlane3d,
    generate_water_grid_3d,
};

/// Maximum renderable mesh instances per frame in [`ObjectTable3d`] (`13,312` bytes UBO).
pub const MAX_OBJECTS_3D: u32 = 64;

/// Physical slot capacity of the 3D material [`TextureTable`] (slot 0 reserved for error texture).
const MATERIAL_TEXTURE_TABLE_SLOTS: u32 = 32;

/// Core Forward+ 3D render feature (required, non-removable).
#[derive(Debug, Default, Clone, Copy)]
pub struct CoreForwardPlus3dFeature;

impl RenderFeature for CoreForwardPlus3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "core_forward_plus_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: false,
            fallback_description:
                "uses @compute froxel culling + Rgba16Float HDR on Tier1+ and CPU/uniform culling + scaled HDR fallback on Tier0"
                    .to_owned(),
            declared_targets: vec![
                DeclaredTarget {
                    name: "hdr_color_3d".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                },
                DeclaredTarget {
                    name: "scene_depth_3d".to_owned(),
                    format: TextureFormat::Depth24Plus,
                    external: false,
                },
            ],
            declared_passes: vec![
                DeclaredPass {
                    name: "cluster_cull_compute_3d".to_owned(),
                    kind: PassKind::Compute,
                    required_tier: GpuTier::Tier1WebGpuCore,
                    requires_compute: true,
                    requires_storage_buffers: true,
                    fallback_pass: Some("cluster_cull_cpu_3d".to_owned()),
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "cluster_cull_cpu_3d".to_owned(),
                    kind: PassKind::Transfer,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "frustum_cull_compute_3d".to_owned(),
                    kind: PassKind::Compute,
                    required_tier: GpuTier::Tier1WebGpuCore,
                    requires_compute: true,
                    requires_storage_buffers: true,
                    fallback_pass: Some("frustum_cull_cpu_3d".to_owned()),
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "frustum_cull_cpu_3d".to_owned(),
                    kind: PassKind::Transfer,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "forward_plus_hdr_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    outputs: vec!["hdr_color_3d".to_owned(), "scene_depth_3d".to_owned()],
                    ..DeclaredPass::default()
                },
            ],
            ..FeatureManifest::default()
        }
    }
}

/// Required terminal HDR -> sRGB LDR tonemap feature (`TonemapPass`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Tonemap3dFeature;

impl RenderFeature for Tonemap3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "tonemap_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: false,
            fallback_description: "resolves HDR or scaled SDR scene into sRGB LDR".to_owned(),
            declared_targets: vec![DeclaredTarget {
                name: "ldr_color_3d".to_owned(),
                format: TextureFormat::Rgba8Unorm,
                external: false,
            }],
            declared_passes: vec![DeclaredPass {
                name: "tonemap_ldr_3d".to_owned(),
                kind: PassKind::Render,
                required_tier: GpuTier::Tier0WebGl2Compat,
                inputs: vec!["hdr_color_3d".to_owned()],
                outputs: vec!["ldr_color_3d".to_owned()],
                ..DeclaredPass::default()
            }],
            ..FeatureManifest::default()
        }
    }
}

/// Removable directional shadow-map render feature (`Depth24Plus` + hardware 2x2 PCF).
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectionalShadow3dFeature;

impl RenderFeature for DirectionalShadow3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "directional_shadow_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description: "disables directional cast shadows cleanly".to_owned(),
            declared_targets: vec![DeclaredTarget {
                name: "shadow_map_3d".to_owned(),
                format: TextureFormat::Depth24Plus,
                external: false,
            }],
            declared_passes: vec![DeclaredPass {
                name: "shadow_depth_3d".to_owned(),
                kind: PassKind::Render,
                required_tier: GpuTier::Tier0WebGl2Compat,
                outputs: vec!["shadow_map_3d".to_owned()],
                optional: true,
                ..DeclaredPass::default()
            }],
            ..FeatureManifest::default()
        }
    }
}

/// Removable stylized inverted-hull (`CullMode::Front`) ink outline pass for Cel materials.
#[derive(Debug, Default, Clone, Copy)]
pub struct CelOutline3dFeature;

impl RenderFeature for CelOutline3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "cel_outline_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description: "disables inverted-hull cel ink outlines cleanly".to_owned(),
            declared_targets: Vec::new(),
            declared_passes: vec![DeclaredPass {
                name: "cel_outline_3d".to_owned(),
                kind: PassKind::Render,
                required_tier: GpuTier::Tier0WebGl2Compat,
                outputs: vec!["hdr_color_3d".to_owned(), "scene_depth_3d".to_owned()],
                optional: true,
                ..DeclaredPass::default()
            }],
            ..FeatureManifest::default()
        }
    }
}

/// Removable half-resolution HDR bright-extract + separable 9-tap Gaussian bloom feature.
#[derive(Debug, Default, Clone, Copy)]
pub struct HdrBloom3dFeature;

impl RenderFeature for HdrBloom3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "hdr_bloom_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description: "disables HDR bloom and passes direct HDR into tonemap"
                .to_owned(),
            declared_targets: vec![
                DeclaredTarget {
                    name: "bloom_ping_3d".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                },
                DeclaredTarget {
                    name: "bloom_pong_3d".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                },
            ],
            declared_passes: vec![
                DeclaredPass {
                    name: "bloom_extract_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["hdr_color_3d".to_owned()],
                    outputs: vec!["bloom_ping_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "bloom_blur_h_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["bloom_ping_3d".to_owned()],
                    outputs: vec!["bloom_pong_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "bloom_blur_v_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["bloom_pong_3d".to_owned()],
                    outputs: vec!["bloom_ping_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
            ],
            ..FeatureManifest::default()
        }
    }
}

/// Live visualization / diagnostic view mode for [`Renderer3d`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DebugView3d {
    /// Full Forward+ PBR + Cel + Shadows + Bloom + Tonemap (default).
    #[default]
    Lit,
    /// Unlit linear base albedo (with procedural checker).
    Albedo,
    /// Encoded unit world normals (`N * 0.5 + 0.5`).
    WorldNormal,
    /// Live 3D froxel cluster point-light occupancy heatmap (0..4+ active lights per cluster).
    ClusterHeatmap,
    /// Live 2x2 PCF directional shadow visibility (`0.0` shadowed -> `1.0` lit).
    ShadowFactor,
    /// Live 2-cascade CSM split visualization (emerald = near cascade 0, gold = blend, azure = far cascade 1).
    ShadowCascades,
    /// Live Split-Sum GGX prefiltered specular IBL reflection contribution (PBR surfaces).
    SpecularIbl,
    /// Live half-resolution bilateral-blurred Screen-Space Ambient Occlusion factor (`0..1`).
    Ssao,
    /// Live half-resolution Screen-Space Reflection buffer (`Ssr3dFeature`).
    Ssr,
}

impl DebugView3d {
    const fn as_f32(self) -> f32 {
        match self {
            Self::Lit => 0.0,
            Self::Albedo => 1.0,
            Self::WorldNormal => 2.0,
            Self::ClusterHeatmap => 3.0,
            Self::ShadowFactor => 4.0,
            Self::ShadowCascades => 5.0,
            Self::SpecularIbl => 6.0,
            Self::Ssao => 7.0,
            Self::Ssr => 0.0,
        }
    }

    const fn is_diagnostic(self) -> bool {
        !matches!(self, Self::Lit)
    }
}

/// Shading model selected per 3D material inside the shared Forward+ pipeline.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShadingStyle3d {
    /// Clean Cook-Torrance GGX Metallic-Roughness PBR.
    #[default]
    Pbr,
    /// Stylized 3-band Cel shading (cast shadows enter BEFORE banding + stepped spec + rim).
    Cel,
    /// Unlit shading (`KHR_materials_unlit`: `albedo + emissive`, bypassing direct/IBL/SSAO lighting).
    Unlit,
    /// Stylized painted-art banded shading (`ADR-0007` / `ADR-0010` 2D/3D coexistence parity):
    /// half-Lambert wrapped diffuse quantized into discrete `bands` (`0` = smooth, `1..=16` = stepped),
    /// normalized by [`Scene3d::stylized_ref_ratio`] and clamped to [`Scene3d::stylized_max_gain`]
    /// so painted base colors hold their authored value while cast shadows enter before banding.
    StylizedBanded {
        /// Discrete illumination band count (`0` = smooth unquantized, `1..=16` = stepped bands).
        bands: u32,
        /// Half-Lambert diffuse wrap in thousandths (`0..=1000`, where `250` = `0.25` wrap).
        wrap_milli: u16,
    },
}

/// Tonemapping operator applied by the declared `TonemapPass`.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TonemapMode {
    /// Narkowicz fitted ACES filmic tone curve (default).
    #[default]
    AcesFitted,
    /// Khronos PBR Neutral hue-preserving tone curve.
    PbrNeutral,
    /// Soft stylized shoulder curve preserving cel saturation.
    StylizedCel,
    /// Clamped `[0, 1]` linear-to-sRGB bypass without highlight compression (`engine_render::mesh3d::Tonemap3d::None` parity).
    None,
}

impl TonemapMode {
    const fn as_f32(self) -> f32 {
        match self {
            Self::AcesFitted => 0.0,
            Self::PbrNeutral => 1.0,
            Self::StylizedCel => 2.0,
            Self::None => 3.0,
        }
    }
}

/// Stable index handle to an uploaded 3-map PBR texture bundle (Albedo + Normal + ORM).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MaterialTexturesHandle3d(u32);

impl MaterialTexturesHandle3d {
    /// Built-in neutral default texture set (1x1 white albedo, flat `(0,0,1)` normal, neutral ORM).
    pub const DEFAULT: Self = Self(0);

    /// Zero-based texture-set slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Alpha compositing mode for a 3D material inside [`Renderer3d`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode3d {
    /// Fully opaque geometry writing depth (`default`).
    #[default]
    Opaque,
    /// Hard alpha-cutout (`discard` when `albedo.a * opacity < cutoff`) writing depth.
    Mask {
        /// Cutout alpha threshold (`0.0..=1.0`, typically `0.5`).
        cutoff: f32,
    },
    /// Back-to-front depth-sorted HDR alpha blending (`depth_write: false`, glass/crystal/FX).
    Blend,
}

/// Authoring material for a 3D mesh instance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Material3d {
    /// Shading model (`Pbr` or `Cel`).
    pub style: ShadingStyle3d,
    /// Linear RGB base albedo multiplier.
    pub base_color: [f32; 3],
    /// Material alpha/opacity multiplier (`0.0..=1.0`, default `1.0`).
    pub opacity: f32,
    /// Alpha compositing policy (`Opaque`, `Mask { cutoff }`, or `Blend`).
    pub alpha_mode: AlphaMode3d,
    /// Metallic factor (`0.0..=1.0`, used by `Pbr`).
    pub metallic: f32,
    /// Perceptual roughness (`0.04..=1.0`, used by `Pbr` and cel highlight width).
    pub roughness: f32,
    /// Linear emissive color (for `Pbr`) or Fresnel rim tint (for `Cel`).
    pub emissive_or_rim: [f32; 3],
    /// Fresnel rim strength (`0.0..=2.0`, used by `Cel`).
    pub rim_strength: f32,
    /// Per-material tonemap influence (`1.0` = full filmic PBR, `0.35` = crisp stylized cel).
    pub tonemap_influence: f32,
    /// Optional procedural UV checker frequency (`0.0` = solid albedo, `> 0.0` = tiled floor).
    pub checker_scale: f32,
    /// Inverted-hull ink outline extrusion width (`0.0` disables outline for this mesh).
    pub outline_width: f32,
    /// Linear RGB ink color for inverted-hull cel outlines.
    pub outline_color: [f32; 3],
    /// Uploaded Albedo/Normal/ORM texture set (default [`MaterialTexturesHandle3d::DEFAULT`]).
    pub textures: MaterialTexturesHandle3d,
    /// UV tiling multiplier applied when sampling `textures` unless overridden by `uv_scale_xy` (default `1.0`).
    pub uv_scale: f32,
    /// Optional anisotropic/signed 2D UV scale `[scale_u, scale_v]` (`KHR_texture_transform` `scale`);
    /// when `None`, uses uniform `[uv_scale, uv_scale]`.
    pub uv_scale_xy: Option<[f32; 2]>,
    /// 2D UV translation offset `[offset_u, offset_v]` (`KHR_texture_transform` `offset`, default `[0.0, 0.0]`).
    pub uv_offset: [f32; 2],
    /// Tangent-space normal map perturbation strength (`0.0` = geometric normal, `1.0` = full map).
    pub normal_strength: f32,
    /// Whether the ORM texture's Occlusion (R), Roughness (G), Metallic (B) channels modulate the material.
    pub use_orm_maps: bool,
    /// Whether back faces are rendered (`CullMode::None`) with `@builtin(front_facing)` normal flip
    /// (for foliage cards, cloth banners, thin architecture, and glTF 2.0 `doubleSided: true`).
    pub double_sided: bool,
    /// Dielectric clearcoat layer intensity (`0.0..=1.0`, default `0.0` = disabled; `1.0` = lacquered car paint/ceramic).
    pub clearcoat: f32,
    /// Perceptual roughness of the clearcoat varnish layer (`0.04..=1.0`, default `0.10`).
    pub clearcoat_roughness: f32,
    /// World-space triplanar texture projection scale in tiles per meter (`0.0` = standard UV mapping (default),
    /// `> 0.0` = seamless world-locked XY/XZ/YZ triplanar Albedo + Whiteout Normal + ORM projection).
    pub triplanar_scale: f32,
    /// Triplanar normal-weight blend sharpness exponent (`1.0..=16.0`, default `4.0`).
    pub triplanar_sharpness: f32,
    /// Warm subsurface scattering wrap & backlit translucency strength (`0.0..=1.0`, default `0.0` = disabled).
    pub subsurface: f32,
}

impl Material3d {
    /// Clean Cook-Torrance PBR material preset.
    #[must_use]
    pub const fn pbr(base_color: [f32; 3], metallic: f32, roughness: f32) -> Self {
        Self {
            style: ShadingStyle3d::Pbr,
            base_color,
            opacity: 1.0,
            alpha_mode: AlphaMode3d::Opaque,
            metallic,
            roughness,
            emissive_or_rim: [0.0, 0.0, 0.0],
            rim_strength: 0.0,
            tonemap_influence: 1.0,
            checker_scale: 0.0,
            outline_width: 0.0,
            outline_color: [0.0, 0.0, 0.0],
            textures: MaterialTexturesHandle3d::DEFAULT,
            uv_scale: 1.0,
            uv_scale_xy: None,
            uv_offset: [0.0, 0.0],
            normal_strength: 0.0,
            use_orm_maps: false,
            double_sided: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.10,
            triplanar_scale: 0.0,
            triplanar_sharpness: 4.0,
            subsurface: 0.0,
        }
    }

    /// Translucent HDR alpha-blended PBR preset (glass, crystal, energy shields, water).
    #[must_use]
    pub const fn pbr_transparent(
        base_color: [f32; 3],
        metallic: f32,
        roughness: f32,
        opacity: f32,
    ) -> Self {
        let mut mat = Self::pbr(base_color, metallic, roughness);
        mat.opacity = opacity;
        mat.alpha_mode = AlphaMode3d::Blend;
        mat
    }

    /// Stylized Cel-banded material preset with cool rim light, deep indigo outline, and
    /// reduced tonemap desaturation.
    #[must_use]
    pub const fn cel(base_color: [f32; 3], rim_color: [f32; 3], rim_strength: f32) -> Self {
        Self {
            style: ShadingStyle3d::Cel,
            base_color,
            opacity: 1.0,
            alpha_mode: AlphaMode3d::Opaque,
            metallic: 0.0,
            roughness: 0.35,
            emissive_or_rim: rim_color,
            rim_strength,
            tonemap_influence: 0.35,
            checker_scale: 0.0,
            outline_width: 0.032,
            outline_color: [0.04, 0.06, 0.14],
            textures: MaterialTexturesHandle3d::DEFAULT,
            uv_scale: 1.0,
            uv_scale_xy: None,
            uv_offset: [0.0, 0.0],
            normal_strength: 0.0,
            use_orm_maps: false,
            double_sided: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.10,
            triplanar_scale: 0.0,
            triplanar_sharpness: 4.0,
            subsurface: 0.0,
        }
    }

    /// Unlit material preset (`KHR_materials_unlit`: `albedo + emissive`, unaffected by scene lights/IBL/SSAO).
    #[must_use]
    pub const fn unlit(base_color: [f32; 3]) -> Self {
        let mut mat = Self::pbr(base_color, 0.0, 1.0);
        mat.style = ShadingStyle3d::Unlit;
        mat
    }

    /// Stylized painted-art banded material preset (`ADR-0007` / `ADR-0010` 2D/3D coexistence parity).
    ///
    /// `bands = 0` evaluates smooth reference-normalized diffuse; `bands = 1..=16` quantizes sun
    /// and clustered local lamps into discrete steps with cast shadows entering before banding.
    #[must_use]
    pub fn stylized_banded(base_color: [f32; 3], bands: u32, wrap: f32, rim_strength: f32) -> Self {
        let clean_wrap = if wrap.is_finite() {
            wrap.clamp(0.0, 1.0)
        } else {
            0.25
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let wrap_milli = ((clean_wrap * 1000.0 + 0.5) as u16).min(1000);
        let mut mat = Self::pbr(base_color, 0.0, 0.65);
        mat.style = ShadingStyle3d::StylizedBanded {
            bands: bands.min(16),
            wrap_milli,
        };
        mat.rim_strength = if rim_strength.is_finite() {
            rim_strength.max(0.0)
        } else {
            0.0
        };
        mat.tonemap_influence = 0.25;
        mat
    }

    #[inline]
    pub(crate) fn has_cel_outline(&self) -> bool {
        !matches!(self.style, ShadingStyle3d::StylizedBanded { .. }) && self.outline_width > 0.0
    }

    /// Enables or disables two-sided rendering (`CullMode::None` + back-face normal flip).
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Attaches an uploaded 3-map PBR texture bundle (Albedo + Normal + ORM) to this material.
    #[must_use]
    pub const fn with_textures(
        mut self,
        textures: MaterialTexturesHandle3d,
        uv_scale: f32,
        normal_strength: f32,
        use_orm_maps: bool,
    ) -> Self {
        self.textures = textures;
        self.uv_scale = uv_scale;
        self.normal_strength = normal_strength;
        self.use_orm_maps = use_orm_maps;
        self
    }

    /// Adds a physically-based dielectric clearcoat varnish layer (`IOR = 1.5`, `F0 = 0.04`).
    #[must_use]
    pub const fn with_clearcoat(mut self, clearcoat: f32, clearcoat_roughness: f32) -> Self {
        self.clearcoat = clearcoat;
        self.clearcoat_roughness = clearcoat_roughness;
        self
    }

    /// Enables seamless world-space triplanar Albedo + Whiteout Normal + ORM projection
    /// (`tiles_per_meter > 0.0`), eliminating vertical UV stretching on cliffs and terrain.
    #[must_use]
    pub const fn with_triplanar(mut self, tiles_per_meter: f32, blend_sharpness: f32) -> Self {
        self.triplanar_scale = tiles_per_meter;
        self.triplanar_sharpness = blend_sharpness;
        self
    }

    /// Enables warm subsurface scattering terminator wrap & backlit translucency (`0.0..=1.0`).
    #[must_use]
    pub const fn with_subsurface(mut self, subsurface: f32) -> Self {
        self.subsurface = subsurface;
        self
    }

    /// Sets the linear RGB emissive multiplier (for `ShadingStyle3d::Pbr` / `ShadingStyle3d::Unlit`)
    /// or Fresnel rim tint (for `ShadingStyle3d::Cel`).
    #[must_use]
    pub const fn with_emissive(mut self, emissive_linear_rgb: [f32; 3]) -> Self {
        self.emissive_or_rim = emissive_linear_rgb;
        self
    }

    /// Sets an anisotropic/signed 2D UV transform `uv' = uv * scale_xy + offset_xy`
    /// (`KHR_texture_transform` parity, supporting negative flip scales such as `[1.0, -1.0]`).
    #[must_use]
    pub const fn with_uv_transform(mut self, scale_xy: [f32; 2], offset_xy: [f32; 2]) -> Self {
        self.uv_scale = if scale_xy[0] < 0.0 {
            -scale_xy[0]
        } else {
            scale_xy[0]
        };
        self.uv_scale_xy = Some(scale_xy);
        self.uv_offset = offset_xy;
        self
    }

    /// Resolves sanitized finite `(scale_xy, offset_xy)` UV transform parameters.
    #[must_use]
    pub fn resolved_uv_scale_offset(&self) -> ([f32; 2], [f32; 2]) {
        let scale_xy = match self.uv_scale_xy {
            Some([sx, sy]) => [
                if sx.is_finite() { sx } else { 1.0 },
                if sy.is_finite() { sy } else { 1.0 },
            ],
            None => {
                let s = if self.uv_scale.is_finite() {
                    self.uv_scale.max(0.01)
                } else {
                    1.0
                };
                [s, s]
            }
        };
        let offset_xy = [
            if self.uv_offset[0].is_finite() {
                self.uv_offset[0]
            } else {
                0.0
            },
            if self.uv_offset[1].is_finite() {
                self.uv_offset[1]
            } else {
                0.0
            },
        ];
        (scale_xy, offset_xy)
    }
}

/// Borrowed sRGB RGBA8 emissive texture descriptor passed to
/// [`Renderer3d::upload_pbr_texture_set_with_emissive`] or [`Renderer3d::upload_emissive_texture_set`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmissiveTextureMap3d<'a> {
    /// Emissive texture width in texels (`>= 1`).
    pub width: u32,
    /// Emissive texture height in texels (`>= 1`).
    pub height: u32,
    /// sRGB RGBA8 texel bytes (`width * height * 4`; RGB decoded to linear in shader and
    /// multiplied by `Material3d::emissive_or_rim`).
    pub rgba8: &'a [u8],
}

impl<'a> From<&'a GlbImageRgba8> for EmissiveTextureMap3d<'a> {
    fn from(img: &'a GlbImageRgba8) -> Self {
        Self {
            width: img.width,
            height: img.height,
            rgba8: &img.rgba8,
        }
    }
}

/// Optional full 3D orientation or `3×3` linear basis override paired with camera-relative `f64`
/// `position_world` on [`Scene3d::item_transforms`] or [`Scene3d::batch_instance_transforms`].
///
/// Preserves existing [`DrawItem3d`] and [`MeshInstance3d`] struct literals untouched while
/// enabling arbitrary 3D quaternion rotations, composed glTF 2.0 parent-child `world_matrix`
/// bases (including hierarchy shear), and negative-determinant mirrored scales (`det < 0.0` ->
/// `FrontFace::Cw`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Transform3dOverride {
    /// Unit quaternion `[x, y, z, w]` composed with the item/instance `scale: [f32; 3]`.
    /// Non-finite, zero-length, or extreme-magnitude quaternions are normalized safely in `f64`
    /// (falling back to identity rotation if degenerate).
    Quat([f32; 4]),
    /// Exact column-major `3×3` linear basis (`[col0, col1, col2]` = `upper3x3(world_matrix)`),
    /// replacing `rotation_y_radians` and `scale` while keeping `f64` `position_world`.
    /// Non-finite entries safely fall back to the item/instance `rotation_y_radians` + `scale`.
    Linear3x3([[f32; 3]; 3]),
}

impl Transform3dOverride {
    /// Extracts the upper-left column-major `3×3` linear basis from a `4×4` column-major matrix
    /// (such as [`crate::GlbSceneInstance3d::world_matrix`]).
    #[must_use]
    pub const fn from_world_matrix_cols(m: &[[f32; 4]; 4]) -> Self {
        Self::Linear3x3([
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ])
    }

    /// Resolves `(opt, rotation_y_radians, scale)` into a finite `4×4` rotation-scale/linear matrix
    /// (zero translation).
    #[must_use]
    pub fn resolve_rot_scale_mat4(
        opt: Option<Self>,
        rotation_y_radians: f32,
        scale: [f32; 3],
    ) -> Mat4 {
        let clean_ry = if rotation_y_radians.is_finite() {
            rotation_y_radians
        } else {
            0.0
        };
        let clean_scale = Vec3::new(
            if scale[0].is_finite() { scale[0] } else { 1.0 },
            if scale[1].is_finite() { scale[1] } else { 1.0 },
            if scale[2].is_finite() { scale[2] } else { 1.0 },
        );
        match opt {
            None => Mat4::from_rotation_y(clean_ry) * Mat4::from_scale(clean_scale),
            Some(Self::Quat(q)) => {
                let unit_q = if q.iter().all(|v| v.is_finite()) {
                    let max_abs = q[0].abs().max(q[1].abs()).max(q[2].abs()).max(q[3].abs());
                    if max_abs > 0.0 {
                        let inv_max = 1.0 / f64::from(max_abs);
                        let dq = DVec4::new(
                            f64::from(q[0]) * inv_max,
                            f64::from(q[1]) * inv_max,
                            f64::from(q[2]) * inv_max,
                            f64::from(q[3]) * inv_max,
                        );
                        let len = dq.length();
                        if len.is_finite() && len > 1e-12 {
                            #[allow(clippy::cast_possible_truncation)]
                            let qf = Quat::from_xyzw(
                                (dq.x / len) as f32,
                                (dq.y / len) as f32,
                                (dq.z / len) as f32,
                                (dq.w / len) as f32,
                            );
                            if qf.is_finite() { qf } else { Quat::IDENTITY }
                        } else {
                            Quat::IDENTITY
                        }
                    } else {
                        Quat::IDENTITY
                    }
                } else {
                    Quat::IDENTITY
                };
                Mat4::from_quat(unit_q) * Mat4::from_scale(clean_scale)
            }
            Some(Self::Linear3x3(cols)) => {
                let all_finite = cols
                    .iter()
                    .all(|col| col[0].is_finite() && col[1].is_finite() && col[2].is_finite());
                if all_finite {
                    Mat4::from_mat3(Mat3::from_cols_array_2d(&cols))
                } else {
                    Mat4::from_rotation_y(clean_ry) * Mat4::from_scale(clean_scale)
                }
            }
        }
    }
}

/// Returns `true` when `model`'s upper-left `3×3` linear basis reverses 3D triangle winding
/// (`det(M_3x3) < 0.0`, requiring `FrontFace::Cw` rasterization).
#[must_use]
#[inline]
pub fn is_model_mirrored_3d(model: Mat4) -> bool {
    let m3 = Mat3::from_mat4(model);
    let cols = m3.to_cols_array_2d();
    let scale_col = |c: [f32; 3]| -> Option<glam::DVec3> {
        if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
            return None;
        }
        let m = c[0].abs().max(c[1].abs()).max(c[2].abs());
        if m <= 0.0 {
            return None;
        }
        let inv = 1.0 / f64::from(m);
        Some(glam::DVec3::new(
            f64::from(c[0]) * inv,
            f64::from(c[1]) * inv,
            f64::from(c[2]) * inv,
        ))
    };
    let (Some(c0), Some(c1), Some(c2)) =
        (scale_col(cols[0]), scale_col(cols[1]), scale_col(cols[2]))
    else {
        return false;
    };
    let det = glam::DMat3::from_cols(c0, c1, c2).determinant();
    det.is_finite() && det < 0.0
}

/// Stable index handle to an uploaded 3D mesh in [`Renderer3d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshHandle3d(pub(crate) u32);

impl MeshHandle3d {
    /// Zero-based mesh slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// One mesh instance submitted in a [`Scene3d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawItem3d {
    /// Uploaded mesh handle.
    pub mesh: MeshHandle3d,
    /// Double-precision world-space position (translated camera-relative in `f64`).
    pub position_world: [f64; 3],
    /// Y-axis yaw rotation in radians.
    pub rotation_y_radians: f32,
    /// Non-uniform local scale.
    pub scale: [f32; 3],
    /// Material & shading style.
    pub material: Material3d,
    /// Whether this object writes into the directional shadow map.
    pub casts_shadow: bool,
    /// Optional base joint offset into [`Scene3d::skin_palette`] (`None` = unskinned fast-path).
    pub skin_joint_base: Option<u32>,
}

/// One per-instance world transform and linear RGB tint inside an [`InstancedBatch3d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshInstance3d {
    /// Double-precision world-space position (translated camera-relative in `f64`).
    pub position_world: [f64; 3],
    /// Y-axis yaw rotation in radians.
    pub rotation_y_radians: f32,
    /// Non-uniform local scale (non-zero on each axis).
    pub scale: [f32; 3],
    /// Per-instance linear RGB albedo multiplier (default `[1.0, 1.0, 1.0]`).
    pub tint: [f32; 3],
}

impl Default for MeshInstance3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 0.0, 0.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0],
        }
    }
}

impl MeshInstance3d {
    /// Constructs a new instanced transform with explicit `f64` position, Y rotation, scale, and RGB tint.
    #[must_use]
    pub const fn new(
        position_world: [f64; 3],
        rotation_y_radians: f32,
        scale: [f32; 3],
        tint: [f32; 3],
    ) -> Self {
        Self {
            position_world,
            rotation_y_radians,
            scale,
            tint,
        }
    }
}

/// Hardware-instanced batch of meshes sharing one [`MeshHandle3d`] and [`Material3d`], drawn in a
/// single instanced GPU call per active pass (CSM Shadow, SSAO, Forward+, CelOutline).
///
/// Each instance carries its own camera-relative `f64` transform and linear RGB tint and is
/// individually sphere-culled against the camera frustum before upload into the per-frame vertex
/// instance ring buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct InstancedBatch3d {
    /// Shared uploaded mesh handle.
    pub mesh: MeshHandle3d,
    /// Shared PBR or Cel material (textures, alpha mode, outline width).
    pub material: Material3d,
    /// Whether instances in this batch cast directional CSM shadows.
    pub casts_shadow: bool,
    /// Per-instance transforms and linear RGB tints.
    pub instances: Vec<MeshInstance3d>,
}

/// Post-processing color grading, radial vignette, and chromatic aberration controls applied in
/// the terminal `TonemapPass`.
///
/// [`PostFx3dSettings::default`] is an exact mathematical identity (zero extra texture taps and
/// bit-identical output to ungraded tonemapping).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostFx3dSettings {
    /// Post-tonemap Rec.709 saturation multiplier (`1.0` = neutral, `0.0` = grayscale).
    pub saturation: f32,
    /// Post-tonemap contrast multiplier pivoted around `0.5` (`1.0` = neutral).
    pub contrast: f32,
    /// White-balance temperature shift in `[-1.0, 1.0]` (`-1.0` = cool blue, `+1.0` = warm amber).
    pub temperature: f32,
    /// White-balance green/magenta tint shift in `[-1.0, 1.0]` (`0.0` = neutral).
    pub tint: f32,
    /// Multiplicative linear artistic color filter (`[1.0, 1.0, 1.0]` = neutral).
    pub color_filter: [f32; 3],
    /// Smooth radial corner vignette darkening strength in `[0.0, 1.0]` (`0.0` = off).
    pub vignette_intensity: f32,
    /// Radial vignette falloff softness in `[0.05, 1.0]` (default `0.45`).
    pub vignette_smoothness: f32,
    /// Radial lens chromatic aberration offset in UV units (`0.0` = off, e.g. `0.01`..`0.03`).
    pub chromatic_aberration: f32,
    /// Blend intensity for the uploaded `16×16×16` 3D color-grading LUT (`0.0` = bypassed, `1.0` = full LUT).
    pub lut_intensity: f32,
}

impl Default for PostFx3dSettings {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            temperature: 0.0,
            tint: 0.0,
            color_filter: [1.0, 1.0, 1.0],
            vignette_intensity: 0.0,
            vignette_smoothness: 0.45,
            chromatic_aberration: 0.0,
            lut_intensity: 0.0,
        }
    }
}

/// Complete 3D frame description rendered by [`Renderer3d`].
#[derive(Debug, Clone)]
pub struct Scene3d {
    /// Camera with `f64` world origin.
    pub camera: Camera3d,
    /// Active camera projection mode (`Perspective` default, `Orthographic`, or `Oblique2p5d`).
    pub projection: ProjectionMode3d,
    /// Primary directional sun light (with optional PCF shadows).
    pub sun: DirectionalLight3d,
    /// Procedural sky horizon linear RGB.
    pub sky_horizon: [f32; 3],
    /// Procedural sky zenith linear RGB.
    pub sky_zenith: [f32; 3],
    /// Linear hemisphere ground bounce color.
    pub ground_ambient: [f32; 3],
    /// Exposure multiplier applied in the tonemap pass.
    pub exposure: f32,
    /// Active tonemap operator.
    pub tonemap_mode: TonemapMode,
    /// Color grading, radial vignette, and chromatic aberration controls (neutral by default).
    pub post_fx: PostFx3dSettings,
    /// Linear HDR luminance threshold for [`HdrBloom3dFeature`] bright-pass extraction.
    pub bloom_threshold: f32,
    /// Additive bloom composite strength (`0.0` = off, default `0.35`).
    pub bloom_intensity: f32,
    /// World-space sampling radius in meters for [`Ssao3dFeature`] (default `0.80`).
    pub ssao_radius: f32,
    /// Occlusion strength multiplier for [`Ssao3dFeature`] (`0.0` = neutral, default `1.15`).
    pub ssao_intensity: f32,
    /// Maximum view-space raymarch distance in meters for [`Ssr3dFeature`] (default `14.0`).
    pub ssr_max_distance: f32,
    /// Reflection blend strength multiplier for [`Ssr3dFeature`] (`0.0` = off, default `0.85`).
    pub ssr_intensity: f32,
    /// Depth intersection thickness threshold in meters for [`Ssr3dFeature`] (default `0.65`).
    pub ssr_thickness: f32,
    /// Roughness cutoff above which surfaces skip SSR raymarching (default `0.55`).
    pub ssr_max_roughness: f32,
    /// Live diagnostic/visualization mode (default [`DebugView3d::Lit`]).
    pub debug_view: DebugView3d,
    /// Optional custom Order-2 SH environment irradiance probe (`None` auto-projects from sky/sun/ground).
    pub custom_sh_irradiance: Option<ShIrradianceL2>,
    /// GPU skeletal skinning matrix palette shared by shadow, Forward+, and cel outline passes.
    pub skin_palette: SkinPalette3d,
    /// Local point lights culled by the 3D froxel cluster grid (up to 32 combined with `spot_lights`).
    pub point_lights: Vec<PointLight3d>,
    /// Local directional cone spotlights culled by the shared 3D froxel cluster grid.
    pub spot_lights: Vec<SpotLight3d>,
    /// Exponential distance + height atmospheric fog settings (camera-relative `f64` height base).
    pub fog: Fog3dSettings,
    /// Optional camera-relative `f64` 3D debug lines, wireframes, skeletons, and gizmos.
    pub debug_lines: DebugLines3d,
    /// Optional camera-relative `f64` 3D billboards, particles, and view-aligned ribbon trails.
    pub billboards: BillboardBatch3d,
    /// Optional camera-relative `f64` projected 3D box decals conforming to opaque geometry/terrain.
    pub decals: DecalBatch3d,
    /// Optional camera-relative `f64` 3D animated Gerstner water planes (up to [`MAX_WATER_PLANES_3D`]).
    pub water_planes: Vec<WaterPlane3d>,
    /// Procedural Rayleigh/Mie atmospheric sky dome, animated FBM clouds, sun disk & night stars
    /// (`enabled: false` by default so legacy `sky_horizon`/`sky_zenith` scenes stay bit-identical).
    pub sky_atmosphere: SkyAtmosphere3d,
    /// Half-resolution CSM raymarched volumetric directional sun god-rays / atmospheric light shafts
    /// (`enabled: false` by default -> zero GPU allocations or passes).
    pub volumetric_light: VolumetricLight3dSettings,
    /// Cinema Bokeh Depth-of-Field lens settings (`enabled: false` by default -> zero GPU allocations).
    pub dof: DepthOfField3dSettings,
    /// Edge-aware FXAA 3.11 post-process anti-aliasing settings (`enabled: false` by default).
    pub fxaa: Fxaa3dSettings,
    /// Studio / gameplay GPU entity selection silhouette outline settings (`enabled: false` by default).
    pub selection: SelectionOutline3dSettings,
    /// Optional camera-relative `f64` GPU wind-animated instanced foliage/grass meadows (up to 4 fields).
    pub foliage_fields: Vec<FoliageField3d>,
    /// Hardware-instanced mesh batches (each batch consumes 1 material slot and renders hundreds/thousands of instances in 1 draw call).
    pub instanced_batches: Vec<InstancedBatch3d>,
    /// Mesh draw items (up to 64 combined with `instanced_batches` slots).
    pub items: Vec<DrawItem3d>,
    /// Optional per-item 3D orientation / `3×3` linear basis overrides indexed in parallel with
    /// [`Self::items`] (`empty` or `None` uses `DrawItem3d::rotation_y_radians` + `scale` with
    /// zero floating-point drift).
    pub item_transforms: Vec<Option<Transform3dOverride>>,
    /// Optional per-batch, per-instance 3D orientation / `3×3` linear basis overrides indexed in
    /// parallel with [`Self::instanced_batches`] (`empty` or `None` uses
    /// `MeshInstance3d::rotation_y_radians` + `scale`).
    pub batch_instance_transforms: Vec<Vec<Option<Transform3dOverride>>>,
    /// Global multiplier applied to local point lights, spotlights, and self-emissive materials
    /// (`1.0` default; `0.0` extinguishes local lamps while keeping directional sun/sky intact).
    pub global_lamp_scale: f32,
    /// Reference daylight illumination ratio normalizing [`ShadingStyle3d::StylizedBanded`]
    /// surfaces so painted base colors read at their authored value (`0.78` default).
    pub stylized_ref_ratio: f32,
    /// Maximum pre-tonemap illumination gain on [`ShadingStyle3d::StylizedBanded`] surfaces so
    /// stacked local lamps never blow painted palettes out to white (`2.5` default).
    pub stylized_max_gain: f32,
}

/// Attachment load policy when [`Renderer3d::encode_to_target`] resolves its terminal LDR pass
/// into an external texture target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TargetLoadOp3d {
    /// Clears the entire external target texture to `ClearColor` before rendering into `viewport_rect_px`.
    Clear(ClearColor),
    /// Preserves all existing pixels in the external target outside `viewport_rect_px`
    /// (required for `SceneTarget` `1 px` scroll margins and letterboxed native sub-viewports).
    Load,
}

/// Caller-owned destination texture and sub-viewport rectangle for [`Renderer3d::encode_to_target`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalTarget3d {
    /// Destination color attachment texture (`TextureUsage::RENDER_ATTACHMENT`).
    pub texture: TextureHandle,
    /// Expected texture format of `texture` (validated against `gpu.texture_format(texture)`).
    pub format: TextureFormat,
    /// Full pixel dimensions `[width, height]` of `texture` (validated against `gpu.texture_dimensions(texture)`).
    pub target_size_px: [u32; 2],
    /// Sub-viewport `[x, y, width, height]` in destination pixels (`width > 0`, `height > 0`,
    /// and `x + width <= target_size_px[0]`, `y + height <= target_size_px[1]` checked in `u64`).
    pub viewport_rect_px: [u32; 4],
    /// Whether the terminal resolve pass clears `texture` or preserves pixels outside `viewport_rect_px`.
    pub load_op: TargetLoadOp3d,
}

/// Draw phase selector for [`Renderer3d::encode_oblique_shared_depth`] (`ADR-0010` §4.1.1 Route A1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharedDepthPhase3d {
    /// Encodes 3D shadow/cluster prep plus depth-writing `AlphaMode3d::{Opaque, Mask}` meshes,
    /// hardware-instanced batches, and optional 3D destruction debris (`depth_write: true`,
    /// `CompareOp::LessEqual`) after 2D ground receivers and before 2D crossing sprite cards.
    OpaqueAndMask,
    /// Encodes depth-tested (`depth_write: false`, `CompareOp::LessEqual`) back-to-front sorted
    /// `AlphaMode3d::Blend` 3D meshes and transparent instanced batches after 2D crossing sprite cards.
    Transparent,
    /// Encodes both `OpaqueAndMask` and `Transparent` back-to-back in a single shared-depth render pass.
    All,
}

/// Caller-owned `SceneTarget` color + optional `lamp_share` MRT + shared `Depth24PlusStencil8`
/// target descriptor for [`Renderer3d::encode_oblique_shared_depth`] (`ADR-0010` §4.1.1 Route A1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedDepthTarget3d {
    /// Destination `SceneTarget` color texture (`Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, or `Bgra8UnormSrgb`).
    pub color: TextureHandle,
    /// Optional `@location(1)` `R8Unorm` `lamp_share` MRT attachment for `Grade2dPass` highlight protection.
    pub lamp_share: Option<TextureHandle>,
    /// Shared `Depth24PlusStencil8` (or `Depth24Plus` / `Depth32Float`) Z-buffer shared with `Lit2dPass`.
    pub depth_stencil: TextureHandle,
    /// Full physical dimensions `[width, height]` of `color` and `depth_stencil`.
    pub target_size_px: [u32; 2],
    /// Optional sub-viewport `[x, y, width, height]` (defaults to `[0, 0, target_size_px[0], target_size_px[1]]`).
    pub viewport_rect_px: Option<[u32; 4]>,
    /// Optional scissor `[x, y, width, height]` (defaults to `viewport_rect_px`).
    pub scissor_rect_px: Option<[u32; 4]>,
    /// Optional color clear (`None` uses `LoadOp::Load` to preserve 2D ground receivers).
    pub clear_color: Option<ClearColor>,
    /// Optional depth clear (`None` uses `LoadOp::Load` to share depth written by 2D oblique meshes/cards).
    pub clear_depth: Option<f32>,
}

impl Default for Scene3d {
    fn default() -> Self {
        Self {
            camera: Camera3d::default(),
            projection: ProjectionMode3d::Perspective,
            sun: DirectionalLight3d::default(),
            sky_horizon: [0.46, 0.66, 0.92],
            sky_zenith: [0.09, 0.22, 0.56],
            ground_ambient: [0.11, 0.12, 0.15],
            exposure: 1.0,
            tonemap_mode: TonemapMode::AcesFitted,
            post_fx: PostFx3dSettings::default(),
            bloom_threshold: 0.95,
            bloom_intensity: 0.35,
            ssao_radius: 0.90,
            ssao_intensity: 1.15,
            ssr_max_distance: 14.0,
            ssr_intensity: 0.85,
            ssr_thickness: 0.65,
            ssr_max_roughness: 0.55,
            debug_view: DebugView3d::Lit,
            custom_sh_irradiance: None,
            skin_palette: SkinPalette3d::default(),
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            fog: Fog3dSettings::default(),
            debug_lines: DebugLines3d::default(),
            billboards: BillboardBatch3d::default(),
            decals: DecalBatch3d::default(),
            water_planes: Vec::new(),
            sky_atmosphere: SkyAtmosphere3d::default(),
            volumetric_light: VolumetricLight3dSettings::default(),
            dof: DepthOfField3dSettings::default(),
            fxaa: Fxaa3dSettings::default(),
            selection: SelectionOutline3dSettings::default(),
            foliage_fields: Vec::new(),
            instanced_batches: Vec::new(),
            items: Vec::new(),
            item_transforms: Vec::new(),
            batch_instance_transforms: Vec::new(),
            global_lamp_scale: 1.0,
            stylized_ref_ratio: 0.78,
            stylized_max_gain: 2.5,
        }
    }
}

impl Scene3d {
    /// Returns the optional [`Transform3dOverride`] associated with `self.items[item_index]`.
    #[must_use]
    #[inline]
    pub fn item_transform_override(&self, item_index: usize) -> Option<Transform3dOverride> {
        self.item_transforms.get(item_index).copied().flatten()
    }

    /// Returns the optional [`Transform3dOverride`] associated with
    /// `self.instanced_batches[batch_index].instances[instance_index]`.
    #[must_use]
    #[inline]
    pub fn batch_instance_transform_override(
        &self,
        batch_index: usize,
        instance_index: usize,
    ) -> Option<Transform3dOverride> {
        self.batch_instance_transforms
            .get(batch_index)
            .and_then(|v| v.get(instance_index))
            .copied()
            .flatten()
    }

    /// Resolves the `4×4` rotation-scale/linear matrix (zero translation) for `self.items[item_index]`.
    #[must_use]
    pub fn item_rot_scale_mat4(&self, item_index: usize) -> Mat4 {
        let Some(item) = self.items.get(item_index) else {
            return Mat4::IDENTITY;
        };
        Transform3dOverride::resolve_rot_scale_mat4(
            self.item_transform_override(item_index),
            item.rotation_y_radians,
            item.scale,
        )
    }

    /// Resolves the camera-relative `4×4` model matrix for `self.items[item_index]` (`0`-ULP
    /// identical to [`Camera3d::model_matrix_camera_relative`] when no [`Transform3dOverride`] is set).
    #[must_use]
    pub fn item_model_matrix_camera_relative(&self, item_index: usize) -> Mat4 {
        let Some(item) = self.items.get(item_index) else {
            return Mat4::IDENTITY;
        };
        if let Some(ov) = self.item_transform_override(item_index) {
            let rel = self.camera.relative_position(item.position_world);
            Mat4::from_translation(rel)
                * Transform3dOverride::resolve_rot_scale_mat4(
                    Some(ov),
                    item.rotation_y_radians,
                    item.scale,
                )
        } else {
            self.camera.model_matrix_camera_relative(
                item.position_world,
                item.rotation_y_radians,
                item.scale,
            )
        }
    }

    /// Resolves the `4×4` rotation-scale/linear matrix (zero translation) for
    /// `self.instanced_batches[batch_index].instances[instance_index]`.
    #[must_use]
    pub fn batch_instance_rot_scale_mat4(&self, batch_index: usize, instance_index: usize) -> Mat4 {
        let Some(inst) = self
            .instanced_batches
            .get(batch_index)
            .and_then(|b| b.instances.get(instance_index))
        else {
            return Mat4::IDENTITY;
        };
        Transform3dOverride::resolve_rot_scale_mat4(
            self.batch_instance_transform_override(batch_index, instance_index),
            inst.rotation_y_radians,
            inst.scale,
        )
    }

    /// Resolves the camera-relative `4×4` model matrix for
    /// `self.instanced_batches[batch_index].instances[instance_index]`.
    #[must_use]
    pub fn batch_instance_model_matrix_camera_relative(
        &self,
        batch_index: usize,
        instance_index: usize,
    ) -> Mat4 {
        let Some(inst) = self
            .instanced_batches
            .get(batch_index)
            .and_then(|b| b.instances.get(instance_index))
        else {
            return Mat4::IDENTITY;
        };
        if let Some(ov) = self.batch_instance_transform_override(batch_index, instance_index) {
            let rel = self.camera.relative_position(inst.position_world);
            Mat4::from_translation(rel)
                * Transform3dOverride::resolve_rot_scale_mat4(
                    Some(ov),
                    inst.rotation_y_radians,
                    inst.scale,
                )
        } else {
            self.camera.model_matrix_camera_relative(
                inst.position_world,
                inst.rotation_y_radians,
                inst.scale,
            )
        }
    }
}

/// Configuration for [`Renderer3d`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Renderer3dConfig {
    /// Render width in physical pixels (`>= 16`).
    pub width: u32,
    /// Render height in physical pixels (`>= 16`).
    pub height: u32,
    /// Square shadow-map resolution in texels (default `512`).
    pub shadow_map_size: u32,
    /// Whether [`DirectionalShadow3dFeature`] is registered and active.
    pub enable_shadows: bool,
    /// Whether [`Ssao3dFeature`] (half-res screen-space ambient occlusion) is registered and active.
    pub enable_ssao: bool,
    /// Whether [`Ssr3dFeature`] (half-res screen-space reflections) is registered and active.
    pub enable_ssr: bool,
    /// Whether [`CelOutline3dFeature`] (inverted-hull ink outlines) is registered and active.
    pub enable_cel_outlines: bool,
    /// Whether [`HdrBloom3dFeature`] (bright-extract + separable Gaussian bloom) is registered and active.
    pub enable_bloom: bool,
    /// Requested MSAA sample count for the HDR Forward+ pass (`1` or `4`, clamped automatically
    /// to `capabilities.max_msaa_samples_hdr` / `max_msaa_samples_rgba8`).
    pub msaa_samples: u32,
    /// Force the CPU/uniform `Tier0` cluster culling path even on `Tier1+` adapters (for parity testing).
    pub force_cpu_clusters: bool,
    /// Force the CPU frustum-culling fallback even on `Tier1+` indirect-draw adapters (for parity testing).
    pub force_cpu_culling: bool,
    /// Enable same-frame `64x64` 7-level Hierarchical-Z (Hi-Z) GPU `@compute` occlusion culling on `Tier1+`
    /// adapters (default `false`; safely ignored on `Tier0` fallback adapters).
    pub enable_hiz_occlusion: bool,
    /// Optional explicit [`ResourceTableMode`] override for material textures (for cross-lowering testing).
    pub force_table_mode: Option<ResourceTableMode>,
    /// Optional swapchain surface format for browser/window presentation.
    pub present_format: Option<TextureFormat>,
}

impl Default for Renderer3dConfig {
    fn default() -> Self {
        Self {
            width: 320,
            height: 180,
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
        }
    }
}

/// Telemetry returned by [`Renderer3d::render_frame`] for tests, diagnostics, and browser proofs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame3dStats {
    /// Active `engine_gpu` capability tier.
    pub tier: GpuTier,
    /// Active `TextureTable` lowering mode (`CompatBatched`, `WebGpuBounded`, or `NativeBindingArray`).
    pub resource_table_mode: ResourceTableMode,
    /// Active MSAA sample count used by the HDR Forward+ pass (`1` or `4`).
    pub msaa_samples: u32,
    /// Whether GPU `@compute` froxel light culling ran (`true` on Tier1+, `false` on Tier0).
    pub used_compute_clusters: bool,
    /// Whether GPU `@compute` frustum culling + `draw_indexed_indirect` ran (`true` on Tier1+, `false` on Tier0).
    pub used_gpu_frustum_culling: bool,
    /// Whether the 7-level `64x64` GPU `@compute` Hi-Z occlusion pyramid ran (`true` on Tier1+ when enabled).
    pub used_gpu_hiz_occlusion: bool,
    /// Items culled on the CPU frustum-cull fallback path (`0` when GPU-driven indirect culling runs).
    pub cpu_culled_items: u32,
    /// Whether the `DirectionalShadow3dFeature` depth pass ran.
    pub shadows_enabled: bool,
    /// Whether the `Ssao3dFeature` half-res ambient occlusion pipeline ran.
    pub ssao_enabled: bool,
    /// Whether the `Ssr3dFeature` half-res screen-space reflection pipeline ran.
    pub ssr_enabled: bool,
    /// Whether the `CelOutline3dFeature` inverted-hull pass ran.
    pub cel_outlines_enabled: bool,
    /// Whether the `HdrBloom3dFeature` multi-pass bloom pipeline ran.
    pub bloom_enabled: bool,
    /// Whether the HDR scene buffer used native 16-bit half-float (`Rgba16Float`).
    pub used_hdr_float: bool,
    /// Total 3D froxel clusters (`256`).
    pub cluster_count: u32,
    /// Active point lights submitted this frame.
    pub active_point_lights: u32,
    /// Shadow-caster draw calls issued.
    pub shadow_draws: u32,
    /// Active perspective shadow-casting spotlights rendered into the `2×2` spotlight shadow atlas (`0..=4`).
    pub spot_shadow_lights_active: u32,
    /// Total draw calls issued during the perspective spotlight shadow-atlas pass.
    pub spot_shadow_draws: u32,
    /// Active omnidirectional 360° shadow-casting point lights rendered into the `3×4` cube-face shadow atlas (`0..=2`).
    pub point_shadow_lights_active: u32,
    /// Total draw calls issued during the omnidirectional point-light cube-face shadow-atlas pass.
    pub point_shadow_draws: u32,
    /// Forward+ opaque/masked draw calls issued.
    pub forward_draws: u32,
    /// Back-to-front depth-sorted transparent draw calls issued.
    pub transparent_draws: u32,
    /// Inverted-hull cel outline draw calls issued.
    pub outline_draws: u32,
    /// Number of hardware-instanced batches (`InstancedBatch3d`) drawn in Forward+/Transparent passes.
    pub instanced_batches_drawn: u32,
    /// Total visible hardware-instanced mesh instances rendered across all instanced batches.
    pub instanced_instances_drawn: u32,
    /// Total instanced mesh instances frustum-culled before GPU upload.
    pub instanced_instances_culled: u32,
    /// Total 3D debug line segments rendered across depth-tested and X-ray overlay batches.
    pub debug_line_segments_drawn: u32,
    /// Total 3D billboard & ribbon trail quads rendered across alpha and additive batches.
    pub billboard_quads_drawn: u32,
    /// Total projected 3D box decals rendered onto opaque scene geometry this frame.
    pub decals_drawn: u32,
    /// Total 3D animated Gerstner water planes rendered this frame.
    pub water_planes_drawn: u32,
    /// Whether half-res CSM volumetric directional sun god-rays executed this frame.
    pub volumetric_light_enabled: bool,
    /// Whether full-res HDR Cinema Bokeh Depth-of-Field executed this frame.
    pub dof_enabled: bool,
    /// Whether edge-aware FXAA 3.11 anti-aliasing executed this frame.
    pub fxaa_enabled: bool,
    /// Whether the GPU Object-ID & screen-space selection silhouette outline pass executed this frame.
    pub selection_outline_enabled: bool,
    /// Whether the `16×16×16` 3D color-grading LUT was blended during `TonemapPass` (`lut_intensity > 0`).
    pub color_lut_active: bool,
    /// Total hardware-instanced wind-animated 3D foliage tufts rendered this frame.
    pub foliage_instances_drawn: u32,
    /// Total foliage tufts frustum- or distance-culled before GPU upload.
    pub foliage_instances_culled: u32,
    /// Rendered `StructuralPiece` destruction debris chunk instances (`0` when disabled/empty).
    pub debris_structural_drawn: u32,
    /// Rendered `SettledRubble` destruction debris chunk instances (`0` when disabled/empty).
    pub debris_rubble_drawn: u32,
    /// Rendered `CosmeticShard` destruction debris chunk instances (`0` when disabled/empty).
    pub debris_cosmetic_drawn: u32,
    /// `CosmeticShard` instances shed first under budget or distance pressure.
    pub debris_cosmetic_dropped: u32,
    /// Debris chunk instances culled by camera frustum culling.
    pub debris_frustum_culled: u32,
    /// Hardware-instanced Forward+ draw calls issued for destruction debris.
    pub debris_forward_draws: u32,
    /// Hardware-instanced CSM shadow draw calls issued for destruction debris.
    pub debris_shadow_draws: u32,
    /// Destruction debris instances rendered with `LOD0` detailed fractured meshes.
    pub debris_lod0_drawn: u32,
    /// Destruction debris instances rendered with `LOD1` simplified distant meshes.
    pub debris_lod1_drawn: u32,
    /// Number of `@group(2)` material texture bind-group switches issued (`1` on `NativeBindingArray`).
    pub material_bind_group_switches: u32,
    /// Active `RenderFeature` IDs in registry order.
    pub active_features: Vec<String>,
}

impl Frame3dStats {
    /// Fixed-width `u32` total GPU draw-call count across all executed 3D geometry and post-process
    /// passes in this frame (feeding [`engine_gpu::GpuDiagnosticsSnapshot::draw_calls_last_frame`]).
    #[must_use]
    pub fn total_draw_calls(&self) -> u32 {
        let mut draws = 1_u32; // sky + tonemap baseline
        draws = draws.saturating_add(self.shadow_draws);
        draws = draws.saturating_add(self.spot_shadow_draws);
        draws = draws.saturating_add(self.point_shadow_draws);
        draws = draws.saturating_add(self.forward_draws);
        draws = draws.saturating_add(self.transparent_draws);
        draws = draws.saturating_add(self.outline_draws);
        draws = draws.saturating_add(self.instanced_batches_drawn);
        draws = draws.saturating_add(self.debris_forward_draws);
        draws = draws.saturating_add(self.debris_shadow_draws);
        draws = draws.saturating_add(u32::from(self.debug_line_segments_drawn > 0));
        draws = draws.saturating_add(u32::from(self.billboard_quads_drawn > 0));
        draws = draws.saturating_add(self.decals_drawn);
        draws = draws.saturating_add(self.water_planes_drawn);
        draws = draws.saturating_add(u32::from(self.foliage_instances_drawn > 0));
        draws = draws.saturating_add(u32::from(self.ssao_enabled).saturating_mul(4));
        draws = draws.saturating_add(u32::from(self.ssr_enabled).saturating_mul(2));
        draws = draws.saturating_add(u32::from(self.volumetric_light_enabled).saturating_mul(3));
        draws = draws.saturating_add(u32::from(self.dof_enabled).saturating_mul(2));
        draws = draws.saturating_add(u32::from(self.bloom_enabled).saturating_mul(3));
        draws = draws.saturating_add(u32::from(self.fxaa_enabled));
        draws = draws.saturating_add(u32::from(self.selection_outline_enabled).saturating_mul(2));
        draws = draws.saturating_add(1); // tonemap pass
        draws
    }
}

/// Byte stride of [`InstanceGpu3d`] on Vertex Buffer Slot 1 (`96` bytes).
const INSTANCE_GPU_3D_STRIDE: u64 = 96;

/// Per-instance vertex-stream record bound at Vertex Buffer Slot 1 (`96` bytes, `VertexStepMode::Instance`).
///
/// Regular [`DrawItem3d`] entries set `tint_flag[3] == 0.0` so shaders use `objects.items[object_index].model`.
/// Hardware-instanced [`InstancedBatch3d`] entries set `tint_flag[3] == 1.0` so shaders read the per-instance
/// camera-relative model matrix (`model_c0..c3`), derive the orthogonal inverse-transpose normal matrix on the
/// fly, and multiply linear albedo by `tint_flag.xyz`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct InstanceGpu3d {
    /// Index into [`ObjectTable3d`] (`0..64`) for material & skinning metadata (`@location(3)`).
    pub object_index: u32,
    /// Explicit 16-byte alignment padding.
    pub _pad0: u32,
    /// Explicit 16-byte alignment padding.
    pub _pad1: u32,
    /// Explicit 16-byte alignment padding.
    pub _pad2: u32,
    /// Camera-relative model matrix column 0 (`@location(7)`).
    pub model_c0: [f32; 4],
    /// Camera-relative model matrix column 1 (`@location(8)`).
    pub model_c1: [f32; 4],
    /// Camera-relative model matrix column 2 (`@location(9)`).
    pub model_c2: [f32; 4],
    /// Camera-relative model matrix column 3 (`@location(10)`).
    pub model_c3: [f32; 4],
    /// `xyz` = linear RGB albedo tint multiplier, `w` = `1.0` for batched override else `0.0` (`@location(11)`).
    pub tint_flag: [f32; 4],
}

impl InstanceGpu3d {
    /// Builds a single-object vertex-instance record referencing `objects.items[object_index]`.
    #[must_use]
    pub const fn regular(object_index: u32) -> Self {
        Self {
            object_index,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            model_c0: [1.0, 0.0, 0.0, 0.0],
            model_c1: [0.0, 1.0, 0.0, 0.0],
            model_c2: [0.0, 0.0, 1.0, 0.0],
            model_c3: [0.0, 0.0, 0.0, 1.0],
            tint_flag: [1.0, 1.0, 1.0, 0.0],
        }
    }

    /// Builds a hardware-instanced record with per-instance camera-relative model matrix and linear tint.
    #[must_use]
    pub fn batched(object_index: u32, model: Mat4, tint: [f32; 3]) -> Self {
        Self::batched_with_pick_id(object_index, 0, 0, model, tint)
    }

    /// Builds a hardware-instanced record preserving pre-cull `batch_index` and `instance_index`
    /// in `_pad0`/`_pad1` for pixel-exact GPU object/instance-ID picking.
    #[must_use]
    pub fn batched_with_pick_id(
        object_index: u32,
        batch_index: u32,
        instance_index: u32,
        model: Mat4,
        tint: [f32; 3],
    ) -> Self {
        Self::batched_with_pick_id_and_selection(
            object_index,
            batch_index,
            instance_index,
            model,
            tint,
            false,
        )
    }

    /// Builds a hardware-instanced record preserving pre-cull `batch_index` and `instance_index`
    /// plus per-instance selection flag (`tint_flag[3] = 2.0` selected vs `1.0` unselected).
    #[must_use]
    pub fn batched_with_pick_id_and_selection(
        object_index: u32,
        batch_index: u32,
        instance_index: u32,
        model: Mat4,
        tint: [f32; 3],
        selected: bool,
    ) -> Self {
        let clean_c = |c: f32| -> f32 {
            if c.is_finite() {
                c.clamp(0.0, 65_504.0)
            } else {
                1.0
            }
        };
        let cols = model.to_cols_array_2d();
        Self {
            object_index,
            _pad0: batch_index,
            _pad1: instance_index,
            _pad2: 0,
            model_c0: cols[0],
            model_c1: cols[1],
            model_c2: cols[2],
            model_c3: cols[3],
            tint_flag: [
                clean_c(tint[0]),
                clean_c(tint[1]),
                clean_c(tint[2]),
                if selected { 2.0 } else { 1.0 },
            ],
        }
    }
}

/// Per-cascade selector uniform for the 2-cascade shadow depth pass (`16` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ShadowCascadeUniform3d {
    /// `0.0` = near cascade (left tile), `1.0` = far cascade (right tile).
    pub cascade_index: f32,
    /// Explicit alignment padding.
    pub _pad0: f32,
    /// Explicit alignment padding.
    pub _pad1: f32,
    /// Explicit alignment padding.
    pub _pad2: f32,
}

/// Per-frame camera, sun, 4-cascade CSM, cluster grid, L2 SH irradiance, fog, and debug uniform (`720` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FrameUniform3d {
    /// Camera-relative `proj * view`.
    pub view_proj: [[f32; 4]; 4],
    /// Camera-relative `view`.
    pub view: [[f32; 4]; 4],
    /// Camera-relative orthographic `light_proj * light_view` matrices for Cascades `0..4` (`2×2` atlas).
    pub light_view_projs: [[[f32; 4]; 4]; 4],
    /// `xyz` = normalized direction toward sun, `w` = intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `xyz` = linear sun RGB, `w` = `1.0` when shadows enabled else `0.0`.
    pub sun_color_shadow: [f32; 4],
    /// `xyz` = linear sky horizon RGB, `w` = camera `near`.
    pub sky_horizon_near: [f32; 4],
    /// `xyz` = linear sky zenith RGB, `w` = camera `far`.
    pub sky_zenith_far: [f32; 4],
    /// `xyz` = linear hemisphere ground ambient, `w` = `hdr_encode_scale`.
    pub ground_ambient_hdr_scale: [f32; 4],
    /// `x = width`, `y = height`, `z = ln(far / near)`, `w = shadow_tile_texel_size`.
    pub viewport_cluster: [f32; 4],
    /// `x = local_light_count`, `y = CLUSTER_X`, `z = CLUSTER_Y`, `w = CLUSTER_Z`.
    pub counts: [u32; 4],
    /// `x = debug_view_mode`, `y = 0`, `z = 0`, `w = 0`.
    pub debug_params: [f32; 4],
    /// `[split_0_1, split_1_2, split_2_3, max_distance]` view-space 4-cascade CSM thresholds.
    pub csm_params: [f32; 4],
    /// Order-2 Spherical Harmonics diffuse environment irradiance coefficients (`9 x vec4<f32>`).
    pub sh_irradiance: [[f32; 4]; 9],
    /// `xyz` = linear fog scatter RGB, `w` = exponential fog density (`0.0` = disabled).
    pub fog_color_density: [f32; 4],
    /// `x = start_distance`, `y = camera_rel_height_base`, `z = height_falloff`, `w = max_opacity`.
    pub fog_params: [f32; 4],
    /// `xyz` = solar Mie forward in-scattering RGB, `w` = `sun_inscatter_strength`.
    pub fog_sun_scatter: [f32; 4],
}

/// Per-draw object transform & PBR/Cel material entry (`240` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ObjectUniform3d {
    /// Camera-relative model matrix.
    pub model: [[f32; 4]; 4],
    /// `xyz` = normal matrix col 0, `w` = `metallic`.
    pub normal_c0_metallic: [f32; 4],
    /// `xyz` = normal matrix col 1, `w` = `roughness`.
    pub normal_c1_roughness: [f32; 4],
    /// `xyz` = normal matrix col 2, `w` = `checker_scale`.
    pub normal_c2_checker: [f32; 4],
    /// `xyz` = linear base albedo, `w` = `tonemap_influence`.
    pub base_color_tonemap: [f32; 4],
    /// `xyz` = linear emissive / rim color, `w` = `style_id` (`0.0` PBR, `1.0` Cel).
    pub emissive_style: [f32; 4],
    /// `x = rim_strength`, `y = shadow_band_floor`, `z = spec_threshold`, `w = outline_width`.
    pub cel_params: [f32; 4],
    /// `xyz` = linear cel ink outline color, `w = opacity`.
    pub outline_color_pad: [f32; 4],
    /// `x = albedo_slot`, `y = normal_slot`, `z = orm_slot`, `w = alpha_cutoff_milli`.
    pub texture_slots: [u32; 4],
    /// `x = uv_scale`, `y = normal_strength`, `z = use_orm_maps (1.0/0.0)`, `w = skin_base_plus_1`.
    pub uv_normal_params: [f32; 4],
    /// `x = clearcoat (0..1)`, `y = clearcoat_roughness (0.04..1)`, `z = triplanar_scale (0=UV)`, `w = subsurface (0..1)`.
    pub pbr_ext: [f32; 4],
    /// `xyz = f64-wrapped camera-world triplanar tile phase`, `w = triplanar_sharpness`.
    pub triplanar_phase_sharp: [f32; 4],
}

/// Fixed-capacity object uniform table (`64 * 240 = 15,360` bytes, fits WebGL2 16 KiB UBO floor).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ObjectTable3d {
    /// Per-draw object uniforms indexed by `@location(3) object_index: u32`.
    pub items: [ObjectUniform3d; 64],
}

impl Default for ObjectTable3d {
    fn default() -> Self {
        Self {
            items: [ObjectUniform3d::default(); 64],
        }
    }
}

/// Procedural sky uniform (`224` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SkyUniform3d {
    /// `xyz` = camera right axis, `w` = `tan_half_fov_x`.
    pub cam_right_tan_x: [f32; 4],
    /// `xyz` = camera up axis, `w` = `tan_half_fov_y`.
    pub cam_up_tan_y: [f32; 4],
    /// `xyz` = camera forward axis, `w` = `hdr_encode_scale`.
    pub cam_forward_hdr_scale: [f32; 4],
    /// `xyz` = sun direction (legacy directional light), `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `xyz` = linear horizon color, `w = 0.0`.
    pub sky_horizon: [f32; 4],
    /// `xyz` = linear zenith color, `w = 0.0`.
    pub sky_zenith: [f32; 4],
    /// `xyz` = linear ground color, `w = 0.0`.
    pub ground_color: [f32; 4],
    /// `[enabled (0.0/1.0), rayleigh_strength, mie_strength, mie_g]`.
    pub atmo_params: [f32; 4],
    /// `[sun_disk_cos_radius, sun_disk_intensity, sun_elevation_sin, exposure_scale]`.
    pub sun_disk_params: [f32; 4],
    /// `[cloud_coverage, cloud_density, cloud_altitude, time_secs]`.
    pub cloud_params: [f32; 4],
    /// `[star_intensity, cloud_speed, night_factor, 0.0]`.
    pub star_wind_params: [f32; 4],
    /// `xyz` = linear warm sunset/dawn horizon band tint, `w = 0.0`.
    pub sunset_tint: [f32; 4],
    /// `xyz` = linear sunlit cloud scatter tint, `w = 0.0`.
    pub cloud_tint: [f32; 4],
    /// `xyz` = normalized atmospheric solar direction, `w = 0.0`.
    pub atmo_sun_dir: [f32; 4],
}

/// Bloom extract / separable blur uniform (`16` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BloomUniform3d {
    /// Extract: `threshold`, Blur: `dir_x`.
    pub param0: f32,
    /// Extract: `soft_knee`, Blur: `dir_y`.
    pub param1: f32,
    /// Extract: `hdr_decode_scale`, Blur: `texel_x`.
    pub param2: f32,
    /// Extract: `hdr_encode_scale`, Blur: `texel_y`.
    pub param3: f32,
}

/// Tonemap pass uniform (`80` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TonemapUniform3d {
    /// Exposure multiplier.
    pub exposure: f32,
    /// Inverse of HDR encode scale (`1.0` for `Rgba16Float`, `4.0` for scaled `Rgba8Unorm`).
    pub hdr_decode_scale: f32,
    /// Mode ID (`0.0` ACES, `1.0` PBR Neutral, `2.0` StylizedCel).
    pub mode: f32,
    /// Additive bloom composite strength (`0.0` when bloom disabled or in debug view).
    pub bloom_intensity: f32,
    /// `1.0` to bypass filmic tonemapping for raw diagnostic views, `0.0` for normal lit output.
    pub debug_bypass: f32,
    /// `1.0` when [`Ssr3dFeature`] reflection composite is active, `0.0` when disabled.
    pub ssr_scale: f32,
    /// `1.0` when [`DebugView3d::Ssr`] is active to visualize raw SSR buffer, `0.0` otherwise.
    pub ssr_debug: f32,
    /// Blend strength of the `16×16×16` 3D color-grading LUT (`0.0` = disabled, `1.0` = full).
    pub lut_intensity: f32,
    /// `[color_filter.r, color_filter.g, color_filter.b, saturation]`.
    pub color_filter_sat: [f32; 4],
    /// `[contrast, temperature, tint, vignette_intensity]`.
    pub grade_params: [f32; 4],
    /// `[vignette_smoothness, chromatic_aberration, output_is_srgb, 0.0]`.
    pub lens_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<InstanceGpu3d>() == 96);
    assert!(std::mem::size_of::<ShadowCascadeUniform3d>() == 16);
    assert!(std::mem::size_of::<FrameUniform3d>() == 720);
    assert!(std::mem::size_of::<ObjectUniform3d>() == 240);
    assert!(std::mem::size_of::<ObjectTable3d>() == 15_360);
    assert!(std::mem::size_of::<ObjectTable3d>() <= 16_384);
    assert!(std::mem::size_of::<SkyUniform3d>() == 224);
    assert!(std::mem::size_of::<BloomUniform3d>() == 16);
    assert!(std::mem::size_of::<TonemapUniform3d>() == 80);
};

/// Directional shadow-map depth shader (`ShaderTier::WebGl2Compat`).
pub const SHADOW_DEPTH_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct ShadowCascadeUniform3d {
    cascade_index: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> shadow_cascade: ShadowCascadeUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;

fn eval_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

@vertex
fn vs_shadow(
    @location(0) position: vec3<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    var active_model = obj.model;
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
    }
    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    let c = shadow_cascade.cascade_index;
    var clip_pos: vec4<f32>;
    if (c > 2.5) {
        clip_pos = frame.light_view_projs[3] * rel_world;
    } else if (c > 1.5) {
        clip_pos = frame.light_view_projs[2] * rel_world;
    } else if (c > 0.5) {
        clip_pos = frame.light_view_projs[1] * rel_world;
    } else {
        clip_pos = frame.light_view_projs[0] * rel_world;
    }
    // Directional CSM orthographic upstream pancaking (ADR-0010 M4 parity):
    // clamp vertices upstream of the orthographic near plane (`clip_pos.z < 0.0`, `w == 1.0`)
    // onto `z_ndc = 0.0` so tall off-frustum occluders cast shadows without near-plane clipping.
    clip_pos.z = max(clip_pos.z, 0.0);
    return clip_pos;
}

@fragment
fn fs_shadow() {}
"#;

macro_rules! shadow_cutout_wgsl {
    ($enable_header:expr, $mat_bindings:expr, $mat_sampler:expr) => {
        concat!(
            $enable_header,
            r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct ShadowCascadeUniform3d {
    cascade_index: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> shadow_cascade: ShadowCascadeUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct ShadowCutoutVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) object_index: u32,
};

fn eval_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

@vertex
fn vs_shadow_cutout(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> ShadowCutoutVsOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    let skin_rot = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    var active_model = obj.model;
    var nmat = mat3x3<f32>(
        obj.normal_c0_metallic.xyz,
        obj.normal_c1_roughness.xyz,
        obj.normal_c2_checker.xyz,
    );
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
        let c0 = inst_c0.xyz;
        let c1 = inst_c1.xyz;
        let c2 = inst_c2.xyz;
        let cof0 = cross(c1, c2);
        let cof1 = cross(c2, c0);
        let cof2 = cross(c0, c1);
        let det_inst = dot(c0, cof0);
        let inv_det = select(1.0, 1.0 / det_inst, abs(det_inst) > 1e-8);
        nmat = mat3x3<f32>(cof0 * inv_det, cof1 * inv_det, cof2 * inv_det);
    }
    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    let c = shadow_cascade.cascade_index;
    var clip_pos: vec4<f32>;
    if (c > 2.5) {
        clip_pos = frame.light_view_projs[3] * rel_world;
    } else if (c > 1.5) {
        clip_pos = frame.light_view_projs[2] * rel_world;
    } else if (c > 0.5) {
        clip_pos = frame.light_view_projs[1] * rel_world;
    } else {
        clip_pos = frame.light_view_projs[0] * rel_world;
    }
    clip_pos.z = max(clip_pos.z, 0.0);
    var out: ShadowCutoutVsOut;
    out.clip_pos = clip_pos;
    out.rel_world_pos = rel_world.xyz;
    let raw_wn = nmat * (skin_rot * normal);
    let wn_l2 = dot(raw_wn, raw_wn);
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), raw_wn * inverseSqrt(max(wn_l2, 1e-12)), wn_l2 > 1e-12);
    out.uv = uv;
    out.object_index = idx;
    return out;
}
"#,
            $mat_sampler,
            r#"
@fragment
fn fs_shadow_cutout(in: ShadowCutoutVsOut) {
    let obj = objects.items[in.object_index];
    let cutoff_milli = obj.texture_slots.w & 0xFFFFu;
    if (cutoff_milli == 0u) {
        return;
    }
    let uv_scale_xy = vec2<f32>(obj.uv_normal_params.x, obj.uv_normal_params.z);
    let tex_uv = in.uv * uv_scale_xy + obj.cel_params.yz;
    var raw_a = sample_cutout_albedo_lod0(tex_uv, obj.texture_slots.x);
    let tri_scale = obj.pbr_ext.z;
    if (tri_scale > 0.0001) {
        let ng_l2 = dot(in.world_normal, in.world_normal);
        let n_geom = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal * inverseSqrt(max(ng_l2, 1e-12)), ng_l2 > 1e-12);
        let tri_p = in.rel_world_pos * tri_scale + obj.triplanar_phase_sharp.xyz;
        let sharpness = clamp(obj.triplanar_phase_sharp.w, 1.0, 16.0);
        let bw_raw = pow(max(abs(n_geom), vec3<f32>(1e-4)), vec3<f32>(sharpness));
        let bw = bw_raw / max(bw_raw.x + bw_raw.y + bw_raw.z, 1e-4);
        raw_a = sample_cutout_albedo_lod0(tri_p.zy, obj.texture_slots.x) * bw.x
            + sample_cutout_albedo_lod0(tri_p.xz, obj.texture_slots.x) * bw.y
            + sample_cutout_albedo_lod0(tri_p.xy, obj.texture_slots.x) * bw.z;
    }
    let base_alpha = clamp(raw_a * obj.outline_color_pad.w, 0.0, 1.0);
    if (base_alpha < f32(cutoff_milli) * 0.001) {
        discard;
    }
}
"#
        )
    };
}

/// Alpha-cutout (`AlphaMode3d::Mask`) directional CSM shadow shader using native `binding_array` (`Tier3NativeModern`).
pub const SHADOW_CUTOUT_BINDING_ARRAY_WGSL: &str = shadow_cutout_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_cutout_albedo_lod0(uv: vec2<f32>, slot: u32) -> f32 {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).a;
}
"#
);

/// Alpha-cutout (`AlphaMode3d::Mask`) directional CSM shadow shader using bounded `@group(2)` maps (`ShaderTier::WebGl2Compat`).
pub const SHADOW_CUTOUT_BOUNDED_WGSL: &str = shadow_cutout_wgsl!(
    "",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_cutout_albedo_lod0(uv: vec2<f32>, _slot: u32) -> f32 {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0).a;
}
"#
);

/// Procedural skybox shader (`ShaderTier::WebGl2Compat`).
///
/// When `atmo_params.x < 0.5`, runs the legacy 3-stop gradient + solar halo path bit-identically.
/// When `atmo_params.x >= 0.5`, evaluates Rayleigh/Mie atmospheric scattering, sunset horizon band,
/// HDR sun disk, animated 3-octave trig-free FBM cloud dome, and 3D cell-hashed twinkling stars.
pub const SKY_WGSL: &str = r#"
struct SkyUniform3d {
    cam_right_tan_x: vec4<f32>,
    cam_up_tan_y: vec4<f32>,
    cam_forward_hdr_scale: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    ground_color: vec4<f32>,
    atmo_params: vec4<f32>,
    sun_disk_params: vec4<f32>,
    cloud_params: vec4<f32>,
    star_wind_params: vec4<f32>,
    sunset_tint: vec4<f32>,
    cloud_tint: vec4<f32>,
    atmo_sun_dir: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkyUniform3d;

struct SkyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: SkyVsOut;
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

fn sky_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn sky_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (vec2<f32>(3.0) - f * 2.0);
    let a = sky_hash21(i);
    let b = sky_hash21(i + vec2<f32>(1.0, 0.0));
    let c = sky_hash21(i + vec2<f32>(0.0, 1.0));
    let d = sky_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_fbm3(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.55;
    var q = p;
    sum = sum + amp * sky_value_noise(q);
    q = vec2<f32>(q.x * 1.62 - q.y * 1.18 + 13.7, q.x * 1.18 + q.y * 1.62 + 7.3);
    amp = amp * 0.48;
    sum = sum + amp * sky_value_noise(q);
    q = vec2<f32>(q.x * 1.62 - q.y * 1.18 + 13.7, q.x * 1.18 + q.y * 1.62 + 7.3);
    amp = amp * 0.48;
    sum = sum + amp * sky_value_noise(q);
    return clamp(sum, 0.0, 1.0);
}

fn sky_hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3<f32>(dot(p3, vec3<f32>(p3.y, p3.x, p3.z) + vec3<f32>(33.33)));
    return fract(vec3<f32>(
        (p3.x + p3.y) * p3.z,
        (p3.x + p3.z) * p3.y,
        (p3.y + p3.z) * p3.x,
    ));
}

fn sky_sample_stars(ray: vec3<f32>, time_secs: f32) -> vec3<f32> {
    let scaled = ray * 68.0;
    let cell = floor(scaled);
    let local = scaled - cell;
    let rnd = sky_hash33(cell);
    if (rnd.x < 0.925) {
        return vec3<f32>(0.0);
    }
    let center = vec3<f32>(0.2) + rnd * 0.6;
    let dist = length(local - center);
    let core = 1.0 - smoothstep(0.04, 0.24, dist);
    if (core <= 0.0) {
        return vec3<f32>(0.0);
    }
    let twinkle = 0.72 + 0.28 * cos(time_secs * (1.8 + rnd.y * 3.0) + rnd.z * 6.2831853);
    let bright = smoothstep(0.925, 0.998, rnd.x);
    let tint = mix(vec3<f32>(0.84, 0.90, 1.0), vec3<f32>(1.0, 0.90, 0.74), rnd.y);
    return tint * (core * twinkle * (0.45 + 1.35 * bright));
}

@fragment
fn fs_sky(in: SkyVsOut) -> @location(0) vec4<f32> {
    let ray = normalize(
        sky.cam_forward_hdr_scale.xyz
        + in.ndc.x * sky.cam_right_tan_x.w * sky.cam_right_tan_x.xyz
        + in.ndc.y * sky.cam_up_tan_y.w * sky.cam_up_tan_y.xyz
    );

    // Legacy 3-stop gradient path (bit-identical when sky_atmosphere.enabled == false).
    if (sky.atmo_params.x < 0.5) {
        let up_t = clamp(ray.y, 0.0, 1.0);
        let sky_grad = mix(sky.sky_horizon.xyz, sky.sky_zenith.xyz, pow(up_t, 0.58));
        let below_t = clamp(-ray.y * 4.0, 0.0, 1.0);
        var color = mix(sky_grad, sky.ground_color.xyz, below_t);

        let sun_dot = max(dot(ray, normalize(sky.sun_dir_intensity.xyz)), 0.0);
        let sun_halo = pow(sun_dot, 48.0) * 0.45 + pow(sun_dot, 384.0) * 1.4;
        color = color + vec3<f32>(1.0, 0.94, 0.80) * sun_halo;

        return vec4<f32>(color * sky.cam_forward_hdr_scale.w, 1.0);
    }

    // Procedural Rayleigh/Mie atmospheric sky + FBM clouds + HDR sun disk + night starfield.
    let sun_dir = normalize(sky.atmo_sun_dir.xyz);
    let sun_elev_sin = sky.sun_disk_params.z;
    let sun_dot = dot(ray, sun_dir);
    let sun_dot_pos = max(sun_dot, 0.0);

    let up_t = clamp(ray.y, 0.0, 1.0);
    let rayleigh_exp = 0.52 / max(sky.atmo_params.y, 0.25);
    let rayleigh_t = clamp(pow(max(up_t, 0.0), rayleigh_exp), 0.0, 1.0);
    var sky_col = mix(sky.sky_horizon.xyz, sky.sky_zenith.xyz, rayleigh_t);

    // Warm sunset / dawn horizon band.
    let low_sun = clamp(1.0 - abs(sun_elev_sin) * 2.6, 0.0, 1.0) * smoothstep(-0.26, 0.04, sun_elev_sin);
    let horizon_band = exp(-up_t * 4.2);
    let sun_side = 0.42 + 0.58 * sun_dot_pos * sun_dot_pos;
    sky_col = sky_col + sky.sunset_tint.xyz * (low_sun * horizon_band * sun_side * 0.85);

    // Henyey-Greenstein Mie forward scattering glow.
    let day_vis = smoothstep(-0.14, 0.08, sun_elev_sin);
    let g = clamp(sky.atmo_params.w, 0.0, 0.95);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * sun_dot, 0.02);
    let hg = min((1.0 - g2) / (12.5663706 * denom * sqrt(denom)), 4.5);
    let mie_tint = mix(sky.sunset_tint.xyz, vec3<f32>(1.0, 0.96, 0.88), smoothstep(0.05, 0.45, sun_elev_sin));
    sky_col = sky_col + mie_tint * (hg * max(sky.atmo_params.z, 0.0) * day_vis * (0.45 + 0.55 * horizon_band));

    // Crisp HDR sun disk.
    let disk_cos = clamp(sky.sun_disk_params.x, 0.95, 0.9999);
    let disk_mask = smoothstep(disk_cos - 0.0012, disk_cos + 0.0005, sun_dot)
        * smoothstep(-0.04, 0.02, ray.y)
        * smoothstep(-0.06, 0.02, sun_elev_sin);
    sky_col = sky_col + mie_tint * (disk_mask * max(sky.sun_disk_params.y, 0.0));

    // Animated 3-octave FBM procedural cloud layer.
    var cloud_alpha = 0.0;
    let cloud_cov = clamp(sky.cloud_params.x, 0.0, 1.0);
    let cloud_dens = clamp(sky.cloud_params.y, 0.0, 2.0);
    if (cloud_cov > 0.001 && cloud_dens > 0.001 && ray.y > 0.015) {
        let proj_scale = max(sky.cloud_params.z, 0.2) / (ray.y + 0.16);
        let t_sec = sky.cloud_params.w;
        let wind_spd = sky.star_wind_params.y;
        let wind = vec2<f32>(t_sec * wind_spd, t_sec * wind_spd * 0.43);
        let cuv = ray.xz * proj_scale + wind;
        let fbm = sky_fbm3(cuv);
        let threshold = 1.0 - cloud_cov;
        let raw_mask = smoothstep(threshold, threshold + 0.34, fbm);
        let horizon_fade = smoothstep(0.015, 0.18, ray.y);
        cloud_alpha = clamp(raw_mask * cloud_dens * horizon_fade, 0.0, 0.94);

        let silver = pow(sun_dot_pos, 6.0) * 0.65 * day_vis;
        let lit_top = clamp(0.55 + 0.45 * fbm, 0.0, 1.0);
        let shadow_base = sky_col * 0.58 + sky.ground_color.xyz * 0.25;
        let cloud_shaded = mix(shadow_base, sky.cloud_tint.xyz, lit_top) + mie_tint * silver;
        sky_col = mix(sky_col, cloud_shaded, cloud_alpha);
    }

    // Procedural twinkling night starfield.
    let star_str = max(sky.star_wind_params.x, 0.0) * clamp(sky.star_wind_params.z, 0.0, 1.0);
    if (star_str > 0.001 && ray.y > 0.02) {
        let star_vis = star_str * (1.0 - cloud_alpha) * smoothstep(0.02, 0.16, ray.y);
        sky_col = sky_col + sky_sample_stars(ray, sky.cloud_params.w) * star_vis;
    }

    // Lower hemisphere ground transition.
    let below_t = clamp(-ray.y * 5.0, 0.0, 1.0);
    let final_col = mix(sky_col, sky.ground_color.xyz, below_t) * max(sky.sun_disk_params.w, 0.0);
    return vec4<f32>(final_col * sky.cam_forward_hdr_scale.w, 1.0);
}
"#;

macro_rules! forward_plus_wgsl {
    ($header:literal, $cluster_binding:literal, $mat_bindings:literal, $mat_samplers:literal) => {
        concat!(
            $header,
            r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct PointLightGpu3d {
    rel_pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_dir_cos_outer: vec4<f32>,
    spot_params: vec4<f32>,
};

struct PointLightTable3d {
    items: array<PointLightGpu3d, 32>,
};

struct ClusterMasks3d {
    packed: array<vec4<u32>, 64>,
};

struct SpotShadowTable3d {
    view_projs: array<mat4x4<f32>, 4>,
    params: array<vec4<f32>, 4>,
};

struct PointShadowTable3d {
    pos_range: array<vec4<f32>, 2>,
    params: array<vec4<f32>, 2>,
};

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> light_table: PointLightTable3d;
"#,
            $cluster_binding,
            r#"
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var env_prefilter_tex: texture_2d<f32>;
@group(0) @binding(6) var brdf_lut_tex: texture_2d<f32>;
@group(0) @binding(7) var ibl_sampler: sampler;
@group(0) @binding(8) var ssao_tex: texture_2d<f32>;
@group(0) @binding(9) var<uniform> spot_shadows: SpotShadowTable3d;
@group(0) @binding(10) var spot_shadow_map: texture_depth_2d;
@group(0) @binding(11) var<uniform> point_shadows: PointShadowTable3d;
@group(0) @binding(12) var point_shadow_map: texture_depth_2d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct VsIn3d {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) object_index: u32,
    @location(4) tangent: vec4<f32>,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
};

struct VsOut3d {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) view_pos: vec3<f32>,
    @location(4) @interpolate(flat) object_index: u32,
    @location(5) world_tangent: vec4<f32>,
    @location(6) instance_tint: vec3<f32>,
};

fn eval_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

fn safe_normalize_up(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

fn safe_normalize_x(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(1.0, 0.0, 0.0), v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

@vertex
fn vs_forward(in: VsIn3d) -> VsOut3d {
    let idx = min(in.object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_skin_matrix(obj.uv_normal_params.w, in.joints_packed, in.weights);
    let skin_rot = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    let skinned_pos = skin_mat * vec4<f32>(in.position, 1.0);
    let skinned_norm = safe_normalize_up(skin_rot * in.normal);
    let skinned_tan = safe_normalize_x(skin_rot * in.tangent.xyz);

    var active_model = obj.model;
    var nmat = mat3x3<f32>(
        obj.normal_c0_metallic.xyz,
        obj.normal_c1_roughness.xyz,
        obj.normal_c2_checker.xyz,
    );
    var inst_rgb = vec3<f32>(1.0, 1.0, 1.0);
    if (in.inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(in.inst_c0, in.inst_c1, in.inst_c2, in.inst_c3);
        let c0 = in.inst_c0.xyz;
        let c1 = in.inst_c1.xyz;
        let c2 = in.inst_c2.xyz;
        let cof0 = cross(c1, c2);
        let cof1 = cross(c2, c0);
        let cof2 = cross(c0, c1);
        let det_inst = dot(c0, cof0);
        let inv_det = select(1.0, 1.0 / det_inst, abs(det_inst) > 1e-8);
        nmat = mat3x3<f32>(cof0 * inv_det, cof1 * inv_det, cof2 * inv_det);
        inst_rgb = in.inst_tint.xyz;
    }
    let m3 = mat3x3<f32>(active_model[0].xyz, active_model[1].xyz, active_model[2].xyz);
    let det_m = dot(m3[0], cross(m3[1], m3[2]));
    let det_sign = select(1.0, -1.0, det_m < 0.0);
    let world_t_raw = m3 * skinned_tan;
    let world_t = select(
        vec3<f32>(1.0, 0.0, 0.0),
        normalize(world_t_raw),
        dot(world_t_raw, world_t_raw) > 1e-12,
    );
    let rel_world = active_model * skinned_pos;
    var out: VsOut3d;
    out.clip_pos = frame.view_proj * rel_world;
    out.rel_world_pos = rel_world.xyz;
    out.world_normal = safe_normalize_up(nmat * skinned_norm);
    out.uv = in.uv;
    out.view_pos = (frame.view * rel_world).xyz;
    out.object_index = idx;
    out.world_tangent = vec4<f32>(world_t, in.tangent.w * det_sign);
    out.instance_tint = inst_rgb;
    return out;
}
"#,
            $mat_samplers,
            r#"
const PI: f32 = 3.14159265;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let t = clamp(1.0 - cos_theta, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (vec3<f32>(1.0) - f0) * (t2 * t2 * t);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let t = clamp(1.0 - cos_theta, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * (t2 * t2 * t);
}

fn oct_encode_env(dir: vec3<f32>) -> vec2<f32> {
    let n = normalize(dir);
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = vec2<f32>(n.x / denom, n.z / denom);
    if (n.y < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sz = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sz);
    }
    return p * 0.5 + vec2<f32>(0.5);
}

fn decode_env_hdr(enc: vec3<f32>) -> vec3<f32> {
    let c = clamp(enc, vec3<f32>(0.0), vec3<f32>(0.98));
    return c / max(vec3<f32>(1.0) - c, vec3<f32>(0.02));
}

fn eval_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let d = distribution_ggx(n_dot_h, roughness);
    let g = geometry_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(h_dot_v, f0);

    let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;
    return (diff + spec) * radiance * n_dot_l;
}

fn eval_clearcoat_light(
    n_coat: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    clearcoat: f32,
    coat_roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n_coat, l), 0.0);
    if (n_dot_l <= 0.0 || clearcoat <= 0.001) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n_coat, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n_coat, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);
    let r = clamp(coat_roughness, 0.04, 1.0);
    let ndf = distribution_ggx(n_dot_h, r);
    let g = geometry_smith(n_dot_v, n_dot_l, r);
    let t = clamp(1.0 - h_dot_v, 0.0, 1.0);
    let t2 = t * t;
    let f = 0.04 + 0.96 * (t2 * t2 * t);
    let spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    return radiance * (spec * clearcoat * n_dot_l);
}

fn eval_subsurface_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    sss: f32,
) -> vec3<f32> {
    if (sss <= 0.001) {
        return vec3<f32>(0.0);
    }
    let ndotl_raw = dot(n, l);
    let wrap = max((ndotl_raw + 0.5) / 1.5, 0.0) - max(ndotl_raw, 0.0);
    let back_h = normalize(l + n * 0.35);
    let trans = pow(clamp(dot(v, -back_h), 0.0, 1.0), 3.0);
    let scatter_tint = albedo * vec3<f32>(1.0, 0.52, 0.34);
    return radiance * scatter_tint * (sss * (1.0 - metallic) * (max(wrap, 0.0) * 0.45 + trans * 0.85));
}

fn cel_band(x: f32, floor_band: f32) -> f32 {
    let b1 = smoothstep(0.18, 0.22, x);
    let b2 = smoothstep(0.58, 0.62, x);
    return mix(floor_band, mix(0.58, 1.0, b2), b1);
}

fn quantize_stylized_band_3d(val: f32, bands_f: f32) -> f32 {
    let v = max(val, 0.0);
    if (bands_f < 0.5) {
        return v;
    }
    let b = max(floor(bands_f + 0.5), 1.0);
    return floor(v * b + 0.5) / b;
}

fn eval_sh_irradiance(n: vec3<f32>) -> vec3<f32> {
    let res = frame.sh_irradiance[0].xyz
        + frame.sh_irradiance[1].xyz * n.y
        + frame.sh_irradiance[2].xyz * n.z
        + frame.sh_irradiance[3].xyz * n.x
        + frame.sh_irradiance[4].xyz * (n.x * n.y)
        + frame.sh_irradiance[5].xyz * (n.y * n.z)
        + frame.sh_irradiance[6].xyz * (3.0 * n.z * n.z - 1.0)
        + frame.sh_irradiance[7].xyz * (n.x * n.z)
        + frame.sh_irradiance[8].xyz * (n.x * n.x - n.y * n.y);
    return max(res, vec3<f32>(0.0));
}

fn sample_shadow_tile(
    light_clip: vec4<f32>,
    tile_offset: vec2<f32>,
    depth_bias: f32,
    texel_half: f32,
) -> vec2<f32> {
    let proj = light_clip.xyz / max(light_clip.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    let in_bounds = uv.x >= 0.004 && uv.x <= 0.996 && uv.y >= 0.004 && uv.y <= 0.996 && depth >= 0.0 && depth <= 1.0;
    let pad = 2.0 * texel_half;
    let atlas_u = clamp(tile_offset.x + uv.x * 0.5, tile_offset.x + pad, tile_offset.x + 0.5 - pad);
    let atlas_v = clamp(tile_offset.y + uv.y * 0.5, tile_offset.y + pad, tile_offset.y + 0.5 - pad);
    let base_uv = vec2<f32>(atlas_u, atlas_v);
    let ref_depth = clamp(depth - depth_bias, 0.0, 1.0);

    // Executed unconditionally in uniform control flow for WebGPU + GLSL ES 3.00 compliance.
    let s0 = textureSampleCompare(shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_half, -texel_half), ref_depth);
    let s1 = textureSampleCompare(shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_half, -texel_half), ref_depth);
    let s2 = textureSampleCompare(shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_half,  texel_half), ref_depth);
    let s3 = textureSampleCompare(shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_half,  texel_half), ref_depth);
    let pcf = (s0 + s1 + s2 + s3) * 0.25;
    return vec2<f32>(select(1.0, pcf, in_bounds), select(0.0, 1.0, in_bounds));
}

fn sample_csm_shadow_pcf(
    rel_world_pos: vec3<f32>,
    view_pos: vec3<f32>,
) -> vec2<f32> {
    let texel_half = frame.viewport_cluster.w * 0.5;
    let p4 = vec4<f32>(rel_world_pos, 1.0);
    // All 4 tiles of the 2x2 atlas sampled unconditionally in uniform control flow.
    let c0 = sample_shadow_tile(frame.light_view_projs[0] * p4, vec2<f32>(0.0, 0.0), 0.0020, texel_half);
    let c1 = sample_shadow_tile(frame.light_view_projs[1] * p4, vec2<f32>(0.5, 0.0), 0.0028, texel_half);
    let c2 = sample_shadow_tile(frame.light_view_projs[2] * p4, vec2<f32>(0.0, 0.5), 0.0038, texel_half);
    let c3 = sample_shadow_tile(frame.light_view_projs[3] * p4, vec2<f32>(0.5, 0.5), 0.0052, texel_half);

    let view_d = max(-view_pos.z, 0.0);
    let s0 = max(frame.csm_params.x, 0.5);
    let s1 = max(frame.csm_params.y, s0 + 0.5);
    let s2 = max(frame.csm_params.z, s1 + 0.5);
    let max_d = max(frame.csm_params.w, s2 + 0.5);

    let has_c0 = c0.y > 0.5;
    let has_c1 = c1.y > 0.5;
    let has_c2 = c2.y > 0.5;
    let has_c3 = c3.y > 0.5;

    if (frame.debug_params.y > 1.5) {
        var ob_shadow = 1.0;
        var ob_cascade_t = 4.0;
        if (has_c0) {
            ob_shadow = c0.x;
            ob_cascade_t = 0.0;
        } else if (has_c1) {
            ob_shadow = c1.x;
            ob_cascade_t = 1.0;
        } else if (has_c2) {
            ob_shadow = c2.x;
            ob_cascade_t = 2.0;
        } else if (has_c3) {
            ob_shadow = c3.x;
            ob_cascade_t = 3.0;
        }
        return vec2<f32>(mix(1.0, ob_shadow, frame.sun_color_shadow.w), ob_cascade_t);
    }

    var combined = 1.0;
    var cascade_t = 4.0;
    if (view_d < s0 && has_c0) {
        let bw = clamp(s0 * 0.16, 0.25, 1.5);
        let b = smoothstep(s0 - bw, s0, view_d);
        combined = select(c0.x, mix(c0.x, c1.x, b), has_c1);
        cascade_t = select(0.0, b, has_c1);
    } else if (view_d < s1 && has_c1) {
        let bw = clamp((s1 - s0) * 0.18, 0.35, 2.0);
        let b = smoothstep(s1 - bw, s1, view_d);
        combined = select(c1.x, mix(c1.x, c2.x, b), has_c2);
        cascade_t = select(1.0, 1.0 + b, has_c2);
    } else if (view_d < s2 && has_c2) {
        let bw = clamp((s2 - s1) * 0.18, 0.45, 2.5);
        let b = smoothstep(s2 - bw, s2, view_d);
        combined = select(c2.x, mix(c2.x, c3.x, b), has_c3);
        cascade_t = select(2.0, 2.0 + b, has_c3);
    } else if (view_d < max_d && has_c3) {
        combined = c3.x;
        cascade_t = 3.0;
    }

    let fade_out = smoothstep(max_d * 0.88, max_d, view_d);
    let raw_shadow = mix(combined, 1.0, fade_out);
    let shadow = mix(1.0, raw_shadow, frame.sun_color_shadow.w);
    return vec2<f32>(shadow, cascade_t);
}

fn sample_spot_shadow_tile(
    light_clip: vec4<f32>,
    tile_offset: vec2<f32>,
    params: vec4<f32>,
) -> f32 {
    let enabled = params.x > 0.5;
    let bias = params.y;
    let texel_half = params.z;
    let in_front = light_clip.w > 0.001;
    let inv_w = 1.0 / max(light_clip.w, 1e-4);
    let proj = light_clip.xyz * inv_w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    let in_bounds = enabled && in_front
        && uv.x >= 0.004 && uv.x <= 0.996
        && uv.y >= 0.004 && uv.y <= 0.996
        && depth >= 0.0 && depth <= 1.0;
    let pad = 2.0 * texel_half;
    let au = clamp(tile_offset.x + uv.x * 0.5, tile_offset.x + pad, tile_offset.x + 0.5 - pad);
    let av = clamp(tile_offset.y + uv.y * 0.5, tile_offset.y + pad, tile_offset.y + 0.5 - pad);
    let base_uv = vec2<f32>(au, av);
    let ref_d = clamp(depth - bias, 0.0, 1.0);

    // Executed unconditionally in uniform control flow for WebGPU + GLSL ES 3.00 compliance.
    let s0 = textureSampleCompare(spot_shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_half, -texel_half), ref_d);
    let s1 = textureSampleCompare(spot_shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_half, -texel_half), ref_d);
    let s2 = textureSampleCompare(spot_shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_half,  texel_half), ref_d);
    let s3 = textureSampleCompare(spot_shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_half,  texel_half), ref_d);
    let pcf = (s0 + s1 + s2 + s3) * 0.25;
    return select(1.0, pcf, in_bounds);
}

fn sample_spot_shadows_pcf(rel_world_pos: vec3<f32>) -> vec4<f32> {
    let p4 = vec4<f32>(rel_world_pos, 1.0);
    let v0 = sample_spot_shadow_tile(spot_shadows.view_projs[0] * p4, vec2<f32>(0.0, 0.0), spot_shadows.params[0]);
    let v1 = sample_spot_shadow_tile(spot_shadows.view_projs[1] * p4, vec2<f32>(0.5, 0.0), spot_shadows.params[1]);
    let v2 = sample_spot_shadow_tile(spot_shadows.view_projs[2] * p4, vec2<f32>(0.0, 0.5), spot_shadows.params[2]);
    let v3 = sample_spot_shadow_tile(spot_shadows.view_projs[3] * p4, vec2<f32>(0.5, 0.5), spot_shadows.params[3]);
    return vec4<f32>(v0, v1, v2, v3);
}

fn eval_spot_shadow_slot(slot_encoded: f32, spot_vis: vec4<f32>) -> f32 {
    if (slot_encoded > 3.5) {
        return spot_vis.w;
    } else if (slot_encoded > 2.5) {
        return spot_vis.z;
    } else if (slot_encoded > 1.5) {
        return spot_vis.y;
    } else if (slot_encoded > 0.5) {
        return spot_vis.x;
    }
    return 1.0;
}

fn sample_point_shadow_slot(
    rel_world_pos: vec3<f32>,
    pos_range: vec4<f32>,
    params: vec4<f32>,
    slot_row_base: f32,
) -> f32 {
    let enabled = params.x > 0.5;
    let bias = params.y;
    let near_p = max(params.z, 0.01);
    let far_p = max(pos_range.w, near_p + 0.2);
    let d = rel_world_pos - pos_range.xyz;
    let ax = abs(d.x);
    let ay = abs(d.y);
    let az = abs(d.z);

    var face: u32 = 5u;
    var axis: f32 = az;
    var sc: f32 = d.x;
    var tc: f32 = d.y;
    if (ax >= ay && ax >= az) {
        axis = ax;
        if (d.x >= 0.0) {
            face = 0u;
            sc = d.z;
            tc = d.y;
        } else {
            face = 1u;
            sc = -d.z;
            tc = d.y;
        }
    } else if (ay >= ax && ay >= az) {
        axis = ay;
        if (d.y >= 0.0) {
            face = 2u;
            sc = d.x;
            tc = d.z;
        } else {
            face = 3u;
            sc = d.x;
            tc = -d.z;
        }
    } else if (d.z >= 0.0) {
        face = 4u;
        axis = az;
        sc = -d.x;
        tc = d.y;
    }

    let safe_axis = max(axis, 1e-4);
    let u = clamp(0.5 + 0.5 * (sc / safe_axis), 0.0, 1.0);
    let v = clamp(0.5 - 0.5 * (tc / safe_axis), 0.0, 1.0);
    let depth = (far_p * (safe_axis - near_p)) / (safe_axis * (far_p - near_p));
    let in_bounds = enabled
        && safe_axis >= near_p
        && safe_axis <= far_p
        && depth >= 0.0
        && depth <= 1.0;

    let col_f = f32(face % 3u);
    let row_f = slot_row_base + f32(face / 3u);
    let tile_w = 1.0 / 3.0;
    let tile_h = 0.25;
    let texel_u = params.w;
    let texel_v = texel_u * 0.75;
    let pad_u = 2.5 * texel_u;
    let pad_v = 2.5 * texel_v;
    let ox = col_f * tile_w;
    let oy = row_f * tile_h;
    let au = clamp(ox + u * tile_w, ox + pad_u, ox + tile_w - pad_u);
    let av = clamp(oy + v * tile_h, oy + pad_v, oy + tile_h - pad_v);
    let base_uv = vec2<f32>(au, av);
    let ref_d = clamp(depth - bias, 0.0, 1.0);

    // Executed unconditionally in uniform control flow for WebGPU + GLSL ES 3.00 compliance.
    let s0 = textureSampleCompare(point_shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_u, -texel_v), ref_d);
    let s1 = textureSampleCompare(point_shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_u, -texel_v), ref_d);
    let s2 = textureSampleCompare(point_shadow_map, shadow_sampler, base_uv + vec2<f32>(-texel_u,  texel_v), ref_d);
    let s3 = textureSampleCompare(point_shadow_map, shadow_sampler, base_uv + vec2<f32>( texel_u,  texel_v), ref_d);
    let pcf = (s0 + s1 + s2 + s3) * 0.25;
    return select(1.0, pcf, in_bounds);
}

fn sample_point_shadows_pcf(rel_world_pos: vec3<f32>) -> vec2<f32> {
    let v0 = sample_point_shadow_slot(rel_world_pos, point_shadows.pos_range[0], point_shadows.params[0], 0.0);
    let v1 = sample_point_shadow_slot(rel_world_pos, point_shadows.pos_range[1], point_shadows.params[1], 2.0);
    return vec2<f32>(v0, v1);
}

fn eval_point_shadow_slot(slot_encoded: f32, point_vis: vec2<f32>) -> f32 {
    if (slot_encoded > 1.5) {
        return point_vis.y;
    } else if (slot_encoded > 0.5) {
        return point_vis.x;
    }
    return 1.0;
}

fn fetch_cluster_mask(frag_xy: vec2<f32>, view_pos: vec3<f32>, clip_z: f32) -> u32 {
    let grid_x = frame.counts.y;
    let grid_y = frame.counts.z;
    let grid_z = frame.counts.w;

    let u = clamp((frag_xy.x - frame.sh_irradiance[4].w) / max(frame.viewport_cluster.x, 1.0), 0.0, 0.9999);
    let v = clamp((frag_xy.y - frame.sh_irradiance[5].w) / max(frame.viewport_cluster.y, 1.0), 0.0, 0.9999);
    let cx = min(u32(u * f32(grid_x)), grid_x - 1u);
    let cy = min(u32(v * f32(grid_y)), grid_y - 1u);

    var cz: u32 = 0u;
    if (frame.debug_params.y > 1.5) {
        let z_lin = clamp(clip_z, 0.0, 0.9999);
        cz = min(u32(z_lin * f32(grid_z)), grid_z - 1u);
    } else {
        let near_p = frame.sky_horizon_near.w;
        let far_p = frame.sky_zenith_far.w;
        let view_d = clamp(-view_pos.z, near_p, far_p);
        let z_norm = clamp(log(view_d / near_p) / max(frame.viewport_cluster.z, 1e-4), 0.0, 0.9999);
        cz = min(u32(z_norm * f32(grid_z)), grid_z - 1u);
    }

    let cidx = cz * (grid_x * grid_y) + cy * grid_x + cx;
    let packed = clusters.packed[cidx >> 2u];
    let lane = cidx & 3u;
    return select(
        select(packed.x, packed.y, lane == 1u),
        select(packed.z, packed.w, lane == 3u),
        lane >= 2u,
    );
}

struct ForwardShadeEval3d {
    hdr_out: vec4<f32>,
    linear_rgb: vec3<f32>,
    alpha: f32,
    tonemap_influence: f32,
    lamp_share: f32,
};

fn shade_forward_full(in: VsOut3d, is_transparent: bool, front_facing: bool) -> ForwardShadeEval3d {
    let obj = objects.items[in.object_index];
    let uv_scale_xy = vec2<f32>(obj.uv_normal_params.x, obj.uv_normal_params.z);
    let tex_uv = in.uv * uv_scale_xy + obj.cel_params.yz;
    let face_sign = select(-1.0, 1.0, front_facing);
    let n_geom = safe_normalize_up(in.world_normal) * face_sign;
    let n_strength = max(obj.uv_normal_params.y, 0.0);

    let orm_slot = obj.texture_slots.z & 0xFFFFu;
    let use_orm = (obj.texture_slots.z & 0x10000u) != 0u;
    let emissive_slot = (obj.texture_slots.w >> 16u) & 0xFFFFu;
    let cutoff_milli = obj.texture_slots.w & 0xFFFFu;

    var raw_albedo_rgba = sample_mat_albedo(tex_uv, obj.texture_slots.x);
    let raw_normal_uv = sample_mat_normal(tex_uv, obj.texture_slots.y);
    var raw_orm_tex = sample_mat_orm(tex_uv, orm_slot);
    var raw_emissive_tex = sample_mat_emissive(tex_uv, emissive_slot);

    // Gram-Schmidt tangent-space normal mapping (identity when normal_strength == 0.0 or flat map),
    // with Khronos glTF 2.0 doubleSided (-T, -B, -N) back-face normal flip via @builtin(front_facing).
    let t_raw = in.world_tangent.xyz;
    let t_proj = t_raw - n_geom * dot(n_geom, t_raw);
    let t_ortho = normalize(select(vec3<f32>(1.0, 0.0, 0.0), t_proj, dot(t_proj, t_proj) > 1e-6));
    let b_ortho = cross(n_geom, t_ortho) * in.world_tangent.w;
    let ts_raw = raw_normal_uv * 2.0 - vec3<f32>(1.0);
    let ts_n = normalize(vec3<f32>(ts_raw.xy * n_strength, max(ts_raw.z, 0.05)));
    var n = normalize(t_ortho * (ts_n.x * face_sign) + b_ortho * ts_n.y + n_geom * ts_n.z);

    // Seamless camera-relative-f64 world-locked triplanar projection (Albedo + Whiteout Normal + ORM + Emissive)
    // when obj.pbr_ext.z (triplanar_scale) > 0.0. Uses explicit LOD 0 so control flow stays WebGL2-clean.
    let tri_scale = obj.pbr_ext.z;
    if (tri_scale > 0.0001) {
        let tri_p = in.rel_world_pos * tri_scale + obj.triplanar_phase_sharp.xyz;
        let sharpness = clamp(obj.triplanar_phase_sharp.w, 1.0, 16.0);
        let bw_raw = pow(max(abs(n_geom), vec3<f32>(1e-4)), vec3<f32>(sharpness));
        let bw = bw_raw / max(bw_raw.x + bw_raw.y + bw_raw.z, 1e-4);
        let uv_x = tri_p.zy;
        let uv_y = tri_p.xz;
        let uv_z = tri_p.xy;

        raw_albedo_rgba = sample_mat_albedo_lod0(uv_x, obj.texture_slots.x) * bw.x
            + sample_mat_albedo_lod0(uv_y, obj.texture_slots.x) * bw.y
            + sample_mat_albedo_lod0(uv_z, obj.texture_slots.x) * bw.z;
        raw_orm_tex = sample_mat_orm_lod0(uv_x, orm_slot) * bw.x
            + sample_mat_orm_lod0(uv_y, orm_slot) * bw.y
            + sample_mat_orm_lod0(uv_z, orm_slot) * bw.z;
        raw_emissive_tex = sample_mat_emissive_lod0(uv_x, emissive_slot) * bw.x
            + sample_mat_emissive_lod0(uv_y, emissive_slot) * bw.y
            + sample_mat_emissive_lod0(uv_z, emissive_slot) * bw.z;

        let tnx_raw = sample_mat_normal_lod0(uv_x, obj.texture_slots.y) * 2.0 - vec3<f32>(1.0);
        let tny_raw = sample_mat_normal_lod0(uv_y, obj.texture_slots.y) * 2.0 - vec3<f32>(1.0);
        let tnz_raw = sample_mat_normal_lod0(uv_z, obj.texture_slots.y) * 2.0 - vec3<f32>(1.0);
        let tnx = normalize(vec3<f32>(tnx_raw.xy * n_strength, max(tnx_raw.z, 0.05)));
        let tny = normalize(vec3<f32>(tny_raw.xy * n_strength, max(tny_raw.z, 0.05)));
        let tnz = normalize(vec3<f32>(tnz_raw.xy * n_strength, max(tnz_raw.z, 0.05)));
        let sx = select(-1.0, 1.0, n_geom.x >= 0.0);
        let sy = select(-1.0, 1.0, n_geom.y >= 0.0);
        let sz = select(-1.0, 1.0, n_geom.z >= 0.0);
        let wx_n = vec3<f32>(tnx.z * sx, tnx.y, tnx.x);
        let wy_n = vec3<f32>(tny.x, tny.z * sy, tny.y);
        let wz_n = vec3<f32>(tnz.x, tnz.y, tnz.z * sz);
        n = normalize(wx_n * bw.x + wy_n * bw.y + wz_n * bw.z);
    }
    let raw_albedo_tex = raw_albedo_rgba.rgb;

    let base_alpha = clamp(raw_albedo_rgba.a * obj.outline_color_pad.w, 0.0, 1.0);
    if (cutoff_milli > 0u) {
        let cutoff = f32(cutoff_milli) * 0.001;
        if (base_alpha < cutoff) {
            discard;
        }
    }

    // Camera is at origin (0, 0, 0) in camera-relative world space for Perspective;
    // Orthographic and Oblique2p5d evaluate parallel view vectors.
    var v: vec3<f32>;
    if (frame.debug_params.y < 0.5) {
        v = safe_normalize_up(-in.rel_world_pos);
    } else if (frame.debug_params.y < 1.5) {
        v = safe_normalize_up(vec3<f32>(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    } else {
        v = safe_normalize_up(vec3<f32>(frame.debug_params.z, 1.0, frame.debug_params.w));
    }
    let n_dot_v = max(dot(n, v), 1e-4);

    // Decode sRGB albedo texture to linear and multiply with authored base_color + per-instance tint.
    let albedo_tex_lin = pow(max(raw_albedo_tex, vec3<f32>(0.0)), vec3<f32>(2.2));
    var albedo = obj.base_color_tonemap.xyz * albedo_tex_lin * in.instance_tint;
    let checker_scale = obj.normal_c2_checker.w;
    if (checker_scale > 0.0) {
        let cx = i32(floor(in.uv.x * checker_scale));
        let cy = i32(floor(in.uv.y * checker_scale));
        let odd = ((cx + cy) & 1) != 0;
        let tint = select(1.06, 0.78, odd);
        albedo = albedo * tint;
    }

    let ao = select(1.0, clamp(raw_orm_tex.r, 0.05, 1.0), use_orm);
    let screen_uv = clamp(
        in.clip_pos.xy / max(frame.viewport_cluster.xy, vec2<f32>(1.0)),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    let ssao_factor = select(
        clamp(textureSampleLevel(ssao_tex, ibl_sampler, screen_uv, 0.0).r, 0.14, 1.0),
        1.0,
        is_transparent,
    );
    let roughness = clamp(
        select(obj.normal_c1_roughness.w, obj.normal_c1_roughness.w * raw_orm_tex.g, use_orm),
        0.04,
        1.0,
    );
    let metallic = clamp(
        select(obj.normal_c0_metallic.w, obj.normal_c0_metallic.w * raw_orm_tex.b, use_orm),
        0.0,
        1.0,
    );
    let is_stylized = obj.emissive_style.w > 2.5;
    let is_unlit = !is_stylized && obj.emissive_style.w > 1.5;
    let is_cel = !is_stylized && !is_unlit && obj.emissive_style.w > 0.5;
    let csm_eval = sample_csm_shadow_pcf(in.rel_world_pos, in.view_pos);
    let shadow = csm_eval.x;
    let cascade_t = csm_eval.y;
    let spot_vis = sample_spot_shadows_pcf(in.rel_world_pos);
    let point_vis = sample_point_shadows_pcf(in.rel_world_pos);
    let cluster_mask = fetch_cluster_mask(in.clip_pos.xy, in.view_pos, in.clip_pos.z);

    let sun_l = normalize(frame.sun_dir_intensity.xyz);
    let sun_rad = frame.sun_color_shadow.xyz * frame.sun_dir_intensity.w;

    var color = vec3<f32>(0.0);
    var lamp_contrib_rgb = vec3<f32>(0.0);
    var env_spec_dbg = vec3<f32>(0.0);
    if (is_unlit) {
        let emissive_tex_lin = pow(max(raw_emissive_tex, vec3<f32>(0.0)), vec3<f32>(2.2));
        let emissive_hdr = obj.emissive_style.xyz * emissive_tex_lin;
        lamp_contrib_rgb = emissive_hdr;
        color = max(albedo + emissive_hdr, vec3<f32>(0.0));
    } else if (is_stylized) {
        // --- Stylized Painted-Art Banded Shading (`ADR-0007` / `ADR-0010` 2D/3D coexistence) ---
        let inv_ref = max(obj.outline_color_pad.x, 0.05);
        let wrap_w = clamp(obj.outline_color_pad.y, 0.0, 1.0);
        let max_gain = max(obj.outline_color_pad.z, 0.25);
        let bands_f = obj.cel_params.w;

        let amb_illum = eval_sh_irradiance(n) * (ao * ssao_factor);
        let sun_wrapped = clamp((dot(n, sun_l) + wrap_w) / (1.0 + wrap_w), 0.0, 1.0) * shadow;
        let sun_band = quantize_stylized_band_3d(sun_wrapped, bands_f);
        var total_illum = amb_illum + sun_rad * sun_band;
        var local_stylized_illum = vec3<f32>(0.0);

        let light_count = min(frame.counts.x, 32u);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            if ((cluster_mask & (1u << i)) == 0u) {
                continue;
            }
            let lp = light_table.items[i];
            let to_light = lp.rel_pos_radius.xyz - in.rel_world_pos;
            let dist = length(to_light);
            let radius = max(lp.rel_pos_radius.w, 0.01);
            if (dist < radius) {
                let ratio = dist / radius;
                let window = max(1.0 - ratio * ratio, 0.0);
                let l_dir = to_light / max(dist, 1e-4);
                var cone: f32 = 1.0;
                var local_vis_i: f32 = 1.0;
                if (lp.spot_dir_cos_outer.w > -1.5) {
                    let cos_theta = dot(-l_dir, lp.spot_dir_cos_outer.xyz);
                    let t_cone = clamp((cos_theta - lp.spot_dir_cos_outer.w) * lp.spot_params.x, 0.0, 1.0);
                    cone = t_cone * t_cone * (3.0 - 2.0 * t_cone);
                    local_vis_i = eval_spot_shadow_slot(lp.spot_params.z, spot_vis);
                } else {
                    local_vis_i = eval_point_shadow_slot(lp.spot_params.z, point_vis);
                }
                let atten = ((window * window) / (dist * dist + 0.25)) * cone * local_vis_i;
                if (atten > 1e-5) {
                    let local_wrapped = clamp((dot(n, l_dir) + wrap_w) / (1.0 + wrap_w), 0.0, 1.0);
                    let local_band = quantize_stylized_band_3d(local_wrapped, bands_f);
                    let lp_i = lp.color_intensity.xyz * (lp.color_intensity.w * atten * local_band);
                    total_illum = total_illum + lp_i;
                    local_stylized_illum = local_stylized_illum + lp_i;
                }
            }
        }

        let gain = clamp(total_illum * inv_ref, vec3<f32>(0.0), vec3<f32>(max_gain));
        let rim_pow = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.4);
        let rim_step = select(rim_pow, smoothstep(0.42, 0.50, rim_pow), bands_f >= 1.5) * obj.cel_params.x;
        let rim_col = mix(sun_rad * 0.35 + amb_illum, vec3<f32>(1.0), 0.25) * (rim_step * shadow);
        let emissive_tex_lin = pow(max(raw_emissive_tex, vec3<f32>(0.0)), vec3<f32>(2.2));
        let emissive_hdr = obj.emissive_style.xyz * emissive_tex_lin;
        lamp_contrib_rgb = albedo * clamp(local_stylized_illum * inv_ref, vec3<f32>(0.0), vec3<f32>(max_gain)) + emissive_hdr;
        color = max(albedo * gain + albedo * rim_col + emissive_hdr, vec3<f32>(0.0));
    } else if (!is_cel) {
        // --- Clean Metallic-Roughness PBR (Cook-Torrance GGX + SH Diffuse + Split-Sum Specular IBL) ---
        let irradiance = eval_sh_irradiance(n);
        let f0_amb = mix(vec3<f32>(0.04), albedo, metallic);
        let k_s_amb = fresnel_schlick_roughness(n_dot_v, f0_amb, roughness);
        let k_d_amb = (vec3<f32>(1.0) - k_s_amb) * (1.0 - metallic);
        let refl_dir = reflect(-v, n);
        let env_uv = oct_encode_env(refl_dir);
        let prefiltered = decode_env_hdr(
            textureSampleLevel(env_prefilter_tex, ibl_sampler, env_uv, roughness * 4.0).rgb
        );
        let brdf = textureSampleLevel(
            brdf_lut_tex,
            ibl_sampler,
            vec2<f32>(clamp(n_dot_v, 0.01, 0.99), clamp(roughness, 0.01, 0.99)),
            0.0,
        ).rg;
        let env_spec = prefiltered * (f0_amb * brdf.x + vec3<f32>(brdf.y));
        env_spec_dbg = env_spec;
        let ambient = (irradiance * k_d_amb * albedo + env_spec) * (ao * ssao_factor);
        let clearcoat = clamp(obj.pbr_ext.x, 0.0, 1.0);
        let coat_roughness = clamp(obj.pbr_ext.y, 0.04, 1.0);
        let sss = clamp(obj.pbr_ext.w, 0.0, 1.0);

        var base_lit = ambient + eval_pbr_light(n, v, sun_l, sun_rad * shadow, albedo, metallic, roughness);
        var coat_direct = vec3<f32>(0.0);
        if (clearcoat > 0.001) {
            coat_direct = coat_direct + eval_clearcoat_light(n_geom, v, sun_l, sun_rad * shadow, clearcoat, coat_roughness);
        }
        if (sss > 0.001) {
            base_lit = base_lit + eval_subsurface_light(
                n,
                v,
                sun_l,
                sun_rad * mix(0.35, 1.0, shadow),
                albedo,
                metallic,
                sss,
            );
        }

        let light_count = min(frame.counts.x, 32u);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            if ((cluster_mask & (1u << i)) == 0u) {
                continue;
            }
            let lp = light_table.items[i];
            let to_light = lp.rel_pos_radius.xyz - in.rel_world_pos;
            let dist = length(to_light);
            let radius = max(lp.rel_pos_radius.w, 0.01);
            if (dist < radius) {
                let ratio = dist / radius;
                let window = max(1.0 - ratio * ratio, 0.0);
                let l_dir = to_light / max(dist, 1e-4);
                var cone: f32 = 1.0;
                var local_vis_i: f32 = 1.0;
                if (lp.spot_dir_cos_outer.w > -1.5) {
                    let cos_theta = dot(-l_dir, lp.spot_dir_cos_outer.xyz);
                    let t_cone = clamp((cos_theta - lp.spot_dir_cos_outer.w) * lp.spot_params.x, 0.0, 1.0);
                    cone = t_cone * t_cone * (3.0 - 2.0 * t_cone);
                    local_vis_i = eval_spot_shadow_slot(lp.spot_params.z, spot_vis);
                } else {
                    local_vis_i = eval_point_shadow_slot(lp.spot_params.z, point_vis);
                }
                let atten = ((window * window) / (dist * dist + 0.25)) * cone * local_vis_i;
                if (atten > 1e-5) {
                    let rad = lp.color_intensity.xyz * (lp.color_intensity.w * atten);
                    let lp_pbr = eval_pbr_light(n, v, l_dir, rad, albedo, metallic, roughness);
                    base_lit = base_lit + lp_pbr;
                    lamp_contrib_rgb = lamp_contrib_rgb + lp_pbr;
                    if (clearcoat > 0.001) {
                        let lp_coat = eval_clearcoat_light(n_geom, v, l_dir, rad, clearcoat, coat_roughness);
                        coat_direct = coat_direct + lp_coat;
                        lamp_contrib_rgb = lamp_contrib_rgb + lp_coat;
                    }
                    if (sss > 0.001) {
                        let lp_sss = eval_subsurface_light(n, v, l_dir, rad, albedo, metallic, sss);
                        base_lit = base_lit + lp_sss;
                        lamp_contrib_rgb = lamp_contrib_rgb + lp_sss;
                    }
                }
            }
        }

        let emissive_tex_lin = pow(max(raw_emissive_tex, vec3<f32>(0.0)), vec3<f32>(2.2));
        let emissive_hdr = obj.emissive_style.xyz * emissive_tex_lin;
        lamp_contrib_rgb = lamp_contrib_rgb + emissive_hdr;
        if (clearcoat > 0.001) {
            let n_dot_v_coat = max(dot(n_geom, v), 1e-4);
            let t_c = clamp(1.0 - n_dot_v_coat, 0.0, 1.0);
            let t_c2 = t_c * t_c;
            let f_coat_v = 0.04 + 0.96 * (t_c2 * t_c2 * t_c);
            let coat_atten = 1.0 - clearcoat * f_coat_v;
            let coat_refl = reflect(-v, n_geom);
            let coat_env = decode_env_hdr(
                textureSampleLevel(env_prefilter_tex, ibl_sampler, oct_encode_env(coat_refl), coat_roughness * 4.0).rgb
            );
            let coat_brdf = textureSampleLevel(
                brdf_lut_tex,
                ibl_sampler,
                vec2<f32>(clamp(n_dot_v_coat, 0.01, 0.99), clamp(coat_roughness, 0.01, 0.99)),
                0.0,
            ).rg;
            let coat_ibl = coat_env * (0.04 * coat_brdf.x + coat_brdf.y) * clearcoat * (ao * ssao_factor);
            env_spec_dbg = env_spec_dbg * coat_atten + coat_ibl;
            color = base_lit * coat_atten + coat_ibl + coat_direct + emissive_hdr;
        } else {
            color = base_lit + emissive_hdr;
        }
    } else {
        // --- Stylized Cel-Banded Shading (shadows enter BEFORE banding!) ---
        let shadow_floor = 0.20;
        let sun_ndotl = max(dot(n, sun_l), 0.0) * shadow;
        let band = cel_band(sun_ndotl, shadow_floor);
        // Cool-shifted shadow tint avoids muddy grey shadows on stylized characters.
        let shadow_tint = mix(vec3<f32>(0.52, 0.58, 0.82), vec3<f32>(1.0), smoothstep(shadow_floor, 0.65, band));
        color = albedo * shadow_tint * band * (0.42 + frame.sun_color_shadow.xyz * frame.sun_dir_intensity.w * 0.26);

        // Stepped crisp specular highlight (masked by directional shadow).
        let h_sun = normalize(v + sun_l);
        let spec_thresh = 0.86;
        let spec_step = smoothstep(spec_thresh, spec_thresh + 0.03, max(dot(n, h_sun), 0.0)) * shadow;
        color = color + frame.sun_color_shadow.xyz * spec_step * 0.55;

        // Crisp stylized Fresnel rim.
        let rim_pow = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.4);
        let rim = smoothstep(0.42, 0.50, rim_pow) * obj.cel_params.x;
        let rim_rgb = obj.emissive_style.xyz * rim;
        color = color + rim_rgb;
        lamp_contrib_rgb = lamp_contrib_rgb + rim_rgb;

        // Clustered local point lights contribute quantized cel-stepped illumination too.
        let light_count = min(frame.counts.x, 32u);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            if ((cluster_mask & (1u << i)) == 0u) {
                continue;
            }
            let lp = light_table.items[i];
            let to_light = lp.rel_pos_radius.xyz - in.rel_world_pos;
            let dist = length(to_light);
            let radius = max(lp.rel_pos_radius.w, 0.01);
            if (dist < radius) {
                let ratio = dist / radius;
                let window = max(1.0 - ratio * ratio, 0.0);
                let l_dir = to_light / max(dist, 1e-4);
                var cone: f32 = 1.0;
                var local_vis_i: f32 = 1.0;
                if (lp.spot_dir_cos_outer.w > -1.5) {
                    let cos_theta = dot(-l_dir, lp.spot_dir_cos_outer.xyz);
                    let t_cone = clamp((cos_theta - lp.spot_dir_cos_outer.w) * lp.spot_params.x, 0.0, 1.0);
                    cone = t_cone * t_cone * (3.0 - 2.0 * t_cone);
                    local_vis_i = eval_spot_shadow_slot(lp.spot_params.z, spot_vis);
                } else {
                    local_vis_i = eval_point_shadow_slot(lp.spot_params.z, point_vis);
                }
                let atten = ((window * window) / (dist * dist + 0.25)) * cone * local_vis_i;
                let local_ndotl = max(dot(n, l_dir), 0.0);
                let local_step = smoothstep(0.14, 0.20, local_ndotl) * 0.6 + smoothstep(0.55, 0.62, local_ndotl) * 0.4;
                let cel_lp = albedo * lp.color_intensity.xyz * (lp.color_intensity.w * atten * local_step * 0.45);
                color = color + cel_lp;
                lamp_contrib_rgb = lamp_contrib_rgb + cel_lp;
            }
        }
    }

    // Singularity-free analytical exponential height-fog line integral with solar Mie in-scattering (`ADR-0010` M6).
    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {
        var frag_dist = length(in.rel_world_pos);
        var ray_dir = select(vec3<f32>(0.0, 0.0, -1.0), in.rel_world_pos / max(frag_dist, 1e-6), frag_dist > 1e-6);
        var p_origin = vec3<f32>(0.0, 0.0, 0.0);
        if (frame.debug_params.y >= 0.5 && frame.debug_params.y < 1.5) {
            ray_dir = safe_normalize_up(vec3<f32>(-frame.view[0].z, -frame.view[1].z, -frame.view[2].z));
            frag_dist = max(-in.view_pos.z - frame.sky_horizon_near.w, 0.0);
            p_origin = in.rel_world_pos - frag_dist * ray_dir;
        } else if (frame.debug_params.y > 1.5) {
            ray_dir = safe_normalize_up(vec3<f32>(-frame.debug_params.z, -1.0, -frame.debug_params.w));
            let row_z = vec3<f32>(frame.view_proj[0].z, frame.view_proj[1].z, frame.view_proj[2].z);
            let clip_z = dot(row_z, in.rel_world_pos) + frame.view_proj[3].z;
            frag_dist = max(clip_z, 0.0) / max(dot(row_z, ray_dir), 1e-5);
            p_origin = in.rel_world_pos - frag_dist * ray_dir;
        }
        let fog_start = max(frame.fog_params.x, 0.0);
        let eff_dist = max(frag_dist - fog_start, 0.0);
        if (eff_dist > 0.0) {
            let k_h = max(frame.fog_params.z, 0.0);
            let y0 = (p_origin.y + fog_start * ray_dir.y) - frame.fog_params.y;
            let y1 = in.rel_world_pos.y - frame.fog_params.y;
            let a0 = k_h * y0;
            let a1 = k_h * y1;
            let a_min = clamp(min(a0, a1), -40.0, 80.0);
            let abs_u = abs(a1 - a0);
            let taylor = 1.0 - abs_u * (0.5 - abs_u * (0.16666667 - abs_u * 0.041666668));
            let closed = (1.0 - exp(-min(abs_u, 80.0))) / max(abs_u, 1e-5);
            let expm1_term = select(closed, taylor, abs_u <= 0.05);
            let tau = clamp(fog_density * eff_dist * exp(-a_min) * expm1_term, 0.0, 80.0);
            let fog_f = clamp(1.0 - exp(-tau), 0.0, clamp(frame.fog_params.w, 0.0, 1.0));
            let mie = pow(max(dot(ray_dir, sun_l), 0.0), 8.0) * max(frame.fog_sun_scatter.w, 0.0);
            let fog_col = frame.fog_color_density.xyz + frame.fog_sun_scatter.xyz * mie;
            color = mix(color, fog_col, fog_f);
        }
    }

    let hdr_scale = frame.ground_ambient_hdr_scale.w;
    let debug_mode = frame.debug_params.x;
    if (debug_mode > 0.5) {
        var dbg = albedo;
        if (debug_mode > 6.5) {
            // Ssao: half-res bilateral-blurred screen-space ambient occlusion factor.
            dbg = vec3<f32>(ssao_factor, ssao_factor, ssao_factor);
        } else if (debug_mode > 5.5) {
            // SpecularIbl: prefiltered roughness environment reflection * split-sum GGX BRDF LUT.
            dbg = env_spec_dbg;
        } else if (debug_mode > 4.5) {
            // ShadowCascades (4-cascade 2x2 atlas): C0=emerald, C1=azure, C2=gold, C3=crimson.
            let c0_col = vec3<f32>(0.10, 0.88, 0.36);
            let c1_col = vec3<f32>(0.14, 0.54, 0.96);
            let c2_col = vec3<f32>(0.96, 0.78, 0.14);
            let c3_col = vec3<f32>(0.92, 0.22, 0.56);
            if (cascade_t > 3.5) {
                dbg = vec3<f32>(0.24, 0.26, 0.32);
            } else {
                var tint = c3_col;
                if (cascade_t < 1.0) {
                    tint = mix(c0_col, c1_col, clamp(cascade_t, 0.0, 1.0));
                } else if (cascade_t < 2.0) {
                    tint = mix(c1_col, c2_col, clamp(cascade_t - 1.0, 0.0, 1.0));
                } else {
                    tint = mix(c2_col, c3_col, clamp(cascade_t - 2.0, 0.0, 1.0));
                }
                dbg = tint * (0.35 + 0.65 * shadow);
            }
        } else if (debug_mode > 3.5) {
            // ShadowFactor
            dbg = vec3<f32>(shadow, shadow, shadow);
        } else if (debug_mode > 2.5) {
            // ClusterHeatmap: GLSL ES 3.00-safe bit count (no countOneBits).
            var active_bits: u32 = 0u;
            let light_count_dbg = min(frame.counts.x, 32u);
            for (var b: u32 = 0u; b < light_count_dbg; b = b + 1u) {
                if ((cluster_mask & (1u << b)) != 0u) {
                    active_bits = active_bits + 1u;
                }
            }
            if (active_bits == 0u) {
                dbg = vec3<f32>(0.05, 0.08, 0.22);
            } else if (active_bits == 1u) {
                dbg = vec3<f32>(0.08, 0.55, 0.72);
            } else if (active_bits == 2u) {
                dbg = vec3<f32>(0.16, 0.84, 0.36);
            } else if (active_bits == 3u) {
                dbg = vec3<f32>(0.96, 0.68, 0.12);
            } else {
                dbg = vec3<f32>(0.96, 0.18, 0.58);
            }
        } else if (debug_mode > 1.5) {
            // WorldNormal
            dbg = n * 0.5 + vec3<f32>(0.5);
        }
        return ForwardShadeEval3d(
            vec4<f32>(dbg * hdr_scale, select(0.0, base_alpha, is_transparent)),
            dbg,
            select(1.0, base_alpha, is_transparent),
            1.0,
            0.0,
        );
    }

    let luma_weights = vec3<f32>(0.2126, 0.7152, 0.0722);
    let lamp_luma = dot(max(lamp_contrib_rgb, vec3<f32>(0.0)), luma_weights);
    let total_luma = dot(max(color, vec3<f32>(0.0)), luma_weights);
    let lamp_share = clamp(
        (lamp_luma / max(total_luma, 1e-4)) * max(frame.sh_irradiance[3].w, 0.0),
        0.0,
        1.0,
    );
    let tonemap_influence = clamp(obj.base_color_tonemap.w, 0.0, 1.0);

    if (is_transparent) {
        // Grazing Fresnel specular opacity boost gives realistic glass/crystal rim reflection on lit surfaces;
        // unlit transparent materials (`KHR_materials_unlit`) preserve exact authored `base_alpha`.
        let rim_f = select(pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.0), 0.0, is_unlit);
        let eff_alpha = clamp(base_alpha + (1.0 - base_alpha) * rim_f * 0.55, 0.0, 1.0);
        return ForwardShadeEval3d(
            vec4<f32>(color * hdr_scale, eff_alpha),
            color,
            eff_alpha,
            tonemap_influence,
            lamp_share,
        );
    }

    return ForwardShadeEval3d(
        vec4<f32>(color * hdr_scale, tonemap_influence),
        color,
        1.0,
        tonemap_influence,
        lamp_share,
    );
}

fn shade_forward_internal(
    in: VsOut3d,
    is_transparent: bool,
    front_facing: bool,
) -> vec4<f32> {
    return shade_forward_full(in, is_transparent, front_facing).hdr_out;
}

fn fwd_tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fwd_tonemap_pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color_in.r, min(color_in.g, color_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = color_in - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / max(peak, 1e-5));
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(mix(color, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fwd_tonemap_stylized(x: vec3<f32>) -> vec3<f32> {
    return clamp(x / (vec3<f32>(1.0) + x * 0.45), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fwd_linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn encode_forward_ldr_rgba(ev: ForwardShadeEval3d) -> vec4<f32> {
    var mapped: vec3<f32>;
    if (frame.debug_params.x > 0.5) {
        mapped = clamp(ev.linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        let exposure = select(1.0, frame.sh_irradiance[0].w, frame.sh_irradiance[0].w > 0.0);
        let exposed = max(ev.linear_rgb * exposure, vec3<f32>(0.0));
        let mode = frame.sh_irradiance[1].w;
        var tm: vec3<f32>;
        if (mode < 0.5) {
            tm = fwd_tonemap_aces(exposed);
        } else if (mode < 1.5) {
            tm = fwd_tonemap_pbr_neutral(exposed);
        } else {
            tm = fwd_tonemap_stylized(exposed);
        }
        mapped = mix(clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0)), tm, ev.tonemap_influence);
    }
    if (frame.sh_irradiance[2].w > 0.5) {
        mapped = vec3<f32>(
            fwd_linear_to_srgb_channel(mapped.r),
            fwd_linear_to_srgb_channel(mapped.g),
            fwd_linear_to_srgb_channel(mapped.b),
        );
    }
    return vec4<f32>(mapped, ev.alpha);
}

struct ForwardLdrMrtOut3d {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_forward(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    return shade_forward_internal(in, false, front_facing);
}

@fragment
fn fs_forward_transparent(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    return shade_forward_internal(in, true, front_facing);
}

@fragment
fn fs_forward_ldr(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let ev = shade_forward_full(in, false, front_facing);
    return encode_forward_ldr_rgba(ev);
}

@fragment
fn fs_forward_ldr_mrt(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> ForwardLdrMrtOut3d {
    let ev = shade_forward_full(in, false, front_facing);
    let col = encode_forward_ldr_rgba(ev);
    let q_share = floor(clamp(ev.lamp_share, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
    return ForwardLdrMrtOut3d(col, vec4<f32>(q_share, 0.0, 0.0, 1.0));
}

@fragment
fn fs_forward_transparent_ldr(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let ev = shade_forward_full(in, true, front_facing);
    return encode_forward_ldr_rgba(ev);
}

@fragment
fn fs_forward_transparent_ldr_mrt(
    in: VsOut3d,
    @builtin(front_facing) front_facing: bool,
) -> ForwardLdrMrtOut3d {
    let ev = shade_forward_full(in, true, front_facing);
    let col = encode_forward_ldr_rgba(ev);
    let q_share = floor(clamp(ev.lamp_share, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
    return ForwardLdrMrtOut3d(col, vec4<f32>(q_share, 0.0, 0.0, col.a));
}
"#
        )
    };
}

/// Forward+ PBR + Cel shader using native `binding_array<texture_2d<f32>, 32>` (`Tier3NativeModern`).
pub const FORWARD_PLUS_BINDING_ARRAY_WGSL: &str = forward_plus_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(0) @binding(2) var<storage, read> clusters: ClusterMasks3d;",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_mat_albedo(uv: vec2<f32>, slot: u32) -> vec4<f32> {
    return textureSample(mat_textures[min(slot, 31u)], mat_sampler, uv);
}
fn sample_mat_normal(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSample(mat_textures[min(slot, 31u)], mat_sampler, uv).rgb;
}
fn sample_mat_orm(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSample(mat_textures[min(slot, 31u)], mat_sampler, uv).rgb;
}
fn sample_mat_emissive(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSample(mat_textures[min(slot, 31u)], mat_sampler, uv).rgb;
}
fn sample_mat_albedo_lod0(uv: vec2<f32>, slot: u32) -> vec4<f32> {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0);
}
fn sample_mat_normal_lod0(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_orm_lod0(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_emissive_lod0(uv: vec2<f32>, slot: u32) -> vec3<f32> {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).rgb;
}
"#
);

/// Forward+ PBR + Cel shader reading `var<storage, read>` cluster masks with bounded `@group(2)` maps (`Tier1WebGpuCore+`).
pub const FORWARD_PLUS_STORAGE_WGSL: &str = forward_plus_wgsl!(
    "",
    "@group(0) @binding(2) var<storage, read> clusters: ClusterMasks3d;",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_mat_albedo(uv: vec2<f32>, _slot: u32) -> vec4<f32> {
    return textureSample(albedo_tex, mat_sampler, uv);
}
fn sample_mat_normal(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(normal_tex, mat_sampler, uv).rgb;
}
fn sample_mat_orm(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(orm_tex, mat_sampler, uv).rgb;
}
fn sample_mat_emissive(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(emissive_tex, mat_sampler, uv).rgb;
}
fn sample_mat_albedo_lod0(uv: vec2<f32>, _slot: u32) -> vec4<f32> {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0);
}
fn sample_mat_normal_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(normal_tex, mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_orm_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(orm_tex, mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_emissive_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(emissive_tex, mat_sampler, uv, 0.0).rgb;
}
"#
);

/// Forward+ PBR + Cel fallback shader reading `var<uniform>` cluster masks with bounded `@group(2)` maps (`Tier0WebGl2Compat`).
pub const FORWARD_PLUS_UNIFORM_WGSL: &str = forward_plus_wgsl!(
    "",
    "@group(0) @binding(2) var<uniform> clusters: ClusterMasks3d;",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_mat_albedo(uv: vec2<f32>, _slot: u32) -> vec4<f32> {
    return textureSample(albedo_tex, mat_sampler, uv);
}
fn sample_mat_normal(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(normal_tex, mat_sampler, uv).rgb;
}
fn sample_mat_orm(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(orm_tex, mat_sampler, uv).rgb;
}
fn sample_mat_emissive(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSample(emissive_tex, mat_sampler, uv).rgb;
}
fn sample_mat_albedo_lod0(uv: vec2<f32>, _slot: u32) -> vec4<f32> {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0);
}
fn sample_mat_normal_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(normal_tex, mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_orm_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(orm_tex, mat_sampler, uv, 0.0).rgb;
}
fn sample_mat_emissive_lod0(uv: vec2<f32>, _slot: u32) -> vec3<f32> {
    return textureSampleLevel(emissive_tex, mat_sampler, uv, 0.0).rgb;
}
"#
);

/// Stylized inverted-hull cel ink outline shader (`CullMode::Front`, `ShaderTier::WebGl2Compat`).
pub const CEL_OUTLINE_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;

struct OutlineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) object_index: u32,
};

fn eval_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

@vertex
fn vs_outline(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> OutlineVsOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    let skin_rot = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    let skinned_pos = skin_mat * vec4<f32>(position, 1.0);
    let sn_raw = skin_rot * normal;
    let sn_l2 = dot(sn_raw, sn_raw);
    let skinned_norm = select(vec3<f32>(0.0, 1.0, 0.0), sn_raw * inverseSqrt(max(sn_l2, 1e-12)), sn_l2 > 1e-12);

    var active_model = obj.model;
    var nmat = mat3x3<f32>(
        obj.normal_c0_metallic.xyz,
        obj.normal_c1_roughness.xyz,
        obj.normal_c2_checker.xyz,
    );
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
        let c0 = inst_c0.xyz;
        let c1 = inst_c1.xyz;
        let c2 = inst_c2.xyz;
        let cof0 = cross(c1, c2);
        let cof1 = cross(c2, c0);
        let cof2 = cross(c0, c1);
        let det_inst = dot(c0, cof0);
        let inv_det = select(1.0, 1.0 / det_inst, abs(det_inst) > 1e-8);
        nmat = mat3x3<f32>(cof0 * inv_det, cof1 * inv_det, cof2 * inv_det);
    }
    let rel_world = (active_model * skinned_pos).xyz;
    let wn_raw = nmat * skinned_norm;
    let wn_l2 = dot(wn_raw, wn_raw);
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw * inverseSqrt(max(wn_l2, 1e-12)), wn_l2 > 1e-12);
    var dist = length(rel_world);
    if (frame.debug_params.y >= 0.5 && frame.debug_params.y < 1.5) {
        let row_y = vec3<f32>(frame.view_proj[0].y, frame.view_proj[1].y, frame.view_proj[2].y);
        dist = (2.0 / max(length(row_y), 1e-4)) * 1.20710678;
    } else if (frame.debug_params.y > 1.5) {
        dist = (2.0 / max(abs(frame.view_proj[1].y), 1e-4)) * 1.20710678;
    }
    let raw_w = select(obj.cel_params.w, 0.0, obj.emissive_style.w > 2.5);
    let width = max(raw_w, 0.0) * clamp(dist * 0.16, 0.55, 2.2);
    let extruded = rel_world + world_n * width;

    var out: OutlineVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(extruded, 1.0);
    out.object_index = idx;
    return out;
}

@fragment
fn fs_outline(in: OutlineVsOut) -> @location(0) vec4<f32> {
    let obj = objects.items[in.object_index];
    let hdr_scale = frame.ground_ambient_hdr_scale.w;
    return vec4<f32>(obj.outline_color_pad.xyz * hdr_scale, 0.25);
}
"#;

/// Half-resolution HDR bright-pass extraction shader (`ShaderTier::WebGl2Compat`).
pub const BLOOM_EXTRACT_WGSL: &str = r#"
struct BloomUniform3d {
    param0: f32,
    param1: f32,
    param2: f32,
    param3: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniform3d;

struct BloomVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bloom(@builtin(vertex_index) vid: u32) -> BloomVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: BloomVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_bloom_extract(in: BloomVsOut) -> @location(0) vec4<f32> {
    let threshold = params.param0;
    let knee = max(params.param1, 0.001);
    let decode_scale = params.param2;
    let encode_scale = params.param3;

    let hdr = max(textureSample(src_tex, src_sampler, in.uv).rgb * decode_scale, vec3<f32>(0.0));
    let luma = max(hdr.r, max(hdr.g, hdr.b));
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_term = (soft * soft) / (4.0 * knee);
    let contrib = max(luma - threshold, soft_term) / max(luma, 1e-4);
    let bright = hdr * clamp(contrib, 0.0, 1.0);
    return vec4<f32>(bright * encode_scale, 1.0);
}
"#;

/// Separable 9-tap Gaussian bloom blur shader (`ShaderTier::WebGl2Compat`).
pub const BLOOM_BLUR_WGSL: &str = r#"
struct BloomUniform3d {
    param0: f32,
    param1: f32,
    param2: f32,
    param3: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniform3d;

struct BlurVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blur(@builtin(vertex_index) vid: u32) -> BlurVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: BlurVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_bloom_blur(in: BlurVsOut) -> @location(0) vec4<f32> {
    let step_uv = vec2<f32>(params.param0 * params.param2, params.param1 * params.param3);
    let w0 = 0.227027;
    let w1 = 0.1945946;
    let w2 = 0.1216216;
    let w3 = 0.054054;
    let w4 = 0.016216;

    var acc = textureSample(src_tex, src_sampler, in.uv).rgb * w0;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv + step_uv * 1.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w1;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv - step_uv * 1.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w1;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv + step_uv * 2.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w2;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv - step_uv * 2.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w2;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv + step_uv * 3.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w3;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv - step_uv * 3.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w3;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv + step_uv * 4.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w4;
    acc = acc + textureSample(src_tex, src_sampler, clamp(in.uv - step_uv * 4.0, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w4;
    return vec4<f32>(acc, 1.0);
}
"#;

/// Declared HDR -> sRGB LDR tonemap shader with optional HDR bloom & SSR composite (`ShaderTier::WebGl2Compat`).
pub const TONEMAP_WGSL: &str = r#"
struct TonemapUniform3d {
    exposure: f32,
    hdr_decode_scale: f32,
    mode: f32,
    bloom_intensity: f32,
    debug_bypass: f32,
    ssr_scale: f32,
    ssr_debug: f32,
    lut_intensity: f32,
    color_filter_sat: vec4<f32>,
    grade_params: vec4<f32>,
    lens_params: vec4<f32>,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(2) var<uniform> params: TonemapUniform3d;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;
@group(0) @binding(4) var ssr_tex: texture_2d<f32>;
@group(0) @binding(5) var color_lut_tex: texture_2d<f32>;

struct TmVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_tonemap(@builtin(vertex_index) vid: u32) -> TmVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: TmVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color_in.r, min(color_in.g, color_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = color_in - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / max(peak, 1e-5));
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(mix(color, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_stylized(x: vec3<f32>) -> vec3<f32> {
    return x / (vec3<f32>(1.0) + x * 0.45);
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn tonemap_encode_output(srgb_rgba: vec4<f32>) -> vec4<f32> {
    if (params.lens_params.z > 0.5) {
        return vec4<f32>(
            srgb_to_linear_channel(srgb_rgba.r),
            srgb_to_linear_channel(srgb_rgba.g),
            srgb_to_linear_channel(srgb_rgba.b),
            srgb_rgba.a,
        );
    }
    return srgb_rgba;
}

fn sample_color_lut_3d(srgb_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(srgb_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let blue_f = c.b * 15.0;
    let slice0 = floor(blue_f);
    let slice1 = min(slice0 + 1.0, 15.0);
    let frac_b = blue_f - slice0;
    let u_in_tile = (c.r * 15.0 + 0.5) / 256.0;
    let v = (c.g * 15.0 + 0.5) / 16.0;
    let uv0 = vec2<f32>(slice0 / 16.0 + u_in_tile, v);
    let uv1 = vec2<f32>(slice1 / 16.0 + u_in_tile, v);
    let s0 = textureSampleLevel(color_lut_tex, hdr_sampler, uv0, 0.0).rgb;
    let s1 = textureSampleLevel(color_lut_tex, hdr_sampler, uv1, 0.0).rgb;
    return mix(s0, s1, frac_b);
}

fn eval_tonemap_srgb(in: TmVsOut) -> vec4<f32> {
    let sample_rgba = textureSample(hdr_tex, hdr_sampler, in.uv);
    let bloom_rgb = max(textureSample(bloom_tex, hdr_sampler, in.uv).rgb * params.hdr_decode_scale, vec3<f32>(0.0));
    let ssr_sample = textureSample(ssr_tex, hdr_sampler, in.uv);
    let ssr_rgb = max(ssr_sample.rgb * params.hdr_decode_scale, vec3<f32>(0.0));
    let ssr_conf = clamp(ssr_sample.a, 0.0, 1.0) * params.ssr_scale;

    if (params.ssr_debug > 0.5) {
        let raw_ssr = clamp(ssr_rgb * ssr_conf, vec3<f32>(0.0), vec3<f32>(1.0));
        let srgb_ssr = vec3<f32>(
            linear_to_srgb_channel(raw_ssr.r),
            linear_to_srgb_channel(raw_ssr.g),
            linear_to_srgb_channel(raw_ssr.b),
        );
        return vec4<f32>(srgb_ssr, 1.0);
    }

    if (params.debug_bypass > 0.5) {
        let raw_dbg = clamp(sample_rgba.rgb * params.hdr_decode_scale, vec3<f32>(0.0), vec3<f32>(1.0));
        let srgb_dbg = vec3<f32>(
            linear_to_srgb_channel(raw_dbg.r),
            linear_to_srgb_channel(raw_dbg.g),
            linear_to_srgb_channel(raw_dbg.b),
        );
        return vec4<f32>(srgb_dbg, 1.0);
    }

    var base_hdr = max(sample_rgba.rgb * params.hdr_decode_scale, vec3<f32>(0.0));
    let ca = max(params.lens_params.y, 0.0);
    if (ca > 0.00001) {
        let centered = in.uv - vec2<f32>(0.5, 0.5);
        let shift = centered * (ca * length(centered) * 2.0);
        let uv_r = clamp(in.uv + shift, vec2<f32>(0.0), vec2<f32>(1.0));
        let uv_b = clamp(in.uv - shift, vec2<f32>(0.0), vec2<f32>(1.0));
        base_hdr = vec3<f32>(
            max(textureSample(hdr_tex, hdr_sampler, uv_r).r * params.hdr_decode_scale, 0.0),
            base_hdr.g,
            max(textureSample(hdr_tex, hdr_sampler, uv_b).b * params.hdr_decode_scale, 0.0),
        );
    }
    let refl_hdr = mix(base_hdr, ssr_rgb, ssr_conf);
    var hdr = max(
        (refl_hdr + bloom_rgb * params.bloom_intensity) * params.exposure,
        vec3<f32>(0.0),
    );
    let temp = clamp(params.grade_params.y, -1.0, 1.0);
    let tint = clamp(params.grade_params.z, -1.0, 1.0);
    if (abs(temp) > 0.0001 || abs(tint) > 0.0001) {
        let wb = vec3<f32>(
            max(1.0 + temp * 0.22 + tint * 0.08, 0.2),
            max(1.0 - tint * 0.14, 0.2),
            max(1.0 - temp * 0.22 + tint * 0.08, 0.2),
        );
        hdr = max(hdr * wb, vec3<f32>(0.0));
    }
    hdr = max(hdr * params.color_filter_sat.rgb, vec3<f32>(0.0));
    let influence = clamp(sample_rgba.a, 0.0, 1.0);

    var mapped = tonemap_aces(hdr);
    var linear_ldr: vec3<f32>;
    if (params.mode > 2.5) {
        mapped = clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
        linear_ldr = mapped;
    } else {
        if (params.mode > 1.5) {
            mapped = tonemap_stylized(hdr);
        } else if (params.mode > 0.5) {
            mapped = tonemap_pbr_neutral(hdr);
        }
        let direct_soft = hdr / (vec3<f32>(1.0) + hdr * 0.15);
        linear_ldr = mix(clamp(direct_soft, vec3<f32>(0.0), vec3<f32>(1.0)), mapped, influence);
    }

    let contrast = max(params.grade_params.x, 0.0);
    if (abs(contrast - 1.0) > 0.0001) {
        linear_ldr = clamp(
            (linear_ldr - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    let sat = max(params.color_filter_sat.w, 0.0);
    if (abs(sat - 1.0) > 0.0001) {
        let luma = dot(linear_ldr, vec3<f32>(0.2126, 0.7152, 0.0722));
        linear_ldr = clamp(mix(vec3<f32>(luma), linear_ldr, sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let vig_i = clamp(params.grade_params.w, 0.0, 1.0);
    if (vig_i > 0.0001) {
        let v_uv = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r = length(v_uv);
        let smooth_w = clamp(params.lens_params.x, 0.05, 1.0);
        let vig = 1.0 - vig_i * smoothstep(1.0 - smooth_w, 1.0 + smooth_w * 0.45, r);
        linear_ldr = linear_ldr * clamp(vig, 0.0, 1.0);
    }

    var srgb = vec3<f32>(
        linear_to_srgb_channel(linear_ldr.r),
        linear_to_srgb_channel(linear_ldr.g),
        linear_to_srgb_channel(linear_ldr.b),
    );
    let lut_w = clamp(params.lut_intensity, 0.0, 1.0);
    if (lut_w > 0.0001) {
        let graded = sample_color_lut_3d(srgb);
        srgb = clamp(mix(srgb, graded, lut_w), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec4<f32>(srgb, 1.0);
}

@fragment
fn fs_tonemap(in: TmVsOut) -> @location(0) vec4<f32> {
    return tonemap_encode_output(eval_tonemap_srgb(in));
}

@fragment
fn fs_tonemap_srgb_target(in: TmVsOut) -> @location(0) vec4<f32> {
    let srgb_rgba = eval_tonemap_srgb(in);
    return vec4<f32>(
        srgb_to_linear_channel(srgb_rgba.r),
        srgb_to_linear_channel(srgb_rgba.g),
        srgb_to_linear_channel(srgb_rgba.b),
        srgb_rgba.a,
    );
}
"#;

#[inline]
fn clean_f32_3d(v: f32, default: f32, lo: f32, hi: f32) -> f32 {
    let c = if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default.clamp(lo, hi)
    };
    if c == 0.0 { 0.0 } else { c }
}

#[inline]
fn dim_u32_to_f32_3d(dim: u32) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    {
        (f64::from(dim.max(1)) as f32).max(1.0)
    }
}

#[inline]
fn coord_u32_to_f32_3d(coord: u32) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    {
        (f64::from(coord) as f32).max(0.0)
    }
}

#[inline]
fn scene_stylized_params_3d(scene: &Scene3d) -> (f32, f32, f32) {
    let lamp_scale = clean_f32_3d(scene.global_lamp_scale, 1.0, 0.0, 64.0);
    let ref_ratio = clean_f32_3d(scene.stylized_ref_ratio, 0.78, 0.10, 16.0);
    let max_gain = clean_f32_3d(scene.stylized_max_gain, 2.5, 0.25, 16.0);
    (lamp_scale, 1.0 / ref_ratio, max_gain)
}

#[derive(Default)]
struct ResourceInitRollback3d {
    textures: Vec<TextureHandle>,
    buffers: Vec<BufferHandle>,
    samplers: Vec<SamplerHandle>,
    bgls: Vec<engine_gpu::BindGroupLayoutHandle>,
    bgs: Vec<BindGroupHandle>,
    shaders: Vec<ShaderHandle>,
    pipelines: Vec<RenderPipelineHandle>,
}

impl ResourceInitRollback3d {
    fn tex(&mut self, h: TextureHandle) -> TextureHandle {
        self.textures.push(h);
        h
    }
    fn buf(&mut self, h: BufferHandle) -> BufferHandle {
        self.buffers.push(h);
        h
    }
    fn samp(&mut self, h: SamplerHandle) -> SamplerHandle {
        self.samplers.push(h);
        h
    }
    fn bgl(&mut self, h: engine_gpu::BindGroupLayoutHandle) -> engine_gpu::BindGroupLayoutHandle {
        self.bgls.push(h);
        h
    }
    fn bg(&mut self, h: BindGroupHandle) -> BindGroupHandle {
        self.bgs.push(h);
        h
    }
    fn shader(&mut self, h: ShaderHandle) -> ShaderHandle {
        self.shaders.push(h);
        h
    }
    fn pipe(&mut self, h: RenderPipelineHandle) -> RenderPipelineHandle {
        self.pipelines.push(h);
        h
    }
    fn rollback(self, gpu: &mut GpuDevice) {
        for h in self.pipelines.into_iter().rev() {
            let _ = gpu.destroy_render_pipeline(h);
        }
        for h in self.bgs.into_iter().rev() {
            let _ = gpu.destroy_bind_group(h);
        }
        for h in self.bgls.into_iter().rev() {
            let _ = gpu.destroy_bind_group_layout(h);
        }
        for h in self.shaders.into_iter().rev() {
            let _ = gpu.destroy_shader(h);
        }
        for h in self.samplers.into_iter().rev() {
            let _ = gpu.destroy_sampler(h);
        }
        for h in self.buffers.into_iter().rev() {
            let _ = gpu.destroy_buffer(h);
        }
        for h in self.textures.into_iter().rev() {
            let _ = gpu.destroy_texture(h);
        }
    }
}

#[derive(Debug)]
struct UploadedMesh3d {
    vertex_buf: BufferHandle,
    index_buf: BufferHandle,
    vertex_count: u32,
    index_count: u32,
    local_bound_center: [f32; 3],
    local_bound_radius: f32,
    skin_joint_mask: u64,
}

fn compute_vertices_skin_joint_mask_3d(vertices: &[Vertex3d]) -> u64 {
    let mut mask = 0u64;
    for v in vertices {
        let w_sum = u16::from(v.weights[0])
            + u16::from(v.weights[1])
            + u16::from(v.weights[2])
            + u16::from(v.weights[3]);
        if w_sum == 0 {
            let j0 = (v.joints_packed & 0xff).min(63);
            mask |= 1u64 << j0;
        } else {
            for (k, &w) in v.weights.iter().enumerate() {
                if w > 0 {
                    let shift = u32::try_from(k * 8).unwrap_or(0);
                    let jk = ((v.joints_packed >> shift) & 0xff).min(63);
                    mask |= 1u64 << jk;
                }
            }
        }
    }
    mask
}

#[inline]
fn item_cull_bounding_sphere_3d(
    mesh: &UploadedMesh3d,
    model: Mat4,
    skin_joint_base: Option<u32>,
    skin_palette: &SkinPalette3d,
) -> [f32; 4] {
    if let Some(base) = skin_joint_base {
        world_bounding_sphere_skinned(
            mesh.local_bound_center,
            mesh.local_bound_radius,
            model,
            &skin_palette.joints,
            base,
            mesh.skin_joint_mask,
        )
    } else {
        world_bounding_sphere_from_model(
            mesh.local_bound_center,
            mesh.local_bound_radius,
            model,
            false,
        )
    }
}

#[inline]
fn transparent_sort_depth_3d(
    camera: &Camera3d,
    projection: ProjectionMode3d,
    world_pos: [f64; 3],
) -> f32 {
    let rel = camera.relative_position(world_pos);
    match projection {
        ProjectionMode3d::Perspective => rel.length_squared(),
        ProjectionMode3d::Orthographic { .. } => {
            let (_, _, cam_fwd) = camera.basis_vectors();
            let d = rel.dot(cam_fwd);
            if d.is_finite() { d } else { 0.0 }
        }
        ProjectionMode3d::Oblique2p5d { .. } => {
            let (_, _, f_north) = camera.oblique_ground_frame();
            let ray_fwd = (f_north - Vec3::Y).normalize_or(Vec3::NEG_Z);
            let d = rel.dot(ray_fwd);
            if d.is_finite() { d } else { 0.0 }
        }
    }
}

fn shared_depth_scene_signature_3d(scene: &Scene3d, active_item_count: usize, vp: [u32; 4]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix_u64 = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for c in vp {
        mix_u64(u64::from(c));
    }
    for c in scene.camera.position_world {
        mix_u64(c.to_bits());
    }
    for c in scene.camera.target_world {
        mix_u64(c.to_bits());
    }
    mix_u64(u64::try_from(active_item_count).unwrap_or(0));
    mix_u64(u64::try_from(scene.instanced_batches.len()).unwrap_or(0));
    for item in &scene.items[..active_item_count] {
        mix_u64(u64::from(item.mesh.0));
        for p in item.position_world {
            mix_u64(p.to_bits());
        }
        mix_u64(u64::from(item.rotation_y_radians.to_bits()));
        for s in item.scale {
            mix_u64(u64::from(s.to_bits()));
        }
        for c in item.material.base_color {
            mix_u64(u64::from(c.to_bits()));
        }
        for e in item.material.emissive_or_rim {
            mix_u64(u64::from(e.to_bits()));
        }
        mix_u64(u64::from(item.material.opacity.to_bits()));
        mix_u64(u64::from(item.material.textures.0));
        mix_u64(u64::from(item.material.double_sided));
        match item.material.alpha_mode {
            AlphaMode3d::Opaque => mix_u64(0),
            AlphaMode3d::Mask { cutoff } => {
                mix_u64(1);
                mix_u64(u64::from(cutoff.to_bits()));
            }
            AlphaMode3d::Blend => mix_u64(2),
        }
    }
    for batch in &scene.instanced_batches {
        mix_u64(u64::from(batch.mesh.0));
        mix_u64(u64::try_from(batch.instances.len()).unwrap_or(0));
        for c in batch.material.base_color {
            mix_u64(u64::from(c.to_bits()));
        }
        mix_u64(u64::from(batch.material.opacity.to_bits()));
    }
    h
}

#[derive(Debug)]
struct MaterialTextureSetEntry {
    albedo_slot: TextureSlotHandle,
    normal_slot: TextureSlotHandle,
    orm_slot: TextureSlotHandle,
    emissive_slot: TextureSlotHandle,
    /// Per-set `@group(2)` bind group used by `CompatBatched` / `WebGpuBounded` lowerings.
    bounded_bg: Option<BindGroupHandle>,
}

struct CutoutShadowPipelines3d {
    csm_shader: ShaderHandle,
    csm_pipeline: RenderPipelineHandle,
    csm_double_sided_pipeline: RenderPipelineHandle,
    csm_cw_pipeline: RenderPipelineHandle,
    spot_shader: ShaderHandle,
    spot_pipeline: RenderPipelineHandle,
    spot_double_sided_pipeline: RenderPipelineHandle,
    spot_cw_pipeline: RenderPipelineHandle,
    point_shader: ShaderHandle,
    point_pipeline: RenderPipelineHandle,
    point_double_sided_pipeline: RenderPipelineHandle,
    point_cw_pipeline: RenderPipelineHandle,
}

impl CutoutShadowPipelines3d {
    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.point_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.point_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.point_pipeline)?;
        gpu.destroy_shader(self.point_shader)?;
        gpu.destroy_render_pipeline(self.spot_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.spot_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.spot_pipeline)?;
        gpu.destroy_shader(self.spot_shader)?;
        gpu.destroy_render_pipeline(self.csm_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.csm_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.csm_pipeline)?;
        gpu.destroy_shader(self.csm_shader)?;
        Ok(())
    }
}

#[inline]
fn create_cw_pipeline(
    gpu: &mut GpuDevice,
    desc: &RenderPipelineDesc,
) -> Result<RenderPipelineHandle, GpuError> {
    gpu.create_render_pipeline_ext(
        desc,
        &RenderPipelineExt {
            front_face: FrontFace::Cw,
            ..RenderPipelineExt::default()
        },
    )
}

#[inline]
const fn select_4way_pipeline(
    ccw_back: RenderPipelineHandle,
    ccw_none: RenderPipelineHandle,
    cw_back: RenderPipelineHandle,
    cw_none: RenderPipelineHandle,
    double_sided: bool,
    mirrored: bool,
) -> RenderPipelineHandle {
    match (double_sided, mirrored) {
        (false, false) => ccw_back,
        (true, false) => ccw_none,
        (false, true) => cw_back,
        (true, true) => cw_none,
    }
}

#[inline]
const fn select_3way_cull_pipeline(
    ccw_back: RenderPipelineHandle,
    ds_none: RenderPipelineHandle,
    cw_back: RenderPipelineHandle,
    double_sided: bool,
    mirrored: bool,
) -> RenderPipelineHandle {
    if double_sided {
        ds_none
    } else if mirrored {
        cw_back
    } else {
        ccw_back
    }
}

#[derive(Debug)]
struct ComputeClusterResources {
    cull_uniform_buf: BufferHandle,
    cull_bgl: engine_gpu::BindGroupLayoutHandle,
    cull_bg: BindGroupHandle,
    cull_shader: ShaderHandle,
    cull_pipeline: ComputePipelineHandle,
}

#[derive(Debug)]
struct ComputeFrustumCullResources {
    cull_uniform_buf: BufferHandle,
    cull_objects_buf: BufferHandle,
    indirect_draws_buf: BufferHandle,
    hiz_pyramid_buf: BufferHandle,
    cull_bgl: engine_gpu::BindGroupLayoutHandle,
    cull_bg: BindGroupHandle,
    cull_shader: ShaderHandle,
    cull_pipeline: ComputePipelineHandle,
}

#[derive(Debug)]
struct HiZBuildResources {
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    level_ubos: [BufferHandle; 7],
    build_bgl: engine_gpu::BindGroupLayoutHandle,
    level_bgs: [BindGroupHandle; 7],
    build_shader: ShaderHandle,
    build_pipeline: ComputePipelineHandle,
}

#[derive(Debug)]
struct DecalResources {
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    nearest_sampler: SamplerHandle,
    cube_vtx_buf: BufferHandle,
    cube_idx_buf: BufferHandle,
    decal_idx_buf: BufferHandle,
    pass_ubo: BufferHandle,
    table_ubo: BufferHandle,
    pass_bgl: engine_gpu::BindGroupLayoutHandle,
    pass_bg: BindGroupHandle,
    albedo_bgl: engine_gpu::BindGroupLayoutHandle,
    default_albedo_bg: BindGroupHandle,
    material_albedo_bgs: Vec<(u32, BindGroupHandle)>,
    decal_shader: ShaderHandle,
    alpha_pipeline: RenderPipelineHandle,
    additive_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Water3dResources {
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    nearest_sampler: SamplerHandle,
    grid_vtx_buf: BufferHandle,
    grid_idx_buf: BufferHandle,
    grid_idx_count: u32,
    plane_ubos: [BufferHandle; 8],
    water_bgl: engine_gpu::BindGroupLayoutHandle,
    plane_bgs: [BindGroupHandle; 8],
    water_shader: ShaderHandle,
    water_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Volumetric3dResources {
    half_width: u32,
    half_height: u32,
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    vol_tex: TextureHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    nearest_sampler: SamplerHandle,
    raymarch_ubo: BufferHandle,
    raymarch_bgl: engine_gpu::BindGroupLayoutHandle,
    raymarch_bg: BindGroupHandle,
    raymarch_shader: ShaderHandle,
    raymarch_pipeline: RenderPipelineHandle,
    composite_ubo: BufferHandle,
    composite_bgl: engine_gpu::BindGroupLayoutHandle,
    composite_bg: BindGroupHandle,
    composite_shader: ShaderHandle,
    composite_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Dof3dResources {
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    hdr_snapshot_tex: TextureHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    nearest_sampler: SamplerHandle,
    dof_ubo: BufferHandle,
    dof_bgl: engine_gpu::BindGroupLayoutHandle,
    dof_bg: BindGroupHandle,
    dof_shader: ShaderHandle,
    dof_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Fxaa3dResources {
    ldr_snapshot_tex: TextureHandle,
    fxaa_ubo: BufferHandle,
    fxaa_bgl: engine_gpu::BindGroupLayoutHandle,
    fxaa_bg: BindGroupHandle,
    fxaa_shader: ShaderHandle,
    fxaa_ldr_pipeline: RenderPipelineHandle,
    fxaa_present_pipeline: Option<RenderPipelineHandle>,
    fxaa_ext_pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
}

#[derive(Debug)]
struct SelectionId3dResources {
    object_id_tex: TextureHandle,
    object_id_depth_tex: TextureHandle,
    ldr_snapshot_tex: TextureHandle,
    nearest_sampler: SamplerHandle,
    id_pass_ubo: BufferHandle,
    outline_ubo: BufferHandle,
    id_pass_bgl: engine_gpu::BindGroupLayoutHandle,
    id_pass_bg: BindGroupHandle,
    id_shader: ShaderHandle,
    id_pipeline: RenderPipelineHandle,
    id_double_sided_pipeline: RenderPipelineHandle,
    id_cw_pipeline: RenderPipelineHandle,
    outline_bgl: engine_gpu::BindGroupLayoutHandle,
    outline_bg: BindGroupHandle,
    outline_shader: ShaderHandle,
    outline_ldr_pipeline: RenderPipelineHandle,
    outline_present_pipeline: Option<RenderPipelineHandle>,
    outline_ext_pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
}

#[derive(Debug)]
struct DepthPin3dResources {
    depth_rgba8_tex: TextureHandle,
    pin_pipeline: RenderPipelineHandle,
    pin_double_sided_pipeline: RenderPipelineHandle,
    pin_cw_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Foliage3dResources {
    tuft_vtx_buf: BufferHandle,
    tuft_idx_buf: BufferHandle,
    tuft_idx_count: u32,
    inst_buf: BufferHandle,
    field_ubos: [BufferHandle; 4],
    bgl: engine_gpu::BindGroupLayoutHandle,
    field_bgs: [BindGroupHandle; 4],
    shader: ShaderHandle,
    pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct Debris3dResources {
    visible_instance_buf: BufferHandle,
    shadow_instance_buf: BufferHandle,
}

#[derive(Debug)]
enum ProbePrefilterBackend {
    Compute {
        staging_buf: BufferHandle,
        bgl: engine_gpu::BindGroupLayoutHandle,
        mip_bgs: [BindGroupHandle; 4],
        shader: ShaderHandle,
        pipeline: ComputePipelineHandle,
    },
    Fragment {
        scratch_tex: TextureHandle,
        bgl: engine_gpu::BindGroupLayoutHandle,
        mip_bgs: [BindGroupHandle; 4],
        shader: ShaderHandle,
        pipeline: RenderPipelineHandle,
    },
}

#[derive(Debug)]
struct ProbeCaptureResources {
    oct_capture_tex: TextureHandle,
    stitch_ubo: BufferHandle,
    stitch_bgl: engine_gpu::BindGroupLayoutHandle,
    stitch_bg: BindGroupHandle,
    stitch_shader: ShaderHandle,
    stitch_pipeline: RenderPipelineHandle,
    mip_ubos: [BufferHandle; 4],
    prefilter: ProbePrefilterBackend,
}

#[derive(Debug)]
struct CelOutlineResources {
    frame_bgl: engine_gpu::BindGroupLayoutHandle,
    frame_bg: BindGroupHandle,
    shader: ShaderHandle,
    pipeline: RenderPipelineHandle,
    cw_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct SsaoResources {
    width: u32,
    height: u32,
    nearest_sampler: SamplerHandle,
    prepass_tex: TextureHandle,
    prepass_depth_tex: TextureHandle,
    ping_tex: TextureHandle,
    pong_tex: TextureHandle,
    ssao_uniform_buf: BufferHandle,
    blur_h_uniform_buf: BufferHandle,
    blur_v_uniform_buf: BufferHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    quad_bgl: engine_gpu::BindGroupLayoutHandle,
    occ_bg: BindGroupHandle,
    blur_h_bg: BindGroupHandle,
    blur_v_bg: BindGroupHandle,
    occ_shader: ShaderHandle,
    occ_pipeline: RenderPipelineHandle,
    blur_shader: ShaderHandle,
    blur_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct SsrResources {
    width: u32,
    height: u32,
    nearest_sampler: SamplerHandle,
    gbuf_nd_tex: TextureHandle,
    gbuf_mat_tex: TextureHandle,
    gbuf_depth_tex: TextureHandle,
    color_tex: TextureHandle,
    ssr_uniform_buf: BufferHandle,
    prepass_frame_bgl: engine_gpu::BindGroupLayoutHandle,
    prepass_frame_bg: BindGroupHandle,
    prepass_shader: ShaderHandle,
    prepass_pipeline: RenderPipelineHandle,
    prepass_double_sided_pipeline: RenderPipelineHandle,
    prepass_cw_pipeline: RenderPipelineHandle,
    prepass_double_sided_cw_pipeline: RenderPipelineHandle,
    trace_bgl: engine_gpu::BindGroupLayoutHandle,
    trace_bg: BindGroupHandle,
    trace_shader: ShaderHandle,
    trace_pipeline: RenderPipelineHandle,
}

#[derive(Debug)]
struct BloomResources {
    width: u32,
    height: u32,
    ping_tex: TextureHandle,
    pong_tex: TextureHandle,
    extract_uniform_buf: BufferHandle,
    blur_h_uniform_buf: BufferHandle,
    blur_v_uniform_buf: BufferHandle,
    pass_bgl: engine_gpu::BindGroupLayoutHandle,
    extract_bg: BindGroupHandle,
    blur_h_bg: BindGroupHandle,
    blur_v_bg: BindGroupHandle,
    extract_shader: ShaderHandle,
    extract_pipeline: RenderPipelineHandle,
    blur_shader: ShaderHandle,
    blur_pipeline: RenderPipelineHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SharedDepthLdrKey3d {
    color_format: TextureFormat,
    depth_format: TextureFormat,
    has_lamp_share: bool,
}

#[derive(Debug, Clone, Copy)]
struct SharedDepthLdrPipelineSet3d {
    key: SharedDepthLdrKey3d,
    opaque_pipeline: RenderPipelineHandle,
    opaque_double_sided_pipeline: RenderPipelineHandle,
    opaque_cw_pipeline: RenderPipelineHandle,
    opaque_double_sided_cw_pipeline: RenderPipelineHandle,
    trans_pipeline: RenderPipelineHandle,
    trans_double_sided_pipeline: RenderPipelineHandle,
    trans_cw_pipeline: RenderPipelineHandle,
    trans_double_sided_cw_pipeline: RenderPipelineHandle,
}

#[derive(Debug, Clone)]
struct SharedDepthCachedBatch3d {
    mesh_index: usize,
    material: Material3d,
    mirrored: bool,
    visible_slice: Option<engine_gpu::RingSlice>,
    visible_count: u32,
}

#[derive(Debug, Clone)]
struct SharedDepthCachedFrame3d {
    recovery_epoch: u32,
    target_color: TextureHandle,
    target_depth: TextureHandle,
    scene_signature: u64,
    active_item_count: usize,
    item_mirrored: Vec<bool>,
    instance_slice: Option<engine_gpu::RingSlice>,
    prepared_batches: Vec<SharedDepthCachedBatch3d>,
    transparent_order: Vec<(usize, f32)>,
    cpu_cull_batch: IndirectBatch3d,
    stats_template: Frame3dStats,
}

/// Standalone Clustered Forward+ 3D renderer built strictly on `engine_gpu`.
pub struct Renderer3d {
    config: Renderer3dConfig,
    registry: RenderFeatureRegistry,
    compiled_plan: CompiledFeaturePlan,
    use_compute_clusters: bool,
    use_binding_array_materials: bool,
    active_msaa_samples: u32,
    used_hdr_float: bool,
    hdr_encode_scale: f32,
    hdr_decode_scale: f32,

    // Targets
    shadow_tile_dim: u32,
    shadow_depth_tex: TextureHandle,
    spot_shadow_tile_dim: u32,
    spot_shadow_depth_tex: TextureHandle,
    point_shadow_tile_dim: u32,
    point_shadow_depth_tex: TextureHandle,
    hdr_msaa_tex: Option<TextureHandle>,
    hdr_color_tex: TextureHandle,
    scene_depth_tex: TextureHandle,
    ldr_color_tex: TextureHandle,
    black_fallback_tex: TextureHandle,
    white_fallback_tex: TextureHandle,
    color_lut_tex: TextureHandle,
    env_prefilter_tex: TextureHandle,
    brdf_lut_tex: TextureHandle,

    // Samplers & Material TextureTable
    shadow_sampler: SamplerHandle,
    linear_sampler: SamplerHandle,
    ibl_sampler: SamplerHandle,
    texture_table: TextureTable,
    material_bounded_bgl: Option<engine_gpu::BindGroupLayoutHandle>,
    material_sets: Vec<MaterialTextureSetEntry>,
    owned_textures: Vec<TextureHandle>,

    // Buffers + DynamicBufferRing for per-draw instance object indices
    frame_uniform_buf: BufferHandle,
    shadow_cascade_bufs: [BufferHandle; 4],
    spot_shadow_table_buf: BufferHandle,
    spot_shadow_slot_bufs: [BufferHandle; 4],
    point_shadow_table_buf: BufferHandle,
    point_shadow_face_bufs: [BufferHandle; POINT_SHADOW_TOTAL_TILES_3D],
    light_table_buf: BufferHandle,
    cluster_masks_buf: BufferHandle,
    object_table_buf: BufferHandle,
    skin_palette_buf: BufferHandle,
    sky_uniform_buf: BufferHandle,
    tonemap_uniform_buf: BufferHandle,
    instance_ring: DynamicBufferRing,
    debug_line_ring: DynamicBufferRing,
    billboard_ring: DynamicBufferRing,

    // Pipelines & Bind Groups
    shadow_bgl_frame: engine_gpu::BindGroupLayoutHandle,
    shadow_bgs: [BindGroupHandle; 4],
    object_bgl: engine_gpu::BindGroupLayoutHandle,
    object_bg: BindGroupHandle,
    shadow_shader: ShaderHandle,
    shadow_pipeline: RenderPipelineHandle,
    shadow_double_sided_pipeline: RenderPipelineHandle,
    shadow_cw_pipeline: RenderPipelineHandle,
    spot_shadow_bgs: [BindGroupHandle; 4],
    spot_shadow_shader: ShaderHandle,
    spot_shadow_pipeline: RenderPipelineHandle,
    spot_shadow_double_sided_pipeline: RenderPipelineHandle,
    spot_shadow_cw_pipeline: RenderPipelineHandle,
    point_shadow_bgl: engine_gpu::BindGroupLayoutHandle,
    point_shadow_bgs: [BindGroupHandle; POINT_SHADOW_TOTAL_TILES_3D],
    point_shadow_shader: ShaderHandle,
    point_shadow_pipeline: RenderPipelineHandle,
    point_shadow_double_sided_pipeline: RenderPipelineHandle,
    point_shadow_cw_pipeline: RenderPipelineHandle,

    sky_bgl: engine_gpu::BindGroupLayoutHandle,
    sky_bg: BindGroupHandle,
    sky_shader: ShaderHandle,
    sky_pipeline: RenderPipelineHandle,

    forward_bgl_scene: engine_gpu::BindGroupLayoutHandle,
    forward_bg_scene: BindGroupHandle,
    forward_shader: ShaderHandle,
    forward_pipeline: RenderPipelineHandle,
    forward_double_sided_pipeline: RenderPipelineHandle,
    forward_cw_pipeline: RenderPipelineHandle,
    forward_double_sided_cw_pipeline: RenderPipelineHandle,
    forward_transparent_pipeline: RenderPipelineHandle,
    forward_transparent_double_sided_pipeline: RenderPipelineHandle,
    forward_transparent_cw_pipeline: RenderPipelineHandle,
    forward_transparent_double_sided_cw_pipeline: RenderPipelineHandle,

    ssao: Option<SsaoResources>,
    ssr: Option<SsrResources>,
    cel_outline: Option<CelOutlineResources>,
    bloom: Option<BloomResources>,

    debug_line_bgl: engine_gpu::BindGroupLayoutHandle,
    debug_line_bg: BindGroupHandle,
    debug_line_shader: ShaderHandle,
    debug_line_depth_pipeline: RenderPipelineHandle,
    debug_line_overlay_pipeline: RenderPipelineHandle,
    billboard_shader: ShaderHandle,
    billboard_alpha_pipeline: RenderPipelineHandle,
    billboard_additive_pipeline: RenderPipelineHandle,

    tonemap_bgl: engine_gpu::BindGroupLayoutHandle,
    tonemap_bg: BindGroupHandle,
    tonemap_shader: ShaderHandle,
    tonemap_ldr_pipeline: RenderPipelineHandle,
    tonemap_present_pipeline: Option<RenderPipelineHandle>,
    tonemap_ext_pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,

    compute_clusters: Option<ComputeClusterResources>,
    compute_frustum_cull: Option<ComputeFrustumCullResources>,
    hiz_build: Option<HiZBuildResources>,
    cutout_shadows: Option<CutoutShadowPipelines3d>,
    decals: Option<DecalResources>,
    water3d: Option<Water3dResources>,
    volumetric: Option<Volumetric3dResources>,
    dof: Option<Dof3dResources>,
    fxaa: Option<Fxaa3dResources>,
    selection_id: Option<SelectionId3dResources>,
    depth_pin: Option<DepthPin3dResources>,
    foliage: Option<Foliage3dResources>,
    debris3d: Option<Debris3dResources>,
    shared_depth_ldr: Vec<SharedDepthLdrPipelineSet3d>,
    shared_depth_cached: Option<SharedDepthCachedFrame3d>,
    probe_capture: ProbeCaptureResources,
    meshes: Vec<UploadedMesh3d>,
}

impl Renderer3d {
    /// Creates a new Clustered Forward+ 3D renderer configured for the active `GpuDevice` tier.
    pub fn new(gpu: &mut GpuDevice, config: Renderer3dConfig) -> Result<Self, GpuError> {
        gpu.run_transactional(|gpu| Self::new_inner(gpu, config))
    }

    fn new_inner(gpu: &mut GpuDevice, mut config: Renderer3dConfig) -> Result<Self, GpuError> {
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(64);
        config.width = config.width.clamp(16, max_dim);
        config.height = config.height.clamp(16, max_dim);
        config.shadow_map_size = config.shadow_map_size.clamp(64, (max_dim / 2).min(2048));

        let mut registry = RenderFeatureRegistry::new();
        if config.enable_shadows {
            registry.register(Box::new(DirectionalShadow3dFeature))?;
        }
        if config.enable_ssao {
            registry.register(Box::new(Ssao3dFeature))?;
        }
        registry.register(Box::new(CoreForwardPlus3dFeature))?;
        if config.enable_cel_outlines {
            registry.register(Box::new(CelOutline3dFeature))?;
        }
        if config.enable_ssr {
            registry.register(Box::new(Ssr3dFeature))?;
        }
        if config.enable_bloom {
            registry.register(Box::new(HdrBloom3dFeature))?;
        }
        registry.register(Box::new(Tonemap3dFeature))?;
        // Validate the declared feature pass plan right at startup!
        let compiled_plan =
            registry
                .compile_plan(gpu.capabilities())
                .map_err(|e| GpuError::InvalidDescriptor {
                    field: "PassPlan",
                    detail: e.to_string(),
                })?;

        let use_compute_clusters = !config.force_cpu_clusters
            && gpu.capabilities().has_compute
            && gpu.capabilities().has_storage_buffers;
        let use_gpu_frustum_culling = !config.force_cpu_culling
            && gpu.capabilities().has_compute
            && gpu.capabilities().has_storage_buffers
            && gpu.capabilities().has_indirect_draw;

        let used_hdr_float = gpu.capabilities().has_hdr_render_targets;
        let hdr_format = if used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let max_msaa = if used_hdr_float {
            gpu.capabilities().max_msaa_samples_hdr
        } else {
            gpu.capabilities().max_msaa_samples_rgba8
        };
        let active_msaa_samples = if config.msaa_samples >= 4 && max_msaa >= 4 {
            4
        } else {
            1
        };

        // On restricted Tier0 adapters without Rgba16Float renderability, scale HDR by 0.25x on
        // write and 4.0x on tonemap read to retain 4.0x highlight headroom inside 8-bit targets.
        let (hdr_encode_scale, hdr_decode_scale) = if used_hdr_float {
            (1.0_f32, 1.0_f32)
        } else {
            (0.25_f32, 4.0_f32)
        };

        // 1. Render target textures (2x2 4-cascade CSM atlas: C0=TL, C1=TR, C2=BL, C3=BR)
        let shadow_tile_dim = if config.enable_shadows {
            config.shadow_map_size
        } else {
            4
        };
        let shadow_depth_tex = gpu.create_texture(&TextureDesc {
            label: "shadow_map_3d".to_owned(),
            width: shadow_tile_dim.saturating_mul(2),
            height: shadow_tile_dim.saturating_mul(2),
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let spot_shadow_tile_dim = SPOT_SHADOW_TILE_DIM_3D.min((max_dim / 2).max(64));
        let spot_shadow_depth_tex = gpu.create_texture(&TextureDesc {
            label: "spot_shadow_depth_atlas_3d".to_owned(),
            width: spot_shadow_tile_dim.saturating_mul(2),
            height: spot_shadow_tile_dim.saturating_mul(2),
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let point_shadow_tile_dim = POINT_SHADOW_TILE_DIM_3D.min((max_dim / 4).max(64));
        let point_shadow_depth_tex = gpu.create_texture(&TextureDesc {
            label: "point_shadow_depth_atlas_3d".to_owned(),
            width: point_shadow_tile_dim.saturating_mul(3),
            height: point_shadow_tile_dim.saturating_mul(4),
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let hdr_msaa_tex = if active_msaa_samples > 1 {
            Some(gpu.create_texture(&TextureDesc {
                label: "hdr_msaa_3d".to_owned(),
                width: config.width,
                height: config.height,
                sample_count: active_msaa_samples,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?)
        } else {
            None
        };
        let hdr_color_tex = gpu.create_texture(&TextureDesc {
            label: "hdr_color_3d".to_owned(),
            width: config.width,
            height: config.height,
            format: hdr_format,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let scene_depth_tex = gpu.create_texture(&TextureDesc {
            label: "scene_depth_3d".to_owned(),
            width: config.width,
            height: config.height,
            sample_count: active_msaa_samples,
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })?;
        let ldr_color_tex = gpu.create_texture(&TextureDesc {
            label: "ldr_color_3d".to_owned(),
            width: config.width,
            height: config.height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let black_fallback_tex = gpu.create_texture(&TextureDesc {
            label: "black_fallback_3d".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(black_fallback_tex, &[0, 0, 0, 255])?;
        let white_fallback_tex = gpu.create_texture(&TextureDesc {
            label: "white_fallback_3d".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(white_fallback_tex, &[255, 255, 255, 255])?;
        let default_color_lut = ColorLut3d::identity();
        let color_lut_tex = gpu.create_texture(&TextureDesc {
            label: "color_lut_strip_3d".to_owned(),
            width: COLOR_LUT_STRIP_WIDTH_3D,
            height: COLOR_LUT_STRIP_HEIGHT_3D,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(color_lut_tex, default_color_lut.strip_rgba8())?;

        // 1b. Split-Sum Specular IBL textures (5-mip octahedral prefilter + 64x64 GGX BRDF LUT)
        let default_env_map = PrefilteredEnvMap3d::default();
        let env_prefilter_tex = gpu.create_texture(&TextureDesc {
            label: "ibl_env_prefilter_3d".to_owned(),
            width: PREFILTER_ENV_BASE_DIM,
            height: PREFILTER_ENV_BASE_DIM,
            mip_levels: PREFILTER_ENV_MIP_LEVELS,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        for (mip_idx, mip_bytes) in default_env_map.mips.iter().enumerate() {
            let mip_u32 = u32::try_from(mip_idx).unwrap_or(0);
            gpu.write_texture_2d_mip(env_prefilter_tex, mip_u32, mip_bytes)?;
        }
        let brdf_lut = BrdfLut3d::generate();
        let brdf_lut_tex = gpu.create_texture(&TextureDesc {
            label: "ibl_brdf_lut_3d".to_owned(),
            width: BRDF_LUT_DIM,
            height: BRDF_LUT_DIM,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(brdf_lut_tex, &brdf_lut.rgba8)?;

        // 2. Samplers (hardware 2x2 PCF comparison + linear tonemap + trilinear IBL sampler)
        let shadow_sampler = gpu.create_sampler(&SamplerDesc {
            label: "shadow_pcf_sampler".to_owned(),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            compare: Some(CompareOp::LessEqual),
            ..SamplerDesc::default()
        })?;
        let linear_sampler = gpu.create_sampler(&SamplerDesc {
            label: "tonemap_linear_sampler".to_owned(),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            ..SamplerDesc::default()
        })?;
        let ibl_sampler = gpu.create_sampler(&SamplerDesc {
            label: "ibl_trilinear_sampler".to_owned(),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            ..SamplerDesc::default()
        })?;

        // 2b. Material TextureTable (all 3 lowerings; binding-array requires compute+storage too)
        let effective_table_override = if use_compute_clusters {
            config.force_table_mode
        } else {
            Some(ResourceTableMode::CompatBatched)
        };
        let mut texture_table = TextureTable::new(
            gpu,
            &TextureTableDesc {
                label: "renderer3d_materials".to_owned(),
                max_slots: MATERIAL_TEXTURE_TABLE_SLOTS,
                retirement_frames: 2,
                force_mode: effective_table_override,
                filter: FilterMode::Linear,
                address_mode: AddressMode::Repeat,
            },
        )?;
        let use_binding_array_materials =
            texture_table.mode() == ResourceTableMode::NativeBindingArray && use_compute_clusters;

        let material_bounded_bgl = if !use_binding_array_materials {
            Some(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "material_maps_bounded_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                ],
            })?)
        } else {
            None
        };

        let mut owned_textures = Vec::new();
        let make_1x1 = |gpu: &mut GpuDevice,
                        owned: &mut Vec<TextureHandle>,
                        label: &str,
                        rgba: [u8; 4]|
         -> Result<TextureHandle, GpuError> {
            let tex = gpu.create_texture(&TextureDesc {
                label: label.to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            gpu.write_texture_2d(tex, &rgba)?;
            owned.push(tex);
            Ok(tex)
        };
        let def_white_tex = make_1x1(
            gpu,
            &mut owned_textures,
            "default_albedo_1x1",
            [255, 255, 255, 255],
        )?;
        let def_normal_tex = make_1x1(
            gpu,
            &mut owned_textures,
            "default_normal_1x1",
            [128, 128, 255, 255],
        )?;
        let def_orm_tex = make_1x1(
            gpu,
            &mut owned_textures,
            "default_orm_1x1",
            [255, 255, 255, 255],
        )?;
        let def_white_slot = texture_table.insert(gpu, def_white_tex)?;
        let def_normal_slot = texture_table.insert(gpu, def_normal_tex)?;
        let def_orm_slot = texture_table.insert(gpu, def_orm_tex)?;
        let def_bounded_bg = if let Some(bgl) = material_bounded_bgl {
            Some(gpu.create_bind_group(&BindGroupDesc {
                label: "material_default_bounded_bg_3d".to_owned(),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(
                            texture_table.texture_or_error(def_white_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(
                            texture_table.texture_or_error(def_normal_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(
                            texture_table.texture_or_error(def_orm_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(texture_table.default_sampler()),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Texture(
                            texture_table.texture_or_error(def_white_slot),
                        ),
                    },
                ],
            })?)
        } else {
            None
        };
        let material_sets = vec![MaterialTextureSetEntry {
            albedo_slot: def_white_slot,
            normal_slot: def_normal_slot,
            orm_slot: def_orm_slot,
            emissive_slot: def_white_slot,
            bounded_bg: def_bounded_bg,
        }];

        // 3. Buffers & DynamicBufferRing
        let frame_uniform_buf = gpu.create_buffer_init(
            "frame_uniform_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&FrameUniform3d::default()),
        )?;
        let shadow_cascade_bufs = [
            gpu.create_buffer_init(
                "shadow_cascade_c0_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&ShadowCascadeUniform3d {
                    cascade_index: 0.0,
                    ..ShadowCascadeUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "shadow_cascade_c1_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&ShadowCascadeUniform3d {
                    cascade_index: 1.0,
                    ..ShadowCascadeUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "shadow_cascade_c2_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&ShadowCascadeUniform3d {
                    cascade_index: 2.0,
                    ..ShadowCascadeUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "shadow_cascade_c3_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&ShadowCascadeUniform3d {
                    cascade_index: 3.0,
                    ..ShadowCascadeUniform3d::default()
                }),
            )?,
        ];
        let spot_shadow_table_buf = gpu.create_buffer_init(
            "spot_shadow_table_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&SpotShadowTable3d::default()),
        )?;
        let spot_shadow_slot_bufs = [
            gpu.create_buffer_init(
                "spot_shadow_slot0_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SpotShadowSlotUniform3d {
                    slot_index: 0.0,
                    ..SpotShadowSlotUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "spot_shadow_slot1_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SpotShadowSlotUniform3d {
                    slot_index: 1.0,
                    ..SpotShadowSlotUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "spot_shadow_slot2_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SpotShadowSlotUniform3d {
                    slot_index: 2.0,
                    ..SpotShadowSlotUniform3d::default()
                }),
            )?,
            gpu.create_buffer_init(
                "spot_shadow_slot3_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SpotShadowSlotUniform3d {
                    slot_index: 3.0,
                    ..SpotShadowSlotUniform3d::default()
                }),
            )?,
        ];
        let point_shadow_table_buf = gpu.create_buffer_init(
            "point_shadow_table_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&PointShadowTable3d::default()),
        )?;
        let default_point_face = PointShadowFaceUniform3d::default();
        let mut point_shadow_face_vec = Vec::with_capacity(POINT_SHADOW_TOTAL_TILES_3D);
        for f_idx in 0..POINT_SHADOW_TOTAL_TILES_3D {
            point_shadow_face_vec.push(gpu.create_buffer_init(
                format!("point_shadow_face{f_idx}_3d"),
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&default_point_face),
            )?);
        }
        let point_shadow_face_bufs: [BufferHandle; POINT_SHADOW_TOTAL_TILES_3D] =
            point_shadow_face_vec
                .try_into()
                .expect("exact 12 point-shadow face UBOs");
        let light_table_buf = gpu.create_buffer_init(
            "light_table_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&PointLightTable3d::default()),
        )?;
        let cluster_usage = if use_compute_clusters {
            BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST
        } else {
            BufferUsage::UNIFORM | BufferUsage::COPY_DST
        };
        let cluster_masks_buf = gpu.create_buffer_init(
            "cluster_masks_3d",
            cluster_usage,
            bytemuck::bytes_of(&ClusterMasks3d::default()),
        )?;
        let object_table_buf = gpu.create_buffer_init(
            "object_table_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&ObjectTable3d::default()),
        )?;
        let skin_palette_buf = gpu.create_buffer_init(
            "skin_palette_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&SkinPalette3d::default()),
        )?;
        let sky_uniform_buf = gpu.create_buffer_init(
            "sky_uniform_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&SkyUniform3d::default()),
        )?;
        let tonemap_uniform_buf = gpu.create_buffer_init(
            "tonemap_uniform_3d",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&TonemapUniform3d::default()),
        )?;
        let ring_bytes_per_frame =
            ((gpu.capabilities().max_buffer_size_bytes / 3) & !255).clamp(16 * 1024, 256 * 1024);
        let instance_ring = DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer3d_instance_idx_ring".to_owned(),
                bytes_per_frame: ring_bytes_per_frame,
                frames_in_flight: 3,
                usage: BufferUsage::VERTEX,
            },
        )?;
        let debug_line_ring = DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer3d_debug_line_ring".to_owned(),
                bytes_per_frame: ring_bytes_per_frame,
                frames_in_flight: 3,
                usage: BufferUsage::VERTEX,
            },
        )?;
        let billboard_ring = DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer3d_billboard_ring".to_owned(),
                bytes_per_frame: ring_bytes_per_frame,
                frames_in_flight: 3,
                usage: BufferUsage::VERTEX,
            },
        )?;

        // 4. Shared ObjectTable + SkinPalette bind group (@group(1) for shadow + forward + outline)
        let object_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "object_table_bgl_3d".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
            ],
        })?;
        let object_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "object_table_bg_3d".to_owned(),
            layout: object_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: object_table_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: skin_palette_buf,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        })?;

        // 5. Shadow depth pass pipeline (2-cascade CSM atlas)
        let shadow_bgl_frame = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "shadow_frame_bgl_3d".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
            ],
        })?;
        let mut make_shadow_bg = |label: &str, cbuf: BufferHandle| {
            gpu.create_bind_group(&BindGroupDesc {
                label: label.to_owned(),
                layout: shadow_bgl_frame,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: frame_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: cbuf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })
        };
        let shadow_bgs = [
            make_shadow_bg("shadow_frame_c0_bg_3d", shadow_cascade_bufs[0])?,
            make_shadow_bg("shadow_frame_c1_bg_3d", shadow_cascade_bufs[1])?,
            make_shadow_bg("shadow_frame_c2_bg_3d", shadow_cascade_bufs[2])?,
            make_shadow_bg("shadow_frame_c3_bg_3d", shadow_cascade_bufs[3])?,
        ];
        let shadow_shader = gpu.create_shader(&ShaderDesc {
            label: "shadow_depth_3d".to_owned(),
            wgsl: SHADOW_DEPTH_WGSL.to_owned(),
        })?;
        let instance_idx_layout = VertexBufferLayout {
            array_stride: INSTANCE_GPU_3D_STRIDE,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 3,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 7,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 8,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 9,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 64,
                    shader_location: 10,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 80,
                    shader_location: 11,
                    format: VertexFormat::Float32x4,
                },
            ],
        };
        let shadow_pos_layout = VertexBufferLayout {
            array_stride: 56,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 52,
                    shader_location: 6,
                    format: VertexFormat::Unorm8x4,
                },
            ],
        };
        let shadow_desc_back = RenderPipelineDesc {
            label: "shadow_depth_pipeline_3d".to_owned(),
            shader: shadow_shader,
            vertex_entry: "vs_shadow".to_owned(),
            fragment_entry: Some("fs_shadow".to_owned()),
            bind_group_layouts: vec![shadow_bgl_frame, object_bgl],
            vertex_buffers: vec![shadow_pos_layout.clone(), instance_idx_layout.clone()],
            color_targets: Vec::new(),
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: DepthBias::shadow_default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: 1,
        };
        let shadow_pipeline = gpu.create_render_pipeline(&shadow_desc_back)?;
        let shadow_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "shadow_depth_cw_pipeline_3d".to_owned(),
                ..shadow_desc_back
            },
        )?;
        let shadow_double_sided_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow_depth_double_sided_pipeline_3d".to_owned(),
            shader: shadow_shader,
            vertex_entry: "vs_shadow".to_owned(),
            fragment_entry: Some("fs_shadow".to_owned()),
            bind_group_layouts: vec![shadow_bgl_frame, object_bgl],
            vertex_buffers: vec![shadow_pos_layout.clone(), instance_idx_layout.clone()],
            color_targets: Vec::new(),
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: DepthBias::shadow_default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        let mut make_spot_shadow_bg = |label: &str, sbuf: BufferHandle| {
            gpu.create_bind_group(&BindGroupDesc {
                label: label.to_owned(),
                layout: shadow_bgl_frame,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: spot_shadow_table_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: sbuf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })
        };
        let spot_shadow_bgs = [
            make_spot_shadow_bg("spot_shadow_slot0_bg_3d", spot_shadow_slot_bufs[0])?,
            make_spot_shadow_bg("spot_shadow_slot1_bg_3d", spot_shadow_slot_bufs[1])?,
            make_spot_shadow_bg("spot_shadow_slot2_bg_3d", spot_shadow_slot_bufs[2])?,
            make_spot_shadow_bg("spot_shadow_slot3_bg_3d", spot_shadow_slot_bufs[3])?,
        ];
        let spot_shadow_shader = gpu.create_shader(&ShaderDesc {
            label: "spot_shadow_depth_3d".to_owned(),
            wgsl: SPOT_SHADOW_DEPTH_WGSL.to_owned(),
        })?;
        let spot_shadow_desc_back = RenderPipelineDesc {
            label: "spot_shadow_depth_pipeline_3d".to_owned(),
            shader: spot_shadow_shader,
            vertex_entry: "vs_spot_shadow".to_owned(),
            fragment_entry: Some("fs_spot_shadow".to_owned()),
            bind_group_layouts: vec![shadow_bgl_frame, object_bgl],
            vertex_buffers: vec![shadow_pos_layout.clone(), instance_idx_layout.clone()],
            color_targets: Vec::new(),
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: DepthBias::shadow_default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: 1,
        };
        let spot_shadow_pipeline = gpu.create_render_pipeline(&spot_shadow_desc_back)?;
        let spot_shadow_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "spot_shadow_depth_cw_pipeline_3d".to_owned(),
                ..spot_shadow_desc_back
            },
        )?;
        let spot_shadow_double_sided_pipeline =
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "spot_shadow_depth_double_sided_pipeline_3d".to_owned(),
                shader: spot_shadow_shader,
                vertex_entry: "vs_spot_shadow".to_owned(),
                fragment_entry: Some("fs_spot_shadow".to_owned()),
                bind_group_layouts: vec![shadow_bgl_frame, object_bgl],
                vertex_buffers: vec![shadow_pos_layout.clone(), instance_idx_layout.clone()],
                color_targets: Vec::new(),
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::shadow_default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
        let point_shadow_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "point_shadow_bgl_3d".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let mut point_shadow_bg_vec = Vec::with_capacity(POINT_SHADOW_TOTAL_TILES_3D);
        for (f_idx, &fbuf) in point_shadow_face_bufs.iter().enumerate() {
            point_shadow_bg_vec.push(gpu.create_bind_group(&BindGroupDesc {
                label: format!("point_shadow_face{f_idx}_bg_3d"),
                layout: point_shadow_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: fbuf,
                        offset: 0,
                        size: None,
                    },
                }],
            })?);
        }
        let point_shadow_bgs: [BindGroupHandle; POINT_SHADOW_TOTAL_TILES_3D] = point_shadow_bg_vec
            .try_into()
            .expect("exact 12 point-shadow face bind groups");
        let point_shadow_shader = gpu.create_shader(&ShaderDesc {
            label: "point_shadow_depth_3d".to_owned(),
            wgsl: POINT_SHADOW_DEPTH_WGSL.to_owned(),
        })?;
        let point_shadow_desc_back = RenderPipelineDesc {
            label: "point_shadow_depth_pipeline_3d".to_owned(),
            shader: point_shadow_shader,
            vertex_entry: "vs_point_shadow".to_owned(),
            fragment_entry: Some("fs_point_shadow".to_owned()),
            bind_group_layouts: vec![point_shadow_bgl, object_bgl],
            vertex_buffers: vec![shadow_pos_layout.clone(), instance_idx_layout.clone()],
            color_targets: Vec::new(),
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: DepthBias::shadow_default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: 1,
        };
        let point_shadow_pipeline = gpu.create_render_pipeline(&point_shadow_desc_back)?;
        let point_shadow_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "point_shadow_depth_cw_pipeline_3d".to_owned(),
                ..point_shadow_desc_back
            },
        )?;
        let point_shadow_double_sided_pipeline =
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "point_shadow_depth_double_sided_pipeline_3d".to_owned(),
                shader: point_shadow_shader,
                vertex_entry: "vs_point_shadow".to_owned(),
                fragment_entry: Some("fs_point_shadow".to_owned()),
                bind_group_layouts: vec![point_shadow_bgl, object_bgl],
                vertex_buffers: vec![shadow_pos_layout, instance_idx_layout.clone()],
                color_targets: Vec::new(),
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::shadow_default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;

        // 6. Sky pass pipeline (drawn at start of HDR render pass before opaque meshes)
        let sky_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "sky_bgl_3d".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let sky_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "sky_bg_3d".to_owned(),
            layout: sky_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: sky_uniform_buf,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        let sky_shader = gpu.create_shader(&ShaderDesc {
            label: "sky_3d".to_owned(),
            wgsl: SKY_WGSL.to_owned(),
        })?;
        let sky_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "sky_pipeline_3d".to_owned(),
            shader: sky_shader,
            vertex_entry: "vs_sky".to_owned(),
            fragment_entry: Some("fs_sky".to_owned()),
            bind_group_layouts: vec![sky_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::Always,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        })?;

        // 6b. Removable Ssao3dFeature (half-res 1x Normal+LinearDepth prepass + 12-tap SSAO + bilateral blur)
        let ssao = if config.enable_ssao {
            let sw = (config.width / 2).max(16);
            let sh = (config.height / 2).max(16);
            let sw_f = f32::from(u16::try_from(sw).unwrap_or(160));
            let sh_f = f32::from(u16::try_from(sh).unwrap_or(90));
            let nearest_sampler = gpu.create_sampler(&SamplerDesc {
                label: "ssao_nearest_sampler_3d".to_owned(),
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?;
            let prepass_tex = gpu.create_texture(&TextureDesc {
                label: "ssao_prepass_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let prepass_depth_tex = gpu.create_texture(&TextureDesc {
                label: "ssao_prepass_depth_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?;
            let ping_tex = gpu.create_texture(&TextureDesc {
                label: "ssao_ping_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let pong_tex = gpu.create_texture(&TextureDesc {
                label: "ssao_pong_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let ssao_uniform_buf = gpu.create_buffer_init(
                "ssao_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SsaoUniform3d::default()),
            )?;
            let blur_h_uniform_buf = gpu.create_buffer_init(
                "ssao_blur_h_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SsaoBlurUniform3d {
                    dir_thresh: [1.0 / sw_f, 0.0, 0.006, 0.0],
                }),
            )?;
            let blur_v_uniform_buf = gpu.create_buffer_init(
                "ssao_blur_v_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SsaoBlurUniform3d {
                    dir_thresh: [0.0, 1.0 / sh_f, 0.006, 0.0],
                }),
            )?;
            let prepass_frame_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ssao_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?;
            let prepass_frame_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssao_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_uniform_buf,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let prepass_shader = gpu.create_shader(&ShaderDesc {
                label: "ssao_prepass_3d".to_owned(),
                wgsl: SSAO_PREPASS_WGSL.to_owned(),
            })?;
            let prepass_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let ssao_desc_back = RenderPipelineDesc {
                label: "ssao_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                vertex_buffers: vec![prepass_vtx_layout.clone(), instance_idx_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = gpu.create_render_pipeline(&ssao_desc_back)?;
            let prepass_cw_pipeline = create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "ssao_prepass_cw_pipeline_3d".to_owned(),
                    ..ssao_desc_back
                },
            )?;
            let ssao_desc_ds = RenderPipelineDesc {
                label: "ssao_prepass_double_sided_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                vertex_buffers: vec![prepass_vtx_layout, instance_idx_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline = gpu.create_render_pipeline(&ssao_desc_ds)?;
            let prepass_double_sided_cw_pipeline = create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "ssao_prepass_double_sided_cw_pipeline_3d".to_owned(),
                    ..ssao_desc_ds
                },
            )?;
            let quad_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ssao_quad_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?;
            let occ_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssao_occlusion_bg_3d".to_owned(),
                layout: quad_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(prepass_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: ssao_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let blur_h_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssao_blur_h_bg_3d".to_owned(),
                layout: quad_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(ping_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: blur_h_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let blur_v_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssao_blur_v_bg_3d".to_owned(),
                layout: quad_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(pong_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: blur_v_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let occ_shader = gpu.create_shader(&ShaderDesc {
                label: "ssao_occlusion_3d".to_owned(),
                wgsl: SSAO_OCCLUSION_WGSL.to_owned(),
            })?;
            let occ_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "ssao_occlusion_pipeline_3d".to_owned(),
                shader: occ_shader,
                vertex_entry: "vs_ssao_quad".to_owned(),
                fragment_entry: Some("fs_ssao_occlusion".to_owned()),
                bind_group_layouts: vec![quad_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            let blur_shader = gpu.create_shader(&ShaderDesc {
                label: "ssao_blur_3d".to_owned(),
                wgsl: SSAO_BLUR_WGSL.to_owned(),
            })?;
            let blur_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "ssao_blur_pipeline_3d".to_owned(),
                shader: blur_shader,
                vertex_entry: "vs_ssao_blur".to_owned(),
                fragment_entry: Some("fs_ssao_blur".to_owned()),
                bind_group_layouts: vec![quad_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            Some(SsaoResources {
                width: sw,
                height: sh,
                nearest_sampler,
                prepass_tex,
                prepass_depth_tex,
                ping_tex,
                pong_tex,
                ssao_uniform_buf,
                blur_h_uniform_buf,
                blur_v_uniform_buf,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                quad_bgl,
                occ_bg,
                blur_h_bg,
                blur_v_bg,
                occ_shader,
                occ_pipeline,
                blur_shader,
                blur_pipeline,
            })
        } else {
            None
        };
        let ssao_bound_tex = ssao.as_ref().map_or(white_fallback_tex, |s| s.ping_tex);

        // 7. Forward+ PBR + Cel pipeline (storage clusters on Tier1+, uniform clusters on Tier0)
        let cluster_binding_kind = if use_compute_clusters {
            BindingKind::StorageBufferReadOnly
        } else {
            BindingKind::UniformBuffer
        };
        let forward_bgl_scene = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "forward_scene_bgl_3d".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: cluster_binding_kind,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::DepthTexture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::ComparisonSampler,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 9,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 10,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::DepthTexture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 11,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 12,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::DepthTexture2d,
                    array_count: None,
                },
            ],
        })?;
        let forward_bg_scene = gpu.create_bind_group(&BindGroupDesc {
            label: "forward_scene_bg_3d".to_owned(),
            layout: forward_bgl_scene,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_uniform_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: light_table_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Buffer {
                        buffer: cluster_masks_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(shadow_depth_tex),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(shadow_sampler),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Texture(env_prefilter_tex),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::Texture(brdf_lut_tex),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::Sampler(ibl_sampler),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::Texture(ssao_bound_tex),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::Buffer {
                        buffer: spot_shadow_table_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 10,
                    resource: BindingResource::Texture(spot_shadow_depth_tex),
                },
                BindGroupEntry {
                    binding: 11,
                    resource: BindingResource::Buffer {
                        buffer: point_shadow_table_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 12,
                    resource: BindingResource::Texture(point_shadow_depth_tex),
                },
            ],
        })?;
        let forward_shader = gpu.create_shader(&ShaderDesc {
            label: if use_binding_array_materials {
                "forward_plus_binding_array_3d".to_owned()
            } else if use_compute_clusters {
                "forward_plus_storage_3d".to_owned()
            } else {
                "forward_plus_uniform_3d".to_owned()
            },
            wgsl: if use_binding_array_materials {
                FORWARD_PLUS_BINDING_ARRAY_WGSL.to_owned()
            } else if use_compute_clusters {
                FORWARD_PLUS_STORAGE_WGSL.to_owned()
            } else {
                FORWARD_PLUS_UNIFORM_WGSL.to_owned()
            },
        })?;
        let forward_mat_bgl = if use_binding_array_materials {
            texture_table.bind_group_layout()
        } else {
            material_bounded_bgl.expect("bounded material bgl present when not binding-array")
        };
        let fwd_desc_back = RenderPipelineDesc {
            label: "forward_plus_pipeline_3d".to_owned(),
            shader: forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some("fs_forward".to_owned()),
            bind_group_layouts: vec![forward_bgl_scene, object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout.clone()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: active_msaa_samples,
        };
        let forward_pipeline = gpu.create_render_pipeline(&fwd_desc_back)?;
        let forward_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "forward_plus_cw_pipeline_3d".to_owned(),
                ..fwd_desc_back
            },
        )?;
        let fwd_desc_ds = RenderPipelineDesc {
            label: "forward_plus_double_sided_pipeline_3d".to_owned(),
            shader: forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some("fs_forward".to_owned()),
            bind_group_layouts: vec![forward_bgl_scene, object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout.clone()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        };
        let forward_double_sided_pipeline = gpu.create_render_pipeline(&fwd_desc_ds)?;
        let forward_double_sided_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "forward_plus_double_sided_cw_pipeline_3d".to_owned(),
                ..fwd_desc_ds
            },
        )?;
        let fwd_trans_desc_back = RenderPipelineDesc {
            label: "forward_plus_transparent_pipeline_3d".to_owned(),
            shader: forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some("fs_forward_transparent".to_owned()),
            bind_group_layouts: vec![forward_bgl_scene, object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout.clone()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: active_msaa_samples,
        };
        let forward_transparent_pipeline = gpu.create_render_pipeline(&fwd_trans_desc_back)?;
        let forward_transparent_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "forward_plus_transparent_cw_pipeline_3d".to_owned(),
                ..fwd_trans_desc_back
            },
        )?;
        let fwd_trans_desc_ds = RenderPipelineDesc {
            label: "forward_plus_transparent_double_sided_pipeline_3d".to_owned(),
            shader: forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some("fs_forward_transparent".to_owned()),
            bind_group_layouts: vec![forward_bgl_scene, object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout.clone()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        };
        let forward_transparent_double_sided_pipeline =
            gpu.create_render_pipeline(&fwd_trans_desc_ds)?;
        let forward_transparent_double_sided_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: "forward_plus_transparent_double_sided_cw_pipeline_3d".to_owned(),
                ..fwd_trans_desc_ds
            },
        )?;

        // 7b. Removable CelOutline3dFeature pipeline (CullMode::Front inverted hull)
        let cel_outline = if config.enable_cel_outlines {
            let frame_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "cel_outline_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?;
            let frame_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "cel_outline_frame_bg_3d".to_owned(),
                layout: frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_uniform_buf,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let shader = gpu.create_shader(&ShaderDesc {
                label: "cel_outline_3d".to_owned(),
                wgsl: CEL_OUTLINE_WGSL.to_owned(),
            })?;
            let pos_norm_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let outline_desc = RenderPipelineDesc {
                label: "cel_outline_pipeline_3d".to_owned(),
                shader,
                vertex_entry: "vs_outline".to_owned(),
                fragment_entry: Some("fs_outline".to_owned()),
                bind_group_layouts: vec![frame_bgl, object_bgl],
                vertex_buffers: vec![pos_norm_layout, instance_idx_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Front,
                sample_count: active_msaa_samples,
            };
            let pipeline = gpu.create_render_pipeline(&outline_desc)?;
            let cw_pipeline = create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "cel_outline_cw_pipeline_3d".to_owned(),
                    ..outline_desc
                },
            )?;
            Some(CelOutlineResources {
                frame_bgl,
                frame_bg,
                shader,
                pipeline,
                cw_pipeline,
            })
        } else {
            None
        };

        // 7b2. Removable Ssr3dFeature resources (half-res MRT Normal+Depth + Mat prepass -> view-space raymarch)
        let ssr = if config.enable_ssr {
            let sw = (config.width / 2).max(16);
            let sh = (config.height / 2).max(16);
            let nearest_sampler = gpu.create_sampler(&SamplerDesc {
                label: "ssr_nearest_sampler_3d".to_owned(),
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?;
            let gbuf_nd_tex = gpu.create_texture(&TextureDesc {
                label: "ssr_gbuf_nd_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let gbuf_mat_tex = gpu.create_texture(&TextureDesc {
                label: "ssr_gbuf_mat_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let gbuf_depth_tex = gpu.create_texture(&TextureDesc {
                label: "ssr_gbuf_depth_3d".to_owned(),
                width: sw,
                height: sh,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?;
            let color_tex = gpu.create_texture(&TextureDesc {
                label: "ssr_color_3d".to_owned(),
                width: sw,
                height: sh,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let ssr_uniform_buf = gpu.create_buffer_init(
                "ssr_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&SsrUniform3d::default()),
            )?;
            let prepass_frame_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ssr_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?;
            let prepass_frame_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssr_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_uniform_buf,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let prepass_shader = gpu.create_shader(&ShaderDesc {
                label: "ssr_prepass_3d".to_owned(),
                wgsl: SSR_PREPASS_WGSL.to_owned(),
            })?;
            let ssr_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let ssr_targets = vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
            ];
            let ssr_desc_back = RenderPipelineDesc {
                label: "ssr_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssr_prepass".to_owned(),
                fragment_entry: Some("fs_ssr_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                vertex_buffers: vec![ssr_vtx_layout.clone(), instance_idx_layout.clone()],
                color_targets: ssr_targets.clone(),
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = gpu.create_render_pipeline(&ssr_desc_back)?;
            let prepass_cw_pipeline = create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "ssr_prepass_cw_pipeline_3d".to_owned(),
                    ..ssr_desc_back
                },
            )?;
            let ssr_desc_ds = RenderPipelineDesc {
                label: "ssr_prepass_double_sided_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssr_prepass".to_owned(),
                fragment_entry: Some("fs_ssr_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                vertex_buffers: vec![ssr_vtx_layout, instance_idx_layout.clone()],
                color_targets: ssr_targets,
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline = gpu.create_render_pipeline(&ssr_desc_ds)?;
            let prepass_double_sided_cw_pipeline = create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "ssr_prepass_double_sided_cw_pipeline_3d".to_owned(),
                    ..ssr_desc_ds
                },
            )?;
            let trace_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ssr_trace_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?;
            let trace_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "ssr_trace_bg_3d".to_owned(),
                layout: trace_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(hdr_color_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(gbuf_nd_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(gbuf_mat_tex),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::Buffer {
                            buffer: ssr_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let trace_shader = gpu.create_shader(&ShaderDesc {
                label: "ssr_trace_3d".to_owned(),
                wgsl: SSR_TRACE_WGSL.to_owned(),
            })?;
            let trace_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "ssr_trace_pipeline_3d".to_owned(),
                shader: trace_shader,
                vertex_entry: "vs_ssr_quad".to_owned(),
                fragment_entry: Some("fs_ssr_trace".to_owned()),
                bind_group_layouts: vec![trace_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            Some(SsrResources {
                width: sw,
                height: sh,
                nearest_sampler,
                gbuf_nd_tex,
                gbuf_mat_tex,
                gbuf_depth_tex,
                color_tex,
                ssr_uniform_buf,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                trace_bgl,
                trace_bg,
                trace_shader,
                trace_pipeline,
            })
        } else {
            None
        };

        // 7c. Removable HdrBloom3dFeature resources (half-res bright extract + separable 9-tap blur)
        let bloom = if config.enable_bloom {
            let bw = (config.width / 2).max(16);
            let bh = (config.height / 2).max(16);
            let ping_tex = gpu.create_texture(&TextureDesc {
                label: "bloom_ping_3d".to_owned(),
                width: bw,
                height: bh,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let pong_tex = gpu.create_texture(&TextureDesc {
                label: "bloom_pong_3d".to_owned(),
                width: bw,
                height: bh,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let extract_uniform_buf = gpu.create_buffer_init(
                "bloom_extract_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&BloomUniform3d::default()),
            )?;
            let bw_f = f32::from(u16::try_from(bw).unwrap_or(160));
            let bh_f = f32::from(u16::try_from(bh).unwrap_or(90));
            let blur_h_uniform_buf = gpu.create_buffer_init(
                "bloom_blur_h_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&BloomUniform3d {
                    param0: 1.0,
                    param1: 0.0,
                    param2: 1.0 / bw_f,
                    param3: 1.0 / bh_f,
                }),
            )?;
            let blur_v_uniform_buf = gpu.create_buffer_init(
                "bloom_blur_v_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&BloomUniform3d {
                    param0: 0.0,
                    param1: 1.0,
                    param2: 1.0 / bw_f,
                    param3: 1.0 / bh_f,
                }),
            )?;
            let pass_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "bloom_pass_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?;
            let extract_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "bloom_extract_bg_3d".to_owned(),
                layout: pass_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(hdr_color_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: extract_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let blur_h_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "bloom_blur_h_bg_3d".to_owned(),
                layout: pass_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(ping_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: blur_h_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let blur_v_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "bloom_blur_v_bg_3d".to_owned(),
                layout: pass_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(pong_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: blur_v_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let extract_shader = gpu.create_shader(&ShaderDesc {
                label: "bloom_extract_3d".to_owned(),
                wgsl: BLOOM_EXTRACT_WGSL.to_owned(),
            })?;
            let extract_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "bloom_extract_pipeline_3d".to_owned(),
                shader: extract_shader,
                vertex_entry: "vs_bloom".to_owned(),
                fragment_entry: Some("fs_bloom_extract".to_owned()),
                bind_group_layouts: vec![pass_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            let blur_shader = gpu.create_shader(&ShaderDesc {
                label: "bloom_blur_3d".to_owned(),
                wgsl: BLOOM_BLUR_WGSL.to_owned(),
            })?;
            let blur_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "bloom_blur_pipeline_3d".to_owned(),
                shader: blur_shader,
                vertex_entry: "vs_blur".to_owned(),
                fragment_entry: Some("fs_bloom_blur".to_owned()),
                bind_group_layouts: vec![pass_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            Some(BloomResources {
                width: bw,
                height: bh,
                ping_tex,
                pong_tex,
                extract_uniform_buf,
                blur_h_uniform_buf,
                blur_v_uniform_buf,
                pass_bgl,
                extract_bg,
                blur_h_bg,
                blur_v_bg,
                extract_shader,
                extract_pipeline,
                blur_shader,
                blur_pipeline,
            })
        } else {
            None
        };

        // 8. Compute cluster culling resources (Tier1+ only)
        let compute_clusters = if use_compute_clusters {
            let cull_uniform_buf = gpu.create_buffer_init(
                "cluster_cull_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&ClusterCullUniform3d::default()),
            )?;
            let cull_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "cluster_cull_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadWrite,
                        array_count: None,
                    },
                ],
            })?;
            let cull_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "cluster_cull_bg_3d".to_owned(),
                layout: cull_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: cull_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: light_table_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: cluster_masks_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let cull_shader = gpu.create_shader(&ShaderDesc {
                label: "cluster_cull_compute_3d".to_owned(),
                wgsl: CLUSTER_CULL_COMPUTE_WGSL.to_owned(),
            })?;
            let cull_pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
                label: "cluster_cull_pipeline_3d".to_owned(),
                shader: cull_shader,
                entry_point: "cs_cluster_cull".to_owned(),
                bind_group_layouts: vec![cull_bgl],
            })?;
            Some(ComputeClusterResources {
                cull_uniform_buf,
                cull_bgl,
                cull_bg,
                cull_shader,
                cull_pipeline,
            })
        } else {
            None
        };

        // 8b. Compute frustum + optional Hi-Z occlusion culling + draw_indexed_indirect (Tier1+ only)
        let (compute_frustum_cull, hiz_build) = if use_gpu_frustum_culling {
            let cull_uniform_buf = gpu.create_buffer_init(
                "frustum_cull_uniform_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&FrustumCullUniform3d::default()),
            )?;
            let cull_objects_buf = gpu.create_buffer_init(
                "frustum_cull_objects_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&CullObjectTable3d::default()),
            )?;
            let indirect_draws_buf = gpu.create_buffer_init(
                "indirect_draws_3d",
                BufferUsage::STORAGE
                    | BufferUsage::INDIRECT
                    | BufferUsage::COPY_SRC
                    | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&IndirectBatch3d::default()),
            )?;
            let hiz_init = vec![1.0f32; usize::try_from(HIZ_TOTAL_TEXELS).unwrap_or(5461)];
            let hiz_pyramid_buf = gpu.create_buffer_init(
                "hiz_pyramid_3d",
                BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                bytemuck::cast_slice(&hiz_init),
            )?;
            let cull_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "frustum_cull_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadWrite,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadOnly,
                        array_count: None,
                    },
                ],
            })?;
            let cull_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "frustum_cull_bg_3d".to_owned(),
                layout: cull_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: cull_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: cull_objects_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: indirect_draws_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer {
                            buffer: hiz_pyramid_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            let cull_shader = gpu.create_shader(&ShaderDesc {
                label: "frustum_cull_compute_3d".to_owned(),
                wgsl: FRUSTUM_CULL_COMPUTE_WGSL.to_owned(),
            })?;
            let cull_pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
                label: "frustum_cull_pipeline_3d".to_owned(),
                shader: cull_shader,
                entry_point: "cs_frustum_cull".to_owned(),
                bind_group_layouts: vec![cull_bgl],
            })?;

            let hiz_build = if config.enable_hiz_occlusion {
                let prepass_tex = gpu.create_texture(&TextureDesc {
                    label: "hiz_prepass_3d".to_owned(),
                    width: HIZ_BASE_DIM,
                    height: HIZ_BASE_DIM,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT
                        | TextureUsage::SAMPLED
                        | TextureUsage::COPY_SRC,
                    ..TextureDesc::default()
                })?;
                let prepass_depth_tex = gpu.create_texture(&TextureDesc {
                    label: "hiz_prepass_depth_3d".to_owned(),
                    width: HIZ_BASE_DIM,
                    height: HIZ_BASE_DIM,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?;
                let prepass_frame_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "hiz_prepass_frame_bgl_3d".to_owned(),
                    entries: vec![BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    }],
                })?;
                let prepass_frame_bg = gpu.create_bind_group(&BindGroupDesc {
                    label: "hiz_prepass_frame_bg_3d".to_owned(),
                    layout: prepass_frame_bgl,
                    entries: vec![BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: frame_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    }],
                })?;
                let prepass_shader = gpu.create_shader(&ShaderDesc {
                    label: "hiz_prepass_3d".to_owned(),
                    wgsl: SSAO_PREPASS_WGSL.to_owned(),
                })?;
                let hiz_vtx_layout = VertexBufferLayout {
                    array_stride: 56,
                    step_mode: VertexStepMode::Vertex,
                    attributes: vec![
                        VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: VertexFormat::Float32x3,
                        },
                        VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: VertexFormat::Float32x3,
                        },
                        VertexAttribute {
                            offset: 48,
                            shader_location: 5,
                            format: VertexFormat::Uint32,
                        },
                        VertexAttribute {
                            offset: 52,
                            shader_location: 6,
                            format: VertexFormat::Unorm8x4,
                        },
                    ],
                };
                let hiz_desc_back = RenderPipelineDesc {
                    label: "hiz_prepass_pipeline_3d".to_owned(),
                    shader: prepass_shader,
                    vertex_entry: "vs_ssao_prepass".to_owned(),
                    fragment_entry: Some("fs_ssao_prepass".to_owned()),
                    bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                    vertex_buffers: vec![hiz_vtx_layout.clone(), instance_idx_layout.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: Some(DepthState {
                        format: TextureFormat::Depth24Plus,
                        depth_write: true,
                        depth_compare: CompareOp::LessEqual,
                        ..DepthState::default()
                    }),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::Back,
                    sample_count: 1,
                };
                let prepass_pipeline = gpu.create_render_pipeline(&hiz_desc_back)?;
                let prepass_cw_pipeline = create_cw_pipeline(
                    gpu,
                    &RenderPipelineDesc {
                        label: "hiz_prepass_cw_pipeline_3d".to_owned(),
                        ..hiz_desc_back
                    },
                )?;
                let hiz_desc_ds = RenderPipelineDesc {
                    label: "hiz_prepass_double_sided_pipeline_3d".to_owned(),
                    shader: prepass_shader,
                    vertex_entry: "vs_ssao_prepass".to_owned(),
                    fragment_entry: Some("fs_ssao_prepass".to_owned()),
                    bind_group_layouts: vec![prepass_frame_bgl, object_bgl],
                    vertex_buffers: vec![hiz_vtx_layout, instance_idx_layout],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: Some(DepthState {
                        format: TextureFormat::Depth24Plus,
                        depth_write: true,
                        depth_compare: CompareOp::LessEqual,
                        ..DepthState::default()
                    }),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                };
                let prepass_double_sided_pipeline = gpu.create_render_pipeline(&hiz_desc_ds)?;
                let prepass_double_sided_cw_pipeline = create_cw_pipeline(
                    gpu,
                    &RenderPipelineDesc {
                        label: "hiz_prepass_double_sided_cw_pipeline_3d".to_owned(),
                        ..hiz_desc_ds
                    },
                )?;

                let build_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "hiz_build_bgl_3d".to_owned(),
                    entries: vec![
                        BindGroupLayoutEntry {
                            binding: 0,
                            visibility: ShaderStages::COMPUTE,
                            kind: BindingKind::UniformBuffer,
                            array_count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 1,
                            visibility: ShaderStages::COMPUTE,
                            kind: BindingKind::Texture2d,
                            array_count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 2,
                            visibility: ShaderStages::COMPUTE,
                            kind: BindingKind::StorageBufferReadWrite,
                            array_count: None,
                        },
                    ],
                })?;
                let mut level_ubos_vec = Vec::with_capacity(7);
                let mut level_bgs_vec = Vec::with_capacity(7);
                for lvl in 0..7usize {
                    let u = if lvl == 0 {
                        HiZBuildUniform3d {
                            src_dim: HIZ_BASE_DIM,
                            dst_dim: HIZ_BASE_DIM,
                            src_offset: 0,
                            dst_offset: 0,
                            is_base_level: 1,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        }
                    } else {
                        HiZBuildUniform3d {
                            src_dim: HIZ_LEVEL_DIMS[lvl - 1],
                            dst_dim: HIZ_LEVEL_DIMS[lvl],
                            src_offset: HIZ_LEVEL_OFFSETS[lvl - 1],
                            dst_offset: HIZ_LEVEL_OFFSETS[lvl],
                            is_base_level: 0,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        }
                    };
                    let ubo = gpu.create_buffer_init(
                        format!("hiz_build_ubo_lvl{lvl}_3d"),
                        BufferUsage::UNIFORM,
                        bytemuck::bytes_of(&u),
                    )?;
                    let bg = gpu.create_bind_group(&BindGroupDesc {
                        label: format!("hiz_build_bg_lvl{lvl}_3d"),
                        layout: build_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Buffer {
                                    buffer: ubo,
                                    offset: 0,
                                    size: None,
                                },
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Texture(prepass_tex),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Buffer {
                                    buffer: hiz_pyramid_buf,
                                    offset: 0,
                                    size: None,
                                },
                            },
                        ],
                    })?;
                    level_ubos_vec.push(ubo);
                    level_bgs_vec.push(bg);
                }
                let level_ubos: [BufferHandle; 7] =
                    level_ubos_vec
                        .try_into()
                        .map_err(|_| GpuError::InvalidDescriptor {
                            field: "hiz_level_ubos",
                            detail: "expected 7 Hi-Z mip uniform buffers".to_owned(),
                        })?;
                let level_bgs: [BindGroupHandle; 7] =
                    level_bgs_vec
                        .try_into()
                        .map_err(|_| GpuError::InvalidDescriptor {
                            field: "hiz_level_bgs",
                            detail: "expected 7 Hi-Z mip bind groups".to_owned(),
                        })?;
                let build_shader = gpu.create_shader(&ShaderDesc {
                    label: "hiz_build_compute_3d".to_owned(),
                    wgsl: HIZ_BUILD_COMPUTE_WGSL.to_owned(),
                })?;
                let build_pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
                    label: "hiz_build_pipeline_3d".to_owned(),
                    shader: build_shader,
                    entry_point: "cs_hiz_build".to_owned(),
                    bind_group_layouts: vec![build_bgl],
                })?;
                Some(HiZBuildResources {
                    prepass_tex,
                    prepass_depth_tex,
                    prepass_frame_bgl,
                    prepass_frame_bg,
                    prepass_shader,
                    prepass_pipeline,
                    prepass_double_sided_pipeline,
                    prepass_cw_pipeline,
                    prepass_double_sided_cw_pipeline,
                    level_ubos,
                    build_bgl,
                    level_bgs,
                    build_shader,
                    build_pipeline,
                })
            } else {
                None
            };

            (
                Some(ComputeFrustumCullResources {
                    cull_uniform_buf,
                    cull_objects_buf,
                    indirect_draws_buf,
                    hiz_pyramid_buf,
                    cull_bgl,
                    cull_bg,
                    cull_shader,
                    cull_pipeline,
                }),
                hiz_build,
            )
        } else {
            (None, None)
        };

        // 8c. Camera-relative 3D debug line & gizmo pipelines (depth-tested + X-ray overlay)
        let debug_line_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "debug_line_bgl_3d".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let debug_line_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "debug_line_bg_3d".to_owned(),
            layout: debug_line_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: frame_uniform_buf,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        let debug_line_shader = gpu.create_shader(&ShaderDesc {
            label: "debug_lines_3d".to_owned(),
            wgsl: DEBUG_LINES_WGSL.to_owned(),
        })?;
        let debug_line_depth_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "debug_line_depth_pipeline_3d".to_owned(),
            shader: debug_line_shader,
            vertex_entry: "vs_debug_line".to_owned(),
            fragment_entry: Some("fs_debug_line".to_owned()),
            bind_group_layouts: vec![debug_line_bgl],
            vertex_buffers: vec![DebugLineVertex3d::layout()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::LineList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        })?;
        let debug_line_overlay_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "debug_line_overlay_pipeline_3d".to_owned(),
            shader: debug_line_shader,
            vertex_entry: "vs_debug_line".to_owned(),
            fragment_entry: Some("fs_debug_line".to_owned()),
            bind_group_layouts: vec![debug_line_bgl],
            vertex_buffers: vec![DebugLineVertex3d::layout()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::Always,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::LineList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        })?;
        let billboard_shader = gpu.create_shader(&ShaderDesc {
            label: "billboards_3d".to_owned(),
            wgsl: BILLBOARD_3D_WGSL.to_owned(),
        })?;
        let billboard_alpha_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "billboard_alpha_pipeline_3d".to_owned(),
            shader: billboard_shader,
            vertex_entry: "vs_billboard_3d".to_owned(),
            fragment_entry: Some("fs_billboard_3d".to_owned()),
            bind_group_layouts: vec![debug_line_bgl],
            vertex_buffers: vec![BillboardVertex3d::layout()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::PremultipliedAlpha,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        })?;
        let billboard_additive_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "billboard_additive_pipeline_3d".to_owned(),
            shader: billboard_shader,
            vertex_entry: "vs_billboard_3d".to_owned(),
            fragment_entry: Some("fs_billboard_3d".to_owned()),
            bind_group_layouts: vec![debug_line_bgl],
            vertex_buffers: vec![BillboardVertex3d::layout()],
            color_targets: vec![ColorTargetState {
                format: hdr_format,
                blend: BlendMode::Additive,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: active_msaa_samples,
        })?;

        // 9. Declared TonemapPass pipelines (HDR + optional bloom -> LDR offscreen + swapchain)
        let tonemap_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "tonemap_bgl_3d".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
            ],
        })?;
        let bloom_bound_tex = bloom.as_ref().map_or(black_fallback_tex, |b| b.ping_tex);
        let ssr_bound_tex = ssr.as_ref().map_or(black_fallback_tex, |s| s.color_tex);
        let tonemap_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "tonemap_bg_3d".to_owned(),
            layout: tonemap_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(hdr_color_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(linear_sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Buffer {
                        buffer: tonemap_uniform_buf,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(bloom_bound_tex),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Texture(ssr_bound_tex),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Texture(color_lut_tex),
                },
            ],
        })?;
        let tonemap_shader = gpu.create_shader(&ShaderDesc {
            label: "tonemap_3d".to_owned(),
            wgsl: TONEMAP_WGSL.to_owned(),
        })?;
        let tonemap_ldr_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "tonemap_ldr_pipeline_3d".to_owned(),
            shader: tonemap_shader,
            vertex_entry: "vs_tonemap".to_owned(),
            fragment_entry: Some("fs_tonemap".to_owned()),
            bind_group_layouts: vec![tonemap_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        let tonemap_present_pipeline = if let Some(surface_fmt) = config.present_format {
            let frag_entry = if surface_fmt.is_srgb() {
                "fs_tonemap_srgb_target"
            } else {
                "fs_tonemap"
            };
            Some(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "tonemap_present_pipeline_3d".to_owned(),
                shader: tonemap_shader,
                vertex_entry: "vs_tonemap".to_owned(),
                fragment_entry: Some(frag_entry.to_owned()),
                bind_group_layouts: vec![tonemap_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: surface_fmt,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?)
        } else {
            None
        };

        let oct_capture_tex = gpu.create_texture(&TextureDesc {
            label: "ibl_probe_oct_3d".to_owned(),
            width: PREFILTER_ENV_BASE_DIM,
            height: PREFILTER_ENV_BASE_DIM,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(oct_capture_tex, &default_env_map.mips[0])?;

        let stitch_ubo = gpu.create_buffer_init(
            "ibl_probe_stitch_ubo_3d",
            BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            bytemuck::bytes_of(&ProbeStitchUniform3d::default()),
        )?;
        let stitch_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "ibl_probe_stitch_bgl_3d".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
            ],
        })?;
        let stitch_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "ibl_probe_stitch_bg_3d".to_owned(),
            layout: stitch_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: stitch_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(hdr_color_tex),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(linear_sampler),
                },
            ],
        })?;
        let stitch_shader = gpu.create_shader(&ShaderDesc {
            label: "ibl_probe_stitch_shader_3d".to_owned(),
            wgsl: PROBE_FACE_TO_OCT_WGSL.to_owned(),
        })?;
        let stitch_pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "ibl_probe_stitch_pipe_3d".to_owned(),
            shader: stitch_shader,
            vertex_entry: "vs_stitch".to_owned(),
            fragment_entry: Some("fs_stitch".to_owned()),
            bind_group_layouts: vec![stitch_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        let mut mip_ubos_vec = Vec::with_capacity(4);
        for mip in 1..PREFILTER_ENV_MIP_LEVELS {
            let dst_dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
            let sample_count: u32 = match mip {
                1 => 32,
                2 => 48,
                _ => 64,
            };
            let roughness = f32::from(u8::try_from(mip).unwrap_or(1))
                / f32::from(u8::try_from(PREFILTER_ENV_MIP_LEVELS - 1).unwrap_or(4));
            let u = PrefilterIblUniform3d {
                dst_dim,
                row_stride_texels: PREFILTER_ENV_ROW_STRIDE_TEXELS,
                sample_count,
                mip_level: mip,
                roughness,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
            mip_ubos_vec.push(gpu.create_buffer_init(
                format!("ibl_prefilter_mip{mip}_ubo"),
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&u),
            )?);
        }
        let mip_ubos: [BufferHandle; 4] = mip_ubos_vec.try_into().expect("4 prefilter mip UBOs");

        let prefilter = if gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers
        {
            let staging_bytes =
                u64::from(PREFILTER_ENV_ROW_STRIDE_TEXELS) * u64::from(PREFILTER_ENV_BASE_DIM) * 4;
            let staging_buf = gpu.create_buffer(&engine_gpu::BufferDesc {
                label: "ibl_prefilter_staging_3d".to_owned(),
                size_bytes: staging_bytes,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            })?;
            let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ibl_prefilter_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadWrite,
                        array_count: None,
                    },
                ],
            })?;
            let mut mip_bgs_vec = Vec::with_capacity(4);
            for (i, &ubo) in mip_ubos.iter().enumerate() {
                mip_bgs_vec.push(gpu.create_bind_group(&BindGroupDesc {
                    label: format!("ibl_prefilter_mip{}_bg", i + 1),
                    layout: bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(oct_capture_tex),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Buffer {
                                buffer: staging_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
            }
            let mip_bgs: [BindGroupHandle; 4] =
                mip_bgs_vec.try_into().expect("4 compute prefilter BGs");
            let shader = gpu.create_shader(&ShaderDesc {
                label: "ibl_prefilter_compute_3d".to_owned(),
                wgsl: PREFILTER_ENV_COMPUTE_WGSL.to_owned(),
            })?;
            let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
                label: "ibl_prefilter_pipeline_3d".to_owned(),
                shader,
                entry_point: "cs_prefilter_env".to_owned(),
                bind_group_layouts: vec![bgl],
            })?;
            ProbePrefilterBackend::Compute {
                staging_buf,
                bgl,
                mip_bgs,
                shader,
                pipeline,
            }
        } else {
            let scratch_dim = (PREFILTER_ENV_BASE_DIM >> 1).max(16);
            let scratch_tex = gpu.create_texture(&TextureDesc {
                label: "ibl_prefilter_frag_scratch_3d".to_owned(),
                width: scratch_dim,
                height: scratch_dim,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;
            let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ibl_prefilter_frag_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?;
            let mut mip_bgs_vec = Vec::with_capacity(4);
            for (i, &ubo) in mip_ubos.iter().enumerate() {
                mip_bgs_vec.push(gpu.create_bind_group(&BindGroupDesc {
                    label: format!("ibl_prefilter_frag_mip{}_bg", i + 1),
                    layout: bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(oct_capture_tex),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(linear_sampler),
                        },
                    ],
                })?);
            }
            let mip_bgs: [BindGroupHandle; 4] =
                mip_bgs_vec.try_into().expect("4 fragment prefilter BGs");
            let shader = gpu.create_shader(&ShaderDesc {
                label: "ibl_prefilter_frag_3d".to_owned(),
                wgsl: PREFILTER_ENV_FRAG_WGSL.to_owned(),
            })?;
            let pipeline = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "ibl_prefilter_frag_pipe_3d".to_owned(),
                shader,
                vertex_entry: "vs_prefilter".to_owned(),
                fragment_entry: Some("fs_prefilter".to_owned()),
                bind_group_layouts: vec![bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            ProbePrefilterBackend::Fragment {
                scratch_tex,
                bgl,
                mip_bgs,
                shader,
                pipeline,
            }
        };
        let probe_capture = ProbeCaptureResources {
            oct_capture_tex,
            stitch_ubo,
            stitch_bgl,
            stitch_bg,
            stitch_shader,
            stitch_pipeline,
            mip_ubos,
            prefilter,
        };

        Ok(Self {
            config,
            registry,
            compiled_plan,
            use_compute_clusters,
            use_binding_array_materials,
            active_msaa_samples,
            used_hdr_float,
            hdr_encode_scale,
            hdr_decode_scale,
            shadow_tile_dim,
            shadow_depth_tex,
            spot_shadow_tile_dim,
            spot_shadow_depth_tex,
            point_shadow_tile_dim,
            point_shadow_depth_tex,
            hdr_msaa_tex,
            hdr_color_tex,
            scene_depth_tex,
            ldr_color_tex,
            black_fallback_tex,
            white_fallback_tex,
            color_lut_tex,
            env_prefilter_tex,
            brdf_lut_tex,
            shadow_sampler,
            linear_sampler,
            ibl_sampler,
            texture_table,
            material_bounded_bgl,
            material_sets,
            owned_textures,
            frame_uniform_buf,
            shadow_cascade_bufs,
            spot_shadow_table_buf,
            spot_shadow_slot_bufs,
            point_shadow_table_buf,
            point_shadow_face_bufs,
            light_table_buf,
            cluster_masks_buf,
            object_table_buf,
            skin_palette_buf,
            sky_uniform_buf,
            tonemap_uniform_buf,
            instance_ring,
            debug_line_ring,
            billboard_ring,
            shadow_bgl_frame,
            shadow_bgs,
            object_bgl,
            object_bg,
            shadow_shader,
            shadow_pipeline,
            shadow_double_sided_pipeline,
            shadow_cw_pipeline,
            spot_shadow_bgs,
            spot_shadow_shader,
            spot_shadow_pipeline,
            spot_shadow_double_sided_pipeline,
            spot_shadow_cw_pipeline,
            point_shadow_bgl,
            point_shadow_bgs,
            point_shadow_shader,
            point_shadow_pipeline,
            point_shadow_double_sided_pipeline,
            point_shadow_cw_pipeline,
            sky_bgl,
            sky_bg,
            sky_shader,
            sky_pipeline,
            forward_bgl_scene,
            forward_bg_scene,
            forward_shader,
            forward_pipeline,
            forward_double_sided_pipeline,
            forward_cw_pipeline,
            forward_double_sided_cw_pipeline,
            forward_transparent_pipeline,
            forward_transparent_double_sided_pipeline,
            forward_transparent_cw_pipeline,
            forward_transparent_double_sided_cw_pipeline,
            ssao,
            ssr,
            cel_outline,
            bloom,
            debug_line_bgl,
            debug_line_bg,
            debug_line_shader,
            debug_line_depth_pipeline,
            debug_line_overlay_pipeline,
            billboard_shader,
            billboard_alpha_pipeline,
            billboard_additive_pipeline,
            tonemap_bgl,
            tonemap_bg,
            tonemap_shader,
            tonemap_ldr_pipeline,
            tonemap_present_pipeline,
            tonemap_ext_pipelines: Vec::new(),
            compute_clusters,
            compute_frustum_cull,
            hiz_build,
            cutout_shadows: None,
            decals: None,
            water3d: None,
            volumetric: None,
            dof: None,
            fxaa: None,
            selection_id: None,
            depth_pin: None,
            foliage: None,
            debris3d: None,
            shared_depth_ldr: Vec::new(),
            shared_depth_cached: None,
            probe_capture,
            meshes: Vec::new(),
        })
    }

    /// Uploads a static 3D mesh and returns its [`MeshHandle3d`].
    pub fn upload_mesh(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        mesh: &MeshData3d,
    ) -> Result<MeshHandle3d, GpuError> {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "MeshData3d",
                detail: format!("mesh `{label}` must contain non-empty vertices and indices"),
            });
        }
        if !mesh.indices.len().is_multiple_of(3) {
            return Err(GpuError::InvalidDescriptor {
                field: "MeshData3d.indices",
                detail: format!(
                    "mesh `{label}` index count {} must be a multiple of 3 for TriangleList topology",
                    mesh.indices.len()
                ),
            });
        }
        let vertex_count =
            u32::try_from(mesh.vertices.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_mesh::vertex_count",
            })?;
        if let Some(&bad_idx) = mesh.indices.iter().find(|&&idx| idx >= vertex_count) {
            return Err(GpuError::InvalidDescriptor {
                field: "MeshData3d.indices",
                detail: format!(
                    "mesh `{label}` contains out-of-bounds vertex index {bad_idx} (vertex_count={vertex_count})"
                ),
            });
        }
        let index_count =
            u32::try_from(mesh.indices.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_mesh::index_count",
            })?;
        let slot = u32::try_from(self.meshes.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "upload_mesh::mesh_slot",
        })?;
        let vertex_buf = gpu.create_buffer_init(
            format!("{label}_vb"),
            BufferUsage::VERTEX | BufferUsage::COPY_DST,
            bytemuck::cast_slice(&mesh.vertices),
        )?;
        let index_buf = match gpu.create_buffer_init(
            format!("{label}_ib"),
            BufferUsage::INDEX,
            bytemuck::cast_slice(&mesh.indices),
        ) {
            Ok(ib) => ib,
            Err(err) => {
                let _ = gpu.destroy_buffer(vertex_buf);
                return Err(err);
            }
        };
        let (local_bound_center, local_bound_radius) = mesh.bounding_sphere();
        let skin_joint_mask = compute_vertices_skin_joint_mask_3d(&mesh.vertices);
        self.meshes.push(UploadedMesh3d {
            vertex_buf,
            index_buf,
            vertex_count,
            index_count,
            local_bound_center,
            local_bound_radius,
            skin_joint_mask,
        });
        Ok(MeshHandle3d(slot))
    }

    /// Streams updated vertex data (e.g. evaluated [`crate::MorphMesh3d`] blend-shape vertices)
    /// into an existing uploaded mesh buffer in-place with zero buffer reallocation.
    ///
    /// Automatically recomputes the mesh's local bounding sphere so GPU/CPU frustum culling stays
    /// exact as vertices deform, and updates the device-loss recovery shadow copy automatically.
    pub fn update_mesh_vertices(
        &mut self,
        gpu: &mut GpuDevice,
        handle: MeshHandle3d,
        vertices: &[Vertex3d],
    ) -> Result<(), GpuError> {
        let slot = usize::try_from(handle.0).unwrap_or(usize::MAX);
        let mesh = self
            .meshes
            .get_mut(slot)
            .ok_or_else(|| GpuError::InvalidDescriptor {
                field: "MeshHandle3d",
                detail: format!("unknown MeshHandle3d({})", handle.0),
            })?;
        let incoming = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
        if incoming != mesh.vertex_count {
            return Err(GpuError::InvalidDescriptor {
                field: "vertices.len()",
                detail: format!(
                    "update_mesh_vertices expected {} vertices for MeshHandle3d({}), got {}",
                    mesh.vertex_count, handle.0, incoming
                ),
            });
        }
        gpu.write_buffer(mesh.vertex_buf, 0, bytemuck::cast_slice(vertices))?;
        let (center, radius) = crate::geometry::compute_vertices_bounding_sphere_3d(vertices);
        mesh.local_bound_center = center;
        mesh.local_bound_radius = radius.max(0.05);
        mesh.skin_joint_mask = compute_vertices_skin_joint_mask_3d(vertices);
        Ok(())
    }

    /// Uploads a 3-map PBR texture bundle (Albedo + Tangent-Space Normal + ORM) into the
    /// renderer's [`TextureTable`] and returns its [`MaterialTexturesHandle3d`].
    ///
    /// Reuses the default `1×1` white texture slot (`0` extra [`TextureTable`] slots) for the
    /// emissive channel so untextured emissive factors continue to fit all 9 standard 3-map user
    /// sets inside the 32-slot table.
    pub fn upload_pbr_texture_set(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        set: &PbrTextureSet,
    ) -> Result<MaterialTexturesHandle3d, GpuError> {
        self.upload_pbr_texture_set_with_emissive(gpu, label, set, None)
    }

    /// Uploads a 3-map PBR texture bundle (Albedo + Tangent-Space Normal + ORM) plus an optional
    /// sRGB RGBA8 [`EmissiveTextureMap3d`] into the renderer's [`TextureTable`] across all 3
    /// lowerings (`NativeBindingArray`, `WebGpuBounded`, and `CompatBatched`).
    ///
    /// When `emissive` is `None`, reuses the default `1×1` white texture slot (`0` additional
    /// [`TextureTable`] slots allocated).
    pub fn upload_pbr_texture_set_with_emissive(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        set: &PbrTextureSet,
        emissive: Option<EmissiveTextureMap3d<'_>>,
    ) -> Result<MaterialTexturesHandle3d, GpuError> {
        let (_, expected_u64) =
            engine_gpu::checked_texture_byte_size(label, set.width, set.height, 4)?;
        let expected_len =
            usize::try_from(expected_u64).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_pbr_texture_set::byte_size",
            })?;
        for (map_name, bytes) in [
            ("albedo_rgba8", &set.albedo_rgba8),
            ("normal_rgba8", &set.normal_rgba8),
            ("orm_rgba8", &set.orm_rgba8),
        ] {
            if bytes.len() != expected_len {
                return Err(GpuError::InvalidDescriptor {
                    field: "PbrTextureSet",
                    detail: format!(
                        "`{label}`.{map_name} expected {expected_len} bytes for {}x{} RGBA8, got {}",
                        set.width,
                        set.height,
                        bytes.len()
                    ),
                });
            }
        }
        if let Some(em) = emissive {
            let (_, em_expected_u64) =
                engine_gpu::checked_texture_byte_size(label, em.width, em.height, 4)?;
            let em_expected_len =
                usize::try_from(em_expected_u64).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "upload_pbr_texture_set_with_emissive::emissive_byte_size",
                })?;
            if em.rgba8.len() != em_expected_len {
                return Err(GpuError::InvalidDescriptor {
                    field: "EmissiveTextureMap3d",
                    detail: format!(
                        "`{label}`.emissive_rgba8 expected {em_expected_len} bytes for {}x{} RGBA8, got {}",
                        em.width,
                        em.height,
                        em.rgba8.len()
                    ),
                });
            }
        }
        let slot =
            u32::try_from(self.material_sets.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_pbr_texture_set::slot",
            })?;
        let upload_rgba_map = |gpu: &mut GpuDevice,
                               w: u32,
                               h: u32,
                               suffix: &str,
                               bytes: &[u8],
                               filter: MipFilterMode|
         -> Result<TextureHandle, GpuError> {
            let use_mips = w > 1 || h > 1;
            let chain = if use_mips {
                generate_rgba8_mip_chain(w, h, bytes, filter)
            } else {
                vec![(w, h, bytes.to_vec())]
            };
            if chain.is_empty() {
                return Err(GpuError::InvalidDescriptor {
                    field: "PbrTextureSet",
                    detail: format!(
                        "`{label}_{suffix}` mip chain generation rejected {w}x{h} dimensions",
                    ),
                });
            }
            let mip_levels = u32::try_from(chain.len()).unwrap_or(1).max(1);
            let tex = gpu.create_texture(&TextureDesc {
                label: format!("{label}_{suffix}"),
                width: w,
                height: h,
                mip_levels,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            for (lvl, (_, _, mip_bytes)) in chain.iter().enumerate() {
                if let Err(err) =
                    gpu.write_texture_2d_mip(tex, u32::try_from(lvl).unwrap_or(0), mip_bytes)
                {
                    let _ = gpu.destroy_texture(tex);
                    return Err(err);
                }
            }
            Ok(tex)
        };
        let albedo_tex = upload_rgba_map(
            gpu,
            set.width,
            set.height,
            "albedo",
            &set.albedo_rgba8,
            MipFilterMode::SrgbColor,
        )?;
        let normal_tex = match upload_rgba_map(
            gpu,
            set.width,
            set.height,
            "normal",
            &set.normal_rgba8,
            MipFilterMode::TangentNormal,
        ) {
            Ok(t) => t,
            Err(err) => {
                let _ = gpu.destroy_texture(albedo_tex);
                return Err(err);
            }
        };
        let orm_tex = match upload_rgba_map(
            gpu,
            set.width,
            set.height,
            "orm",
            &set.orm_rgba8,
            MipFilterMode::LinearData,
        ) {
            Ok(t) => t,
            Err(err) => {
                let _ = gpu.destroy_texture(normal_tex);
                let _ = gpu.destroy_texture(albedo_tex);
                return Err(err);
            }
        };
        let emissive_tex = if let Some(em) = emissive {
            match upload_rgba_map(
                gpu,
                em.width,
                em.height,
                "emissive",
                em.rgba8,
                MipFilterMode::SrgbColor,
            ) {
                Ok(t) => Some(t),
                Err(err) => {
                    let _ = gpu.destroy_texture(orm_tex);
                    let _ = gpu.destroy_texture(normal_tex);
                    let _ = gpu.destroy_texture(albedo_tex);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let destroy_all_tex = |gpu: &mut GpuDevice| {
            if let Some(etex) = emissive_tex {
                let _ = gpu.destroy_texture(etex);
            }
            let _ = gpu.destroy_texture(orm_tex);
            let _ = gpu.destroy_texture(normal_tex);
            let _ = gpu.destroy_texture(albedo_tex);
        };

        let albedo_slot = match self.texture_table.insert(gpu, albedo_tex) {
            Ok(s) => s,
            Err(err) => {
                destroy_all_tex(gpu);
                return Err(err);
            }
        };
        let normal_slot = match self.texture_table.insert(gpu, normal_tex) {
            Ok(s) => s,
            Err(err) => {
                let _ = self.texture_table.remove(gpu, albedo_slot);
                destroy_all_tex(gpu);
                return Err(err);
            }
        };
        let orm_slot = match self.texture_table.insert(gpu, orm_tex) {
            Ok(s) => s,
            Err(err) => {
                let _ = self.texture_table.remove(gpu, normal_slot);
                let _ = self.texture_table.remove(gpu, albedo_slot);
                destroy_all_tex(gpu);
                return Err(err);
            }
        };
        let (emissive_slot, owns_emissive_slot) = if let Some(etex) = emissive_tex {
            match self.texture_table.insert(gpu, etex) {
                Ok(s) => (s, true),
                Err(err) => {
                    let _ = self.texture_table.remove(gpu, orm_slot);
                    let _ = self.texture_table.remove(gpu, normal_slot);
                    let _ = self.texture_table.remove(gpu, albedo_slot);
                    destroy_all_tex(gpu);
                    return Err(err);
                }
            }
        } else {
            (self.material_sets[0].albedo_slot, false)
        };

        let bounded_bg = if let Some(bgl) = self.material_bounded_bgl {
            match gpu.create_bind_group(&BindGroupDesc {
                label: format!("{label}_bounded_mat_bg"),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(albedo_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(normal_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(orm_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(self.texture_table.default_sampler()),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(emissive_slot),
                        ),
                    },
                ],
            }) {
                Ok(bg) => Some(bg),
                Err(err) => {
                    if owns_emissive_slot {
                        let _ = self.texture_table.remove(gpu, emissive_slot);
                    }
                    let _ = self.texture_table.remove(gpu, orm_slot);
                    let _ = self.texture_table.remove(gpu, normal_slot);
                    let _ = self.texture_table.remove(gpu, albedo_slot);
                    destroy_all_tex(gpu);
                    return Err(err);
                }
            }
        } else {
            None
        };

        self.owned_textures.push(albedo_tex);
        self.owned_textures.push(normal_tex);
        self.owned_textures.push(orm_tex);
        if let Some(etex) = emissive_tex {
            self.owned_textures.push(etex);
        }
        self.material_sets.push(MaterialTextureSetEntry {
            albedo_slot,
            normal_slot,
            orm_slot,
            emissive_slot,
            bounded_bg,
        });
        Ok(MaterialTexturesHandle3d(slot))
    }

    /// Uploads a standalone sRGB RGBA8 [`EmissiveTextureMap3d`] while reusing the default `1×1`
    /// white Albedo, flat Normal, and white ORM slots (consuming only `1` [`TextureTable`] slot).
    pub fn upload_emissive_texture_set(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        emissive: EmissiveTextureMap3d<'_>,
    ) -> Result<MaterialTexturesHandle3d, GpuError> {
        let (_, expected_u64) =
            engine_gpu::checked_texture_byte_size(label, emissive.width, emissive.height, 4)?;
        let expected_len =
            usize::try_from(expected_u64).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_emissive_texture_set::byte_size",
            })?;
        if emissive.rgba8.len() != expected_len {
            return Err(GpuError::InvalidDescriptor {
                field: "EmissiveTextureMap3d",
                detail: format!(
                    "`{label}`.emissive_rgba8 expected {expected_len} bytes for {}x{} RGBA8, got {}",
                    emissive.width,
                    emissive.height,
                    emissive.rgba8.len()
                ),
            });
        }
        let slot =
            u32::try_from(self.material_sets.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "upload_emissive_texture_set::slot",
            })?;
        let use_mips = emissive.width > 1 || emissive.height > 1;
        let chain = if use_mips {
            generate_rgba8_mip_chain(
                emissive.width,
                emissive.height,
                emissive.rgba8,
                MipFilterMode::SrgbColor,
            )
        } else {
            vec![(emissive.width, emissive.height, emissive.rgba8.to_vec())]
        };
        if chain.is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "EmissiveTextureMap3d",
                detail: format!(
                    "`{label}_emissive` mip chain generation rejected {}x{} dimensions",
                    emissive.width, emissive.height
                ),
            });
        }
        let mip_levels = u32::try_from(chain.len()).unwrap_or(1).max(1);
        let emissive_tex = gpu.create_texture(&TextureDesc {
            label: format!("{label}_emissive"),
            width: emissive.width,
            height: emissive.height,
            mip_levels,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        for (lvl, (_, _, mip_bytes)) in chain.iter().enumerate() {
            if let Err(err) =
                gpu.write_texture_2d_mip(emissive_tex, u32::try_from(lvl).unwrap_or(0), mip_bytes)
            {
                let _ = gpu.destroy_texture(emissive_tex);
                return Err(err);
            }
        }
        let emissive_slot = match self.texture_table.insert(gpu, emissive_tex) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_texture(emissive_tex);
                return Err(err);
            }
        };
        let def = &self.material_sets[0];
        let albedo_slot = def.albedo_slot;
        let normal_slot = def.normal_slot;
        let orm_slot = def.orm_slot;
        let bounded_bg = if let Some(bgl) = self.material_bounded_bgl {
            match gpu.create_bind_group(&BindGroupDesc {
                label: format!("{label}_emissive_only_bounded_mat_bg"),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(albedo_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(normal_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(orm_slot),
                        ),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(self.texture_table.default_sampler()),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Texture(
                            self.texture_table.texture_or_error(emissive_slot),
                        ),
                    },
                ],
            }) {
                Ok(bg) => Some(bg),
                Err(err) => {
                    let _ = self.texture_table.remove(gpu, emissive_slot);
                    let _ = gpu.destroy_texture(emissive_tex);
                    return Err(err);
                }
            }
        } else {
            None
        };
        self.owned_textures.push(emissive_tex);
        self.material_sets.push(MaterialTextureSetEntry {
            albedo_slot,
            normal_slot,
            orm_slot,
            emissive_slot,
            bounded_bg,
        });
        Ok(MaterialTexturesHandle3d(slot))
    }

    /// Uploads all embedded textures (Albedo/Normal/ORM + optional `emissiveTexture`, or
    /// standalone `emissiveTexture`) bound to `asset.primitives[prim_index]`.
    ///
    /// Returns `Ok(None)` if the primitive references no embedded textures.
    pub fn upload_glb_primitive_textures(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        asset: &GlbAsset3d,
        prim_index: usize,
    ) -> Result<Option<MaterialTexturesHandle3d>, GpuError> {
        let pbr = asset.build_pbr_texture_set(prim_index);
        let emi = asset
            .build_emissive_image(prim_index)
            .map(EmissiveTextureMap3d::from);
        match (pbr, emi) {
            (Some(set), em) => Ok(Some(
                self.upload_pbr_texture_set_with_emissive(gpu, label, &set, em)?,
            )),
            (None, Some(em)) => Ok(Some(self.upload_emissive_texture_set(gpu, label, em)?)),
            (None, None) => Ok(None),
        }
    }

    /// Returns the active render target dimensions `(width, height)` in physical pixels.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Resizes viewport-dependent render targets (HDR, MSAA, scene depth, bloom, and LDR)
    /// without reloading meshes, material textures, or pipelines, destroying old target handles cleanly.
    pub fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: if width == 0 {
                    "Renderer3d::resize.width"
                } else {
                    "Renderer3d::resize.height"
                },
                detail: format!("viewport dimensions must be non-zero, got {width}x{height}"),
            });
        }
        let max_dim = u64::from(gpu.capabilities().max_texture_dimension_2d.max(1));
        if u64::from(width) > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: "Renderer3d::resize.width".to_owned(),
                requested: u64::from(width),
                limit: max_dim,
            });
        }
        if u64::from(height) > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: "Renderer3d::resize.height".to_owned(),
                requested: u64::from(height),
                limit: max_dim,
            });
        }
        let new_w = width;
        let new_h = height;
        self.shared_depth_cached = None;
        if new_w == self.config.width && new_h == self.config.height {
            return Ok(());
        }

        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };

        // Stage ALL new viewport-dependent textures & bind groups through `ResourceInitRollback3d`
        // BEFORE mutating `self.*`, so any mid-resize allocation failure rolls back cleanly without
        // leaking handles or leaving `self` half-resized.
        let mut rb = ResourceInitRollback3d::default();
        let staged = (|| -> Result<_, GpuError> {
            let new_hdr_msaa = if self.active_msaa_samples > 1 {
                Some(rb.tex(gpu.create_texture(&TextureDesc {
                    label: "hdr_msaa_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    sample_count: self.active_msaa_samples,
                    format: hdr_format,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?))
            } else {
                None
            };
            let new_hdr_color = rb.tex(gpu.create_texture(&TextureDesc {
                label: "hdr_color_3d".to_owned(),
                width: new_w,
                height: new_h,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?);
            let new_scene_depth = rb.tex(gpu.create_texture(&TextureDesc {
                label: "scene_depth_3d".to_owned(),
                width: new_w,
                height: new_h,
                sample_count: self.active_msaa_samples,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let new_ldr_color = rb.tex(gpu.create_texture(&TextureDesc {
                label: "ldr_color_3d".to_owned(),
                width: new_w,
                height: new_h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?);

            let staged_bloom = if let Some(bloom) = &self.bloom {
                let bw = (new_w / 2).max(1);
                let bh = (new_h / 2).max(1);
                let new_ping = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "bloom_ping_3d".to_owned(),
                    width: bw,
                    height: bh,
                    format: hdr_format,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_pong = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "bloom_pong_3d".to_owned(),
                    width: bw,
                    height: bh,
                    format: hdr_format,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_extract_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "bloom_extract_bg_3d".to_owned(),
                    layout: bloom.pass_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_hdr_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: bloom.extract_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                let new_blur_h_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "bloom_blur_h_bg_3d".to_owned(),
                    layout: bloom.pass_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_ping),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: bloom.blur_h_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                let new_blur_v_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "bloom_blur_v_bg_3d".to_owned(),
                    layout: bloom.pass_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_pong),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: bloom.blur_v_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                Some((
                    bw,
                    bh,
                    new_ping,
                    new_pong,
                    new_extract_bg,
                    new_blur_h_bg,
                    new_blur_v_bg,
                ))
            } else {
                None
            };
            let bloom_bound_tex = staged_bloom
                .as_ref()
                .map_or(self.black_fallback_tex, |b| b.2);

            let staged_ssao = if let Some(ssao) = &self.ssao {
                let sw = (new_w / 2).max(1);
                let sh = (new_h / 2).max(1);
                let new_prepass = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssao_prepass_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_prepass_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssao_prepass_depth_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_ping = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssao_ping_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_pong = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssao_pong_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_occ_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "ssao_occlusion_bg_3d".to_owned(),
                    layout: ssao.quad_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_prepass),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(ssao.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: ssao.ssao_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                let new_blur_h_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "ssao_blur_h_bg_3d".to_owned(),
                    layout: ssao.quad_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_ping),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(ssao.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: ssao.blur_h_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                let new_blur_v_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "ssao_blur_v_bg_3d".to_owned(),
                    layout: ssao.quad_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_pong),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(ssao.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: ssao.blur_v_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                let new_forward_bg_scene = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "forward_scene_bg_3d".to_owned(),
                    layout: self.forward_bgl_scene,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: self.frame_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer {
                                buffer: self.light_table_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: self.cluster_masks_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(self.shadow_depth_tex),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Sampler(self.shadow_sampler),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: BindingResource::Texture(self.env_prefilter_tex),
                        },
                        BindGroupEntry {
                            binding: 6,
                            resource: BindingResource::Texture(self.brdf_lut_tex),
                        },
                        BindGroupEntry {
                            binding: 7,
                            resource: BindingResource::Sampler(self.ibl_sampler),
                        },
                        BindGroupEntry {
                            binding: 8,
                            resource: BindingResource::Texture(new_ping),
                        },
                        BindGroupEntry {
                            binding: 9,
                            resource: BindingResource::Buffer {
                                buffer: self.spot_shadow_table_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 10,
                            resource: BindingResource::Texture(self.spot_shadow_depth_tex),
                        },
                        BindGroupEntry {
                            binding: 11,
                            resource: BindingResource::Buffer {
                                buffer: self.point_shadow_table_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 12,
                            resource: BindingResource::Texture(self.point_shadow_depth_tex),
                        },
                    ],
                })?);
                Some((
                    sw,
                    sh,
                    new_prepass,
                    new_prepass_depth,
                    new_ping,
                    new_pong,
                    new_occ_bg,
                    new_blur_h_bg,
                    new_blur_v_bg,
                    new_forward_bg_scene,
                ))
            } else {
                None
            };

            let staged_ssr = if let Some(ssr) = &self.ssr {
                let sw = (new_w / 2).max(1);
                let sh = (new_h / 2).max(1);
                let new_gbuf_nd = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssr_gbuf_nd_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_gbuf_mat = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssr_gbuf_mat_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_gbuf_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssr_gbuf_depth_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_color = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "ssr_color_3d".to_owned(),
                    width: sw,
                    height: sh,
                    format: hdr_format,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_trace_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "ssr_trace_bg_3d".to_owned(),
                    layout: ssr.trace_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_hdr_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_gbuf_nd),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(new_gbuf_mat),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Sampler(ssr.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: BindingResource::Buffer {
                                buffer: ssr.ssr_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                Some((
                    sw,
                    sh,
                    new_gbuf_nd,
                    new_gbuf_mat,
                    new_gbuf_depth,
                    new_color,
                    new_trace_bg,
                ))
            } else {
                None
            };
            let ssr_bound_tex = staged_ssr.as_ref().map_or(self.black_fallback_tex, |s| s.5);

            let staged_decals = if let Some(decals) = &self.decals {
                let new_decal_prepass = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "decal_prepass_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_decal_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "decal_prepass_depth_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_decal_pass_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "decal_pass_bg_3d".to_owned(),
                    layout: decals.pass_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: self.frame_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_decal_prepass),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(decals.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Buffer {
                                buffer: decals.pass_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Buffer {
                                buffer: decals.table_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                Some((new_decal_prepass, new_decal_depth, new_decal_pass_bg))
            } else {
                None
            };

            let staged_water = if let Some(w3d) = &self.water3d {
                let new_water_prepass = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "water3d_prepass_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_water_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "water3d_prepass_depth_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let mut new_bgs_vec = Vec::with_capacity(8);
                for (slot, &ubo) in w3d.plane_ubos.iter().enumerate() {
                    new_bgs_vec.push(rb.bg(gpu.create_bind_group(&BindGroupDesc {
                        label: format!("water3d_plane{slot}_bg_3d"),
                        layout: w3d.water_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Buffer {
                                    buffer: self.frame_uniform_buf,
                                    offset: 0,
                                    size: None,
                                },
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Buffer {
                                    buffer: ubo,
                                    offset: 0,
                                    size: None,
                                },
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Texture(new_water_prepass),
                            },
                            BindGroupEntry {
                                binding: 3,
                                resource: BindingResource::Sampler(w3d.nearest_sampler),
                            },
                            BindGroupEntry {
                                binding: 4,
                                resource: BindingResource::Texture(self.env_prefilter_tex),
                            },
                            BindGroupEntry {
                                binding: 5,
                                resource: BindingResource::Sampler(self.ibl_sampler),
                            },
                        ],
                    })?));
                }
                let new_bgs: [BindGroupHandle; 8] =
                    new_bgs_vec
                        .try_into()
                        .map_err(|_| GpuError::InvalidDescriptor {
                            field: "water3d_plane_bgs",
                            detail: "expected 8 water plane bind groups".to_owned(),
                        })?;
                Some((new_water_prepass, new_water_depth, new_bgs))
            } else {
                None
            };

            let staged_vol = if let Some(vol) = &self.volumetric {
                let new_hw = (new_w / 2).max(1);
                let new_hh = (new_h / 2).max(1);
                let new_prepass = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "volumetric_prepass_3d".to_owned(),
                    width: new_hw,
                    height: new_hh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "volumetric_prepass_depth_3d".to_owned(),
                    width: new_hw,
                    height: new_hh,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_vol = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "volumetric_scatter_3d".to_owned(),
                    width: new_hw,
                    height: new_hh,
                    format: hdr_format,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_ray_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "volumetric_raymarch_bg_3d".to_owned(),
                    layout: vol.raymarch_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: self.frame_uniform_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer {
                                buffer: vol.raymarch_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(new_prepass),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(self.shadow_depth_tex),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Sampler(self.shadow_sampler),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: BindingResource::Sampler(vol.nearest_sampler),
                        },
                    ],
                })?);
                let new_comp_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "volumetric_composite_bg_3d".to_owned(),
                    layout: vol.composite_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: vol.composite_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_vol),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(new_prepass),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Sampler(vol.nearest_sampler),
                        },
                    ],
                })?);
                Some((
                    new_hw,
                    new_hh,
                    new_prepass,
                    new_depth,
                    new_vol,
                    new_ray_bg,
                    new_comp_bg,
                ))
            } else {
                None
            };

            let staged_dof = if let Some(dof) = &self.dof {
                let new_prepass = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "dof_prepass_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "dof_prepass_depth_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_snap = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "dof_hdr_snapshot_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: hdr_format,
                    usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "dof_bg_3d".to_owned(),
                    layout: dof.dof_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: dof.dof_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_snap),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(new_prepass),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Sampler(dof.nearest_sampler),
                        },
                    ],
                })?);
                Some((new_prepass, new_depth, new_snap, new_bg))
            } else {
                None
            };

            let staged_fxaa = if let Some(fxaa) = &self.fxaa {
                let new_snap = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "fxaa_ldr_snapshot_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "fxaa_bg_3d".to_owned(),
                    layout: fxaa.fxaa_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: fxaa.fxaa_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_snap),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                    ],
                })?);
                Some((new_snap, new_bg))
            } else {
                None
            };

            let staged_sel = if let Some(sel) = &self.selection_id {
                let new_id_tex = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "object_id_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT
                        | TextureUsage::SAMPLED
                        | TextureUsage::COPY_SRC,
                    ..TextureDesc::default()
                })?);
                let new_id_depth = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "object_id_depth_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?);
                let new_snap = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "selection_ldr_snapshot_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?);
                let new_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "selection_outline_bg_3d".to_owned(),
                    layout: sel.outline_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(new_snap),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(new_id_tex),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(sel.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Buffer {
                                buffer: sel.outline_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                })?);
                Some((new_id_tex, new_id_depth, new_snap, new_bg))
            } else {
                None
            };

            let staged_depth_pin = if self.depth_pin.is_some() {
                Some(rb.tex(gpu.create_texture(&TextureDesc {
                    label: "object_id_depth_rgba8_3d".to_owned(),
                    width: new_w,
                    height: new_h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                    ..TextureDesc::default()
                })?))
            } else {
                None
            };

            let new_probe_stitch_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "ibl_probe_stitch_bg_3d".to_owned(),
                layout: self.probe_capture.stitch_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: self.probe_capture.stitch_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(new_hdr_color),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(self.linear_sampler),
                    },
                ],
            })?);
            let new_tonemap_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "tonemap_bg_3d".to_owned(),
                layout: self.tonemap_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(new_hdr_color),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(self.linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: self.tonemap_uniform_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Texture(bloom_bound_tex),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Texture(ssr_bound_tex),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::Texture(self.color_lut_tex),
                    },
                ],
            })?);

            if let (Some(bloom), Some((bw, bh, _, _, _, _, _))) = (&self.bloom, &staged_bloom) {
                let bw_f = f32::from(u16::try_from(*bw).unwrap_or(160));
                let bh_f = f32::from(u16::try_from(*bh).unwrap_or(90));
                gpu.write_buffer(
                    bloom.blur_h_uniform_buf,
                    0,
                    bytemuck::bytes_of(&BloomUniform3d {
                        param0: 1.0,
                        param1: 0.0,
                        param2: 1.0 / bw_f,
                        param3: 1.0 / bh_f,
                    }),
                )?;
                gpu.write_buffer(
                    bloom.blur_v_uniform_buf,
                    0,
                    bytemuck::bytes_of(&BloomUniform3d {
                        param0: 0.0,
                        param1: 1.0,
                        param2: 1.0 / bw_f,
                        param3: 1.0 / bh_f,
                    }),
                )?;
            }
            if let (Some(ssao), Some((sw, sh, _, _, _, _, _, _, _, _))) = (&self.ssao, &staged_ssao)
            {
                let sw_f = f32::from(u16::try_from(*sw).unwrap_or(160));
                let sh_f = f32::from(u16::try_from(*sh).unwrap_or(90));
                gpu.write_buffer(
                    ssao.blur_h_uniform_buf,
                    0,
                    bytemuck::bytes_of(&SsaoBlurUniform3d {
                        dir_thresh: [1.0 / sw_f, 0.0, 0.006, 0.0],
                    }),
                )?;
                gpu.write_buffer(
                    ssao.blur_v_uniform_buf,
                    0,
                    bytemuck::bytes_of(&SsaoBlurUniform3d {
                        dir_thresh: [0.0, 1.0 / sh_f, 0.006, 0.0],
                    }),
                )?;
            }

            Ok((
                new_hdr_msaa,
                new_hdr_color,
                new_scene_depth,
                new_ldr_color,
                staged_bloom,
                staged_ssao,
                staged_ssr,
                staged_decals,
                staged_water,
                staged_vol,
                staged_dof,
                staged_fxaa,
                staged_sel,
                staged_depth_pin,
                new_probe_stitch_bg,
                new_tonemap_bg,
            ))
        })();

        let (
            new_hdr_msaa,
            new_hdr_color,
            new_scene_depth,
            new_ldr_color,
            staged_bloom,
            staged_ssao,
            staged_ssr,
            staged_decals,
            staged_water,
            staged_vol,
            staged_dof,
            staged_fxaa,
            staged_sel,
            staged_depth_pin,
            new_probe_stitch_bg,
            new_tonemap_bg,
        ) = match staged {
            Ok(ok) => ok,
            Err(e) => {
                rb.rollback(gpu);
                return Err(e);
            }
        };

        // Commit all staged replacements atomically and retire previous handles (using `let _ =`
        // so one pre-retired handle never aborts cleanup of sibling old resources).
        if let (
            Some(bloom),
            Some((bw, bh, new_ping, new_pong, new_extract_bg, new_blur_h_bg, new_blur_v_bg)),
        ) = (&mut self.bloom, staged_bloom)
        {
            let old_extract_bg = std::mem::replace(&mut bloom.extract_bg, new_extract_bg);
            let old_blur_h_bg = std::mem::replace(&mut bloom.blur_h_bg, new_blur_h_bg);
            let old_blur_v_bg = std::mem::replace(&mut bloom.blur_v_bg, new_blur_v_bg);
            let old_ping = std::mem::replace(&mut bloom.ping_tex, new_ping);
            let old_pong = std::mem::replace(&mut bloom.pong_tex, new_pong);
            bloom.width = bw;
            bloom.height = bh;
            let _ = gpu.destroy_bind_group(old_blur_v_bg);
            let _ = gpu.destroy_bind_group(old_blur_h_bg);
            let _ = gpu.destroy_bind_group(old_extract_bg);
            let _ = gpu.destroy_texture(old_pong);
            let _ = gpu.destroy_texture(old_ping);
        }
        if let (
            Some(ssao),
            Some((
                sw,
                sh,
                new_prepass,
                new_prepass_depth,
                new_ping,
                new_pong,
                new_occ_bg,
                new_blur_h_bg,
                new_blur_v_bg,
                new_forward_bg_scene,
            )),
        ) = (&mut self.ssao, staged_ssao)
        {
            let old_forward_bg =
                std::mem::replace(&mut self.forward_bg_scene, new_forward_bg_scene);
            let old_occ_bg = std::mem::replace(&mut ssao.occ_bg, new_occ_bg);
            let old_blur_h_bg = std::mem::replace(&mut ssao.blur_h_bg, new_blur_h_bg);
            let old_blur_v_bg = std::mem::replace(&mut ssao.blur_v_bg, new_blur_v_bg);
            let old_prepass = std::mem::replace(&mut ssao.prepass_tex, new_prepass);
            let old_prepass_depth =
                std::mem::replace(&mut ssao.prepass_depth_tex, new_prepass_depth);
            let old_ping = std::mem::replace(&mut ssao.ping_tex, new_ping);
            let old_pong = std::mem::replace(&mut ssao.pong_tex, new_pong);
            ssao.width = sw;
            ssao.height = sh;
            let _ = gpu.destroy_bind_group(old_forward_bg);
            let _ = gpu.destroy_bind_group(old_blur_v_bg);
            let _ = gpu.destroy_bind_group(old_blur_h_bg);
            let _ = gpu.destroy_bind_group(old_occ_bg);
            let _ = gpu.destroy_texture(old_pong);
            let _ = gpu.destroy_texture(old_ping);
            let _ = gpu.destroy_texture(old_prepass_depth);
            let _ = gpu.destroy_texture(old_prepass);
        }
        if let (
            Some(ssr),
            Some((sw, sh, new_gbuf_nd, new_gbuf_mat, new_gbuf_depth, new_color, new_trace_bg)),
        ) = (&mut self.ssr, staged_ssr)
        {
            let old_trace_bg = std::mem::replace(&mut ssr.trace_bg, new_trace_bg);
            let old_nd = std::mem::replace(&mut ssr.gbuf_nd_tex, new_gbuf_nd);
            let old_mat = std::mem::replace(&mut ssr.gbuf_mat_tex, new_gbuf_mat);
            let old_depth = std::mem::replace(&mut ssr.gbuf_depth_tex, new_gbuf_depth);
            let old_color = std::mem::replace(&mut ssr.color_tex, new_color);
            ssr.width = sw;
            ssr.height = sh;
            let _ = gpu.destroy_bind_group(old_trace_bg);
            let _ = gpu.destroy_texture(old_color);
            let _ = gpu.destroy_texture(old_depth);
            let _ = gpu.destroy_texture(old_mat);
            let _ = gpu.destroy_texture(old_nd);
        }
        if let (Some(decals), Some((new_decal_prepass, new_decal_depth, new_decal_pass_bg))) =
            (&mut self.decals, staged_decals)
        {
            let old_bg = std::mem::replace(&mut decals.pass_bg, new_decal_pass_bg);
            let old_pre = std::mem::replace(&mut decals.prepass_tex, new_decal_prepass);
            let old_dep = std::mem::replace(&mut decals.prepass_depth_tex, new_decal_depth);
            let _ = gpu.destroy_bind_group(old_bg);
            let _ = gpu.destroy_texture(old_dep);
            let _ = gpu.destroy_texture(old_pre);
        }
        if let (Some(w3d), Some((new_water_prepass, new_water_depth, new_bgs))) =
            (&mut self.water3d, staged_water)
        {
            let old_bgs = std::mem::replace(&mut w3d.plane_bgs, new_bgs);
            let old_pre = std::mem::replace(&mut w3d.prepass_tex, new_water_prepass);
            let old_dep = std::mem::replace(&mut w3d.prepass_depth_tex, new_water_depth);
            for bg in old_bgs {
                let _ = gpu.destroy_bind_group(bg);
            }
            let _ = gpu.destroy_texture(old_dep);
            let _ = gpu.destroy_texture(old_pre);
        }
        if let (
            Some(vol),
            Some((new_hw, new_hh, new_prepass, new_depth, new_vol, new_ray_bg, new_comp_bg)),
        ) = (&mut self.volumetric, staged_vol)
        {
            let old_ray_bg = std::mem::replace(&mut vol.raymarch_bg, new_ray_bg);
            let old_comp_bg = std::mem::replace(&mut vol.composite_bg, new_comp_bg);
            let old_pre = std::mem::replace(&mut vol.prepass_tex, new_prepass);
            let old_dep = std::mem::replace(&mut vol.prepass_depth_tex, new_depth);
            let old_vol = std::mem::replace(&mut vol.vol_tex, new_vol);
            vol.half_width = new_hw;
            vol.half_height = new_hh;
            let _ = gpu.destroy_bind_group(old_comp_bg);
            let _ = gpu.destroy_bind_group(old_ray_bg);
            let _ = gpu.destroy_texture(old_vol);
            let _ = gpu.destroy_texture(old_dep);
            let _ = gpu.destroy_texture(old_pre);
        }
        if let (Some(dof), Some((new_prepass, new_depth, new_snap, new_bg))) =
            (&mut self.dof, staged_dof)
        {
            let old_bg = std::mem::replace(&mut dof.dof_bg, new_bg);
            let old_snap = std::mem::replace(&mut dof.hdr_snapshot_tex, new_snap);
            let old_dep = std::mem::replace(&mut dof.prepass_depth_tex, new_depth);
            let old_pre = std::mem::replace(&mut dof.prepass_tex, new_prepass);
            let _ = gpu.destroy_bind_group(old_bg);
            let _ = gpu.destroy_texture(old_snap);
            let _ = gpu.destroy_texture(old_dep);
            let _ = gpu.destroy_texture(old_pre);
        }
        if let (Some(fxaa), Some((new_snap, new_bg))) = (&mut self.fxaa, staged_fxaa) {
            let old_bg = std::mem::replace(&mut fxaa.fxaa_bg, new_bg);
            let old_snap = std::mem::replace(&mut fxaa.ldr_snapshot_tex, new_snap);
            let _ = gpu.destroy_bind_group(old_bg);
            let _ = gpu.destroy_texture(old_snap);
        }
        if let (Some(sel), Some((new_id_tex, new_id_depth, new_snap, new_bg))) =
            (&mut self.selection_id, staged_sel)
        {
            let old_bg = std::mem::replace(&mut sel.outline_bg, new_bg);
            let old_snap = std::mem::replace(&mut sel.ldr_snapshot_tex, new_snap);
            let old_dep = std::mem::replace(&mut sel.object_id_depth_tex, new_id_depth);
            let old_id = std::mem::replace(&mut sel.object_id_tex, new_id_tex);
            let _ = gpu.destroy_bind_group(old_bg);
            let _ = gpu.destroy_texture(old_snap);
            let _ = gpu.destroy_texture(old_dep);
            let _ = gpu.destroy_texture(old_id);
        }
        if let (Some(dp), Some(new_dp_tex)) = (&mut self.depth_pin, staged_depth_pin) {
            let old_dp_tex = std::mem::replace(&mut dp.depth_rgba8_tex, new_dp_tex);
            let _ = gpu.destroy_texture(old_dp_tex);
        }

        let old_probe_stitch_bg =
            std::mem::replace(&mut self.probe_capture.stitch_bg, new_probe_stitch_bg);
        let old_tonemap_bg = std::mem::replace(&mut self.tonemap_bg, new_tonemap_bg);
        let old_hdr_msaa = std::mem::replace(&mut self.hdr_msaa_tex, new_hdr_msaa);
        let old_hdr_color = std::mem::replace(&mut self.hdr_color_tex, new_hdr_color);
        let old_scene_depth = std::mem::replace(&mut self.scene_depth_tex, new_scene_depth);
        let old_ldr_color = std::mem::replace(&mut self.ldr_color_tex, new_ldr_color);
        self.config.width = new_w;
        self.config.height = new_h;

        let _ = gpu.destroy_bind_group(old_probe_stitch_bg);
        let _ = gpu.destroy_bind_group(old_tonemap_bg);
        let _ = gpu.destroy_texture(old_ldr_color);
        let _ = gpu.destroy_texture(old_scene_depth);
        let _ = gpu.destroy_texture(old_hdr_color);
        if let Some(msaa) = old_hdr_msaa {
            let _ = gpu.destroy_texture(msaa);
        }
        Ok(())
    }

    /// Returns the active [`ResourceTableMode`] used for material textures.
    #[must_use]
    pub fn resource_table_mode(&self) -> ResourceTableMode {
        self.texture_table.mode()
    }

    /// Returns the active MSAA sample count used by the HDR Forward+ pass (`1` or `4`).
    #[must_use]
    pub const fn active_msaa_samples(&self) -> u32 {
        self.active_msaa_samples
    }

    /// Returns the registered [`RenderFeatureRegistry`].
    #[must_use]
    pub fn feature_registry(&self) -> &RenderFeatureRegistry {
        &self.registry
    }

    /// Returns the validated [`CompiledFeaturePlan`] built for the active device capabilities.
    #[must_use]
    pub fn compiled_feature_plan(&self) -> &CompiledFeaturePlan {
        &self.compiled_plan
    }

    /// Returns whether GPU `@compute` froxel culling is active.
    #[must_use]
    pub const fn uses_compute_clusters(&self) -> bool {
        self.use_compute_clusters
    }

    /// Returns the tonemapped LDR offscreen output texture (`Rgba8Unorm`).
    #[must_use]
    pub const fn ldr_output_texture(&self) -> TextureHandle {
        self.ldr_color_tex
    }

    /// Returns the active internal 3D viewport dimensions `[width, height]` in pixels.
    #[must_use]
    pub const fn viewport_size_px(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    /// Returns the GPU Object/Instance-ID buffer (`Rgba8Unorm`, `COPY_SRC`) once lazily allocated
    /// by either [`Self::render_object_id_buffer`] or an active [`SelectionOutline3dSettings`] frame.
    #[must_use]
    pub fn object_id_texture(&self) -> Option<TextureHandle> {
        self.selection_id.as_ref().map(|s| s.object_id_tex)
    }

    /// Returns the lazy 24-bit fixed-point depth `Rgba8Unorm` pin buffer (`COPY_SRC`) once allocated
    /// by [`Self::render_object_id_and_depth_buffers`] or [`Self::sample_pin_at_pixel`].
    #[must_use]
    pub fn depth_pin_texture(&self) -> Option<TextureHandle> {
        self.depth_pin.as_ref().map(|d| d.depth_rgba8_tex)
    }

    /// Uploads a packed `16×16×16` [`ColorLut3d`] (`256×16` `Rgba8Unorm` strip) into the live
    /// `TonemapPass` color-grading LUT texture in place (automatically retained for device-loss
    /// recovery with zero bind-group rebuilds).
    ///
    /// To blend the LUT onto rendered frames, set `scene.post_fx.lut_intensity` in `(0.0, 1.0]`.
    pub fn set_color_lut(&mut self, gpu: &mut GpuDevice, lut: &ColorLut3d) -> Result<(), GpuError> {
        gpu.write_texture_2d(self.color_lut_tex, lut.strip_rgba8())
    }

    /// Resets the live `TonemapPass` 3D color-grading LUT back to [`ColorLut3d::identity`].
    pub fn clear_color_lut(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let id = ColorLut3d::identity();
        self.set_color_lut(gpu, &id)
    }

    /// Uploads a new 5-mip octahedral [`PrefilteredEnvMap3d`] into the Split-Sum Specular IBL
    /// texture in place (all mip levels `0..5` updated via `write_texture_2d_mip`, automatically
    /// retained for device-loss recovery with zero bind-group rebuilds).
    pub fn set_environment_ibl(
        &mut self,
        gpu: &mut GpuDevice,
        env_map: &PrefilteredEnvMap3d,
    ) -> Result<(), GpuError> {
        if env_map.width != PREFILTER_ENV_BASE_DIM
            || env_map.height != PREFILTER_ENV_BASE_DIM
            || u32::try_from(env_map.mips.len()).unwrap_or(0) != PREFILTER_ENV_MIP_LEVELS
        {
            return Err(GpuError::InvalidDescriptor {
                field: "PrefilteredEnvMap3d",
                detail: format!(
                    "expected {PREFILTER_ENV_BASE_DIM}x{PREFILTER_ENV_BASE_DIM} with {PREFILTER_ENV_MIP_LEVELS} mips, got {}x{} with {} mips",
                    env_map.width,
                    env_map.height,
                    env_map.mips.len()
                ),
            });
        }
        for (mip_idx, mip_bytes) in env_map.mips.iter().enumerate() {
            let mip_u32 = u32::try_from(mip_idx).unwrap_or(0);
            gpu.write_texture_2d_mip(self.env_prefilter_tex, mip_u32, mip_bytes)?;
        }
        Ok(())
    }

    /// Prefilters a `64×64` octahedral `Rgba8Unorm` Reinhard-HDR base environment mip `0` into all
    /// 5 GGX roughness mip levels directly into the live specular IBL texture.
    ///
    /// - On `Tier1WebGpuCore+` (Vulkan / Browser WebGPU): dispatches [`PREFILTER_ENV_COMPUTE_WGSL`]
    ///   for mips `1..5` and copies each mip straight into `env_prefilter_tex` via
    ///   `FrameEncoder::copy_buffer_to_texture_mip` in ONE GPU submission with zero CPU readback.
    /// - On `Tier0WebGl2Compat` (GL / Browser WebGL2): runs the matching CPU fallback
    ///   [`PrefilteredEnvMap3d::from_octahedral_mip0`] and uploads all 5 mips via
    ///   [`Self::set_environment_ibl`].
    pub fn prefilter_environment_from_base_mip0(
        &mut self,
        gpu: &mut GpuDevice,
        base_mip0_rgba8: &[u8],
    ) -> Result<PrefilterIblReport3d, GpuError> {
        let expected_len = usize::try_from(PREFILTER_ENV_BASE_DIM)
            .unwrap_or(64)
            .saturating_mul(usize::try_from(PREFILTER_ENV_BASE_DIM).unwrap_or(64))
            .saturating_mul(4);
        if base_mip0_rgba8.len() != expected_len {
            return Err(GpuError::InvalidDescriptor {
                field: "base_mip0_rgba8",
                detail: format!(
                    "expected {expected_len} RGBA8 bytes ({PREFILTER_ENV_BASE_DIM}x{PREFILTER_ENV_BASE_DIM}), got {}",
                    base_mip0_rgba8.len()
                ),
            });
        }
        if let ProbePrefilterBackend::Compute {
            staging_buf,
            mip_bgs,
            pipeline,
            ..
        } = &self.probe_capture.prefilter
        {
            gpu.write_texture_2d(self.probe_capture.oct_capture_tex, base_mip0_rgba8)?;
            gpu.write_texture_2d_mip(self.env_prefilter_tex, 0, base_mip0_rgba8)?;
            let mut enc = gpu.create_encoder("ibl_prefilter_3d");
            let bytes_per_row = PREFILTER_ENV_ROW_STRIDE_TEXELS * 4;
            for mip in 1..PREFILTER_ENV_MIP_LEVELS {
                let dst_dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
                let wg = dst_dim.div_ceil(8).max(1);
                let idx = usize::try_from(mip - 1).unwrap_or(0);
                let bg = mip_bgs[idx];
                let pipe = *pipeline;
                enc.compute_pass(gpu, "ibl_prefilter_mip", |cpass| {
                    cpass.set_pipeline(pipe)?;
                    cpass.set_bind_group(0, bg)?;
                    cpass.dispatch(wg, wg, 1)
                })?;
                enc.copy_buffer_to_texture_mip(
                    gpu,
                    *staging_buf,
                    0,
                    bytes_per_row,
                    self.env_prefilter_tex,
                    mip,
                )?;
            }
            gpu.try_submit(enc)?;
            Ok(PrefilterIblReport3d {
                used_gpu_compute: true,
                mips_generated: PREFILTER_ENV_MIP_LEVELS,
            })
        } else {
            let env_map =
                PrefilteredEnvMap3d::from_octahedral_mip0(base_mip0_rgba8).map_err(|detail| {
                    GpuError::InvalidDescriptor {
                        field: "base_mip0_rgba8",
                        detail: detail.to_owned(),
                    }
                })?;
            self.set_environment_ibl(gpu, &env_map)?;
            Ok(PrefilterIblReport3d {
                used_gpu_compute: false,
                mips_generated: PREFILTER_ENV_MIP_LEVELS,
            })
        }
    }

    /// Captures a live 360° 3D environment reflection probe at `config.origin_world` (camera-relative
    /// `f64` safe at `+100 km`), stitches all 6 rendered HDR cube faces into the `64×64` octahedral
    /// probe texture, and prefilters all 5 GGX specular roughness mips directly on GPU across EVERY
    /// backend (zero CPU readback — `@compute` on `Tier1+`, GLSL ES 3.00 fragment pass on `Tier0`).
    pub fn capture_environment_probe(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        config: &ProbeCapture3dConfig,
    ) -> Result<ProbeCaptureReport3d, GpuError> {
        let mut probe_scene = scene.clone();
        probe_scene.projection = ProjectionMode3d::Perspective;
        probe_scene.debug_view = DebugView3d::Lit;
        probe_scene.ssr_intensity = 0.0;
        probe_scene.bloom_intensity = 0.0;
        probe_scene.post_fx = PostFx3dSettings::default();
        probe_scene.dof.enabled = false;
        probe_scene.fxaa.enabled = false;
        probe_scene.selection = SelectionOutline3dSettings::default();
        probe_scene.debug_lines.clear();
        if !config.skip_item_indices.is_empty() {
            let mut skip = config.skip_item_indices.clone();
            skip.sort_unstable();
            skip.dedup();
            for idx in skip.into_iter().rev() {
                if idx < probe_scene.items.len() {
                    probe_scene.items.remove(idx);
                    if idx < probe_scene.item_transforms.len() {
                        probe_scene.item_transforms.remove(idx);
                    }
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let aspect = (self.config.width.max(1) as f32) / (self.config.height.max(1) as f32);
        let (face_cams, uv_scale) =
            cube_face_cameras_3d(config.origin_world, aspect, config.near, config.far);

        for (face_idx, &face_cam) in face_cams.iter().enumerate() {
            probe_scene.camera = face_cam;
            self.render_frame(gpu, &probe_scene, None)?;

            let (right, up, forward) = face_cam.basis_vectors();
            #[allow(clippy::cast_precision_loss)]
            let face_f = face_idx as f32;
            let stitch_u = ProbeStitchUniform3d {
                right_face: [right.x, right.y, right.z, face_f],
                up_pad: [up.x, up.y, up.z, 0.0],
                forward_pad: [forward.x, forward.y, forward.z, 0.0],
                uv_scale_decode: [uv_scale[0], uv_scale[1], self.hdr_decode_scale, 0.0],
            };
            gpu.write_buffer(
                self.probe_capture.stitch_ubo,
                0,
                bytemuck::bytes_of(&stitch_u),
            )?;

            let oct_tex = self.probe_capture.oct_capture_tex;
            let stitch_pipe = self.probe_capture.stitch_pipeline;
            let stitch_bg = self.probe_capture.stitch_bg;
            let color_att = if face_idx == 0 {
                ColorAttachment::clear_texture(oct_tex, ClearColor::BLACK)
            } else {
                ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(oct_tex),
                    resolve_target: None,
                    load: engine_gpu::LoadOp::Load,
                    store: engine_gpu::StoreOp::Store,
                }
            };
            let mut enc = gpu.create_encoder("ibl_probe_stitch_face");
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "ibl_probe_stitch_pass".to_owned(),
                    color_attachments: vec![color_att],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(stitch_pipe)?;
                    pass.set_bind_group(0, stitch_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
            gpu.try_submit(enc)?;
        }

        // Prefilter all 5 GGX roughness mips directly on GPU from `oct_capture_tex`!
        let mut enc = gpu.create_encoder("ibl_probe_prefilter_all");
        enc.copy_texture_to_texture_mip(
            gpu,
            self.probe_capture.oct_capture_tex,
            0,
            self.env_prefilter_tex,
            0,
            PREFILTER_ENV_BASE_DIM,
            PREFILTER_ENV_BASE_DIM,
        )?;
        let used_gpu_compute_prefilter = match &self.probe_capture.prefilter {
            ProbePrefilterBackend::Compute {
                staging_buf,
                mip_bgs,
                pipeline,
                ..
            } => {
                let bytes_per_row = PREFILTER_ENV_ROW_STRIDE_TEXELS * 4;
                for mip in 1..PREFILTER_ENV_MIP_LEVELS {
                    let dst_dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
                    let wg = dst_dim.div_ceil(8).max(1);
                    let idx = usize::try_from(mip - 1).unwrap_or(0);
                    let bg = mip_bgs[idx];
                    let pipe = *pipeline;
                    enc.compute_pass(gpu, "ibl_probe_prefilter_mip", |cpass| {
                        cpass.set_pipeline(pipe)?;
                        cpass.set_bind_group(0, bg)?;
                        cpass.dispatch(wg, wg, 1)
                    })?;
                    enc.copy_buffer_to_texture_mip(
                        gpu,
                        *staging_buf,
                        0,
                        bytes_per_row,
                        self.env_prefilter_tex,
                        mip,
                    )?;
                }
                true
            }
            ProbePrefilterBackend::Fragment {
                scratch_tex,
                mip_bgs,
                pipeline,
                ..
            } => {
                for mip in 1..PREFILTER_ENV_MIP_LEVELS {
                    let dst_dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
                    #[allow(clippy::cast_precision_loss)]
                    let dim_f = dst_dim as f32;
                    let idx = usize::try_from(mip - 1).unwrap_or(0);
                    let bg = mip_bgs[idx];
                    let pipe = *pipeline;
                    enc.render_pass(
                        gpu,
                        None,
                        &RenderPassDesc {
                            label: "ibl_probe_prefilter_frag_mip".to_owned(),
                            color_attachments: vec![ColorAttachment::clear_texture(
                                *scratch_tex,
                                ClearColor::BLACK,
                            )],
                            depth_attachment: None,
                        },
                        |pass| {
                            pass.set_viewport(0.0, 0.0, dim_f, dim_f, 0.0, 1.0);
                            pass.set_scissor_rect(0, 0, dst_dim, dst_dim);
                            pass.set_pipeline(pipe)?;
                            pass.set_bind_group(0, bg)?;
                            pass.draw(0..3, 0..1);
                            Ok(())
                        },
                    )?;
                    enc.copy_texture_to_texture_mip(
                        gpu,
                        *scratch_tex,
                        0,
                        self.env_prefilter_tex,
                        mip,
                        dst_dim,
                        dst_dim,
                    )?;
                }
                false
            }
        };
        gpu.try_submit(enc)?;

        Ok(ProbeCaptureReport3d {
            faces_rendered: 6,
            used_gpu_compute_prefilter,
            mips_generated: PREFILTER_ENV_MIP_LEVELS,
        })
    }

    /// Returns the `64×64` octahedral RGBA8 texture populated by [`Self::capture_environment_probe`].
    #[must_use]
    pub const fn captured_probe_octahedral_texture(&self) -> TextureHandle {
        self.probe_capture.oct_capture_tex
    }

    /// Reads back the `64×64` captured octahedral probe on native targets and projects it into an
    /// Order-2 Spherical Harmonics [`ShIrradianceL2`] diffuse GI bounce probe.
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_captured_probe_sh(&self, gpu: &GpuDevice) -> Result<ShIrradianceL2, GpuError> {
        let oct_rgba8 = gpu.readback_rgba8(self.probe_capture.oct_capture_tex)?;
        ShIrradianceL2::from_octahedral_mip0(&oct_rgba8).map_err(|detail| {
            GpuError::InvalidDescriptor {
                field: "probe_oct_rgba8",
                detail: detail.to_owned(),
            }
        })
    }

    /// Returns the GPU cluster mask buffer handle (readable on native `Tier1+` for bit-exact tests).
    #[must_use]
    pub const fn cluster_masks_buffer(&self) -> BufferHandle {
        self.cluster_masks_buf
    }

    /// Returns the GPU indirect draw buffer written by `@compute` frustum culling (`Some` on `Tier1+`,
    /// `None` on `Tier0` or when `force_cpu_culling` is enabled).
    #[must_use]
    pub fn indirect_draws_buffer(&self) -> Option<BufferHandle> {
        self.compute_frustum_cull
            .as_ref()
            .map(|c| c.indirect_draws_buf)
    }

    /// Returns the GPU 7-level `64x64` Hi-Z max-depth pyramid storage buffer (`5,461` `f32`s)
    /// when GPU Hi-Z occlusion culling is enabled on `Tier1+`.
    #[must_use]
    pub fn hiz_pyramid_buffer(&self) -> Option<BufferHandle> {
        self.compute_frustum_cull
            .as_ref()
            .filter(|_| self.hiz_build.is_some())
            .map(|c| c.hiz_pyramid_buf)
    }

    /// Returns the `64x64` `Rgba8Unorm` packed linear-depth Hi-Z prepass texture when GPU Hi-Z
    /// occlusion culling is enabled on `Tier1+` (for parity readback tests).
    #[must_use]
    pub fn hiz_prepass_texture(&self) -> Option<TextureHandle> {
        self.hiz_build.as_ref().map(|h| h.prepass_tex)
    }

    fn ensure_decal_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.decals.is_some() {
            return Ok(());
        }
        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let width = self.config.width;
        let height = self.config.height;
        let frame_ubo = self.frame_uniform_buf;
        let obj_bgl = self.object_bgl;
        let white_tex = self.white_fallback_tex;
        let lin_samp = self.linear_sampler;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<DecalResources, GpuError> {
            let prepass_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "decal_prepass_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_depth_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "decal_prepass_depth_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let prepass_frame_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "decal_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?);
            let prepass_frame_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "decal_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?);
            let prepass_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "decal_prepass_3d".to_owned(),
                wgsl: SSAO_PREPASS_WGSL.to_owned(),
            })?);
            let prepass_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let decal_desc_back = RenderPipelineDesc {
                label: "decal_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout.clone(), inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = rb.pipe(gpu.create_render_pipeline(&decal_desc_back)?);
            let prepass_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "decal_prepass_cw_pipeline_3d".to_owned(),
                    ..decal_desc_back
                },
            )?);
            let decal_desc_ds = RenderPipelineDesc {
                label: "decal_prepass_double_sided_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout, inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline =
                rb.pipe(gpu.create_render_pipeline(&decal_desc_ds)?);
            let prepass_double_sided_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "decal_prepass_double_sided_cw_pipeline_3d".to_owned(),
                    ..decal_desc_ds
                },
            )?);

            let nearest_sampler = rb.samp(gpu.create_sampler(&SamplerDesc {
                label: "decal_nearest_sampler_3d".to_owned(),
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?);
            let (cube_verts, cube_indices) = decal_unit_cube_geometry();
            let cube_vtx_buf = rb.buf(gpu.create_buffer_init(
                "decal_cube_vtx_3d",
                BufferUsage::VERTEX,
                bytemuck::cast_slice(&cube_verts),
            )?);
            let cube_idx_buf = rb.buf(gpu.create_buffer_init(
                "decal_cube_idx_3d",
                BufferUsage::INDEX,
                bytemuck::cast_slice(&cube_indices),
            )?);
            let decal_ids: [u32; 64] = std::array::from_fn(|i| u32::try_from(i).unwrap_or(0));
            let decal_idx_buf = rb.buf(gpu.create_buffer_init(
                "decal_instance_ids_3d",
                BufferUsage::VERTEX,
                bytemuck::cast_slice(&decal_ids),
            )?);
            let pass_ubo = rb.buf(gpu.create_buffer_init(
                "decal_pass_ubo_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&DecalPassUniform3d::default()),
            )?);
            let table_ubo = rb.buf(gpu.create_buffer_init(
                "decal_table_ubo_3d",
                BufferUsage::UNIFORM,
                bytemuck::bytes_of(&DecalTable3d::default()),
            )?);
            let pass_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "decal_pass_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?);
            let pass_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "decal_pass_bg_3d".to_owned(),
                layout: pass_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: frame_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(prepass_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer {
                            buffer: pass_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Buffer {
                            buffer: table_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?);
            let albedo_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "decal_albedo_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let default_albedo_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "decal_albedo_default_bg_3d".to_owned(),
                layout: albedo_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(white_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(lin_samp),
                    },
                ],
            })?);
            let decal_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "decal_project_3d".to_owned(),
                wgsl: DECAL_3D_WGSL.to_owned(),
            })?);
            let decal_vtx_layout = VertexBufferLayout {
                array_stride: 12,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                }],
            };
            let decal_inst_layout = VertexBufferLayout {
                array_stride: 4,
                step_mode: VertexStepMode::Instance,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: VertexFormat::Uint32,
                }],
            };
            let alpha_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "decal_alpha_pipeline_3d".to_owned(),
                shader: decal_shader,
                vertex_entry: "vs_decal".to_owned(),
                fragment_entry: Some("fs_decal_alpha".to_owned()),
                bind_group_layouts: vec![pass_bgl, albedo_bgl],
                vertex_buffers: vec![decal_vtx_layout.clone(), decal_inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Front,
                sample_count: 1,
            })?);
            let additive_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "decal_additive_pipeline_3d".to_owned(),
                shader: decal_shader,
                vertex_entry: "vs_decal".to_owned(),
                fragment_entry: Some("fs_decal_additive".to_owned()),
                bind_group_layouts: vec![pass_bgl, albedo_bgl],
                vertex_buffers: vec![decal_vtx_layout, decal_inst_layout],
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Additive,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Front,
                sample_count: 1,
            })?);
            Ok(DecalResources {
                prepass_tex,
                prepass_depth_tex,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                nearest_sampler,
                cube_vtx_buf,
                cube_idx_buf,
                decal_idx_buf,
                pass_ubo,
                table_ubo,
                pass_bgl,
                pass_bg,
                albedo_bgl,
                default_albedo_bg,
                material_albedo_bgs: Vec::new(),
                decal_shader,
                alpha_pipeline,
                additive_pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.decals = Some(res);
                Ok(())
            }
            Err(e) => {
                rb.rollback(gpu);
                Err(e)
            }
        }
    }

    fn ensure_water3d_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.water3d.is_some() {
            return Ok(());
        }
        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let width = self.config.width;
        let height = self.config.height;
        let frame_ubo = self.frame_uniform_buf;
        let obj_bgl = self.object_bgl;
        let env_prefilter = self.env_prefilter_tex;
        let ibl_samp = self.ibl_sampler;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Water3dResources, GpuError> {
            let prepass_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "water3d_prepass_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_depth_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "water3d_prepass_depth_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let prepass_frame_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "water3d_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?);
            let prepass_frame_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "water3d_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?);
            let prepass_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "water3d_prepass_3d".to_owned(),
                wgsl: SSAO_PREPASS_WGSL.to_owned(),
            })?);
            let prepass_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let water_desc_back = RenderPipelineDesc {
                label: "water3d_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout.clone(), inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = rb.pipe(gpu.create_render_pipeline(&water_desc_back)?);
            let prepass_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "water3d_prepass_cw_pipeline_3d".to_owned(),
                    ..water_desc_back
                },
            )?);
            let water_desc_ds = RenderPipelineDesc {
                label: "water3d_prepass_double_sided_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout, inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    ..DepthState::default()
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline =
                rb.pipe(gpu.create_render_pipeline(&water_desc_ds)?);
            let prepass_double_sided_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "water3d_prepass_double_sided_cw_pipeline_3d".to_owned(),
                    ..water_desc_ds
                },
            )?);

            let nearest_sampler = rb.samp(gpu.create_sampler(&SamplerDesc {
                label: "water3d_nearest_sampler_3d".to_owned(),
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?);

            let (grid_verts, grid_indices) = generate_water_grid_3d(WATER_3D_GRID_SEGMENTS);
            let grid_vtx_buf = rb.buf(gpu.create_buffer_init(
                "water3d_grid_vtx_3d",
                BufferUsage::VERTEX,
                bytemuck::cast_slice(&grid_verts),
            )?);
            let grid_idx_buf = rb.buf(gpu.create_buffer_init(
                "water3d_grid_idx_3d",
                BufferUsage::INDEX,
                bytemuck::cast_slice(&grid_indices),
            )?);
            let grid_idx_count = u32::try_from(grid_indices.len()).unwrap_or(0);

            let water_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "water3d_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let mut ubos_vec = Vec::with_capacity(8);
            let mut bgs_vec = Vec::with_capacity(8);
            for slot in 0..8usize {
                let ubo = rb.buf(gpu.create_buffer_init(
                    format!("water3d_plane{slot}_ubo_3d"),
                    BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                    bytemuck::bytes_of(&Water3dUniform::default()),
                )?);
                let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: format!("water3d_plane{slot}_bg_3d"),
                    layout: water_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: frame_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer {
                                buffer: ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(prepass_tex),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Sampler(nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Texture(env_prefilter),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: BindingResource::Sampler(ibl_samp),
                        },
                    ],
                })?);
                ubos_vec.push(ubo);
                bgs_vec.push(bg);
            }
            let plane_ubos: [BufferHandle; 8] =
                ubos_vec
                    .try_into()
                    .map_err(|_| GpuError::InvalidDescriptor {
                        field: "water3d_plane_ubos",
                        detail: "expected 8 water UBO handles".to_owned(),
                    })?;
            let plane_bgs: [BindGroupHandle; 8] =
                bgs_vec
                    .try_into()
                    .map_err(|_| GpuError::InvalidDescriptor {
                        field: "water3d_plane_bgs",
                        detail: "expected 8 water BG handles".to_owned(),
                    })?;

            let water_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "water3d_wgsl".to_owned(),
                wgsl: WATER_3D_WGSL.to_owned(),
            })?);
            let water_vtx_layout = VertexBufferLayout {
                array_stride: 8,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x2,
                }],
            };
            let water_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "water3d_pipeline_3d".to_owned(),
                shader: water_shader,
                vertex_entry: "vs_water".to_owned(),
                fragment_entry: Some("fs_water".to_owned()),
                bind_group_layouts: vec![water_bgl],
                vertex_buffers: vec![water_vtx_layout],
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);

            Ok(Water3dResources {
                prepass_tex,
                prepass_depth_tex,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                nearest_sampler,
                grid_vtx_buf,
                grid_idx_buf,
                grid_idx_count,
                plane_ubos,
                water_bgl,
                plane_bgs,
                water_shader,
                water_pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.water3d = Some(res);
                Ok(())
            }
            Err(e) => {
                rb.rollback(gpu);
                Err(e)
            }
        }
    }

    fn ensure_volumetric_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.volumetric.is_some() {
            return Ok(());
        }
        let half_width = (self.config.width / 2).max(1);
        let half_height = (self.config.height / 2).max(1);
        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let frame_ubo = self.frame_uniform_buf;
        let obj_bgl = self.object_bgl;
        let shadow_depth = self.shadow_depth_tex;
        let shadow_samp = self.shadow_sampler;
        let lin_samp = self.linear_sampler;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Volumetric3dResources, GpuError> {
            let prepass_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "volumetric_prepass_3d".to_owned(),
                width: half_width,
                height: half_height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_depth_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "volumetric_prepass_depth_3d".to_owned(),
                width: half_width,
                height: half_height,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let vol_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "volumetric_scatter_3d".to_owned(),
                width: half_width,
                height: half_height,
                format: hdr_format,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_frame_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "volumetric_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?);
            let prepass_frame_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "volumetric_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?);
            let prepass_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "volumetric_prepass_3d".to_owned(),
                wgsl: SSAO_PREPASS_WGSL.to_owned(),
            })?);
            let prepass_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let vol_desc_back = RenderPipelineDesc {
                label: "volumetric_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout.clone(), inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = rb.pipe(gpu.create_render_pipeline(&vol_desc_back)?);
            let prepass_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "volumetric_prepass_cw_pipeline_3d".to_owned(),
                    ..vol_desc_back
                },
            )?);
            let vol_desc_ds = RenderPipelineDesc {
                label: "volumetric_prepass_ds_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_ssao_prepass".to_owned(),
                fragment_entry: Some("fs_ssao_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl],
                vertex_buffers: vec![prepass_vtx_layout, inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline = rb.pipe(gpu.create_render_pipeline(&vol_desc_ds)?);
            let prepass_double_sided_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "volumetric_prepass_ds_cw_pipeline_3d".to_owned(),
                    ..vol_desc_ds
                },
            )?);
            let nearest_sampler = rb.samp(gpu.create_sampler(&SamplerDesc {
                label: "volumetric_nearest_sampler_3d".to_owned(),
                mag_filter: FilterMode::Nearest,
                min_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                compare: None,
                ..SamplerDesc::default()
            })?);
            let raymarch_ubo = rb.buf(gpu.create_buffer_init(
                "volumetric_raymarch_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&VolumetricRaymarchUniform3d::default()),
            )?);
            let raymarch_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "volumetric_raymarch_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::DepthTexture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::ComparisonSampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let raymarch_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "volumetric_raymarch_bg_3d".to_owned(),
                layout: raymarch_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: frame_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: raymarch_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(prepass_tex),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Texture(shadow_depth),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(shadow_samp),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                ],
            })?);
            let raymarch_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "volumetric_raymarch_3d".to_owned(),
                wgsl: VOLUMETRIC_RAYMARCH_3D_WGSL.to_owned(),
            })?);
            let raymarch_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "volumetric_raymarch_pipeline_3d".to_owned(),
                shader: raymarch_shader,
                vertex_entry: "vs_vol_raymarch".to_owned(),
                fragment_entry: Some("fs_vol_raymarch".to_owned()),
                bind_group_layouts: vec![raymarch_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);
            let composite_ubo = rb.buf(gpu.create_buffer_init(
                "volumetric_composite_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&VolumetricCompositeUniform3d::default()),
            )?);
            let composite_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "volumetric_composite_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let composite_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "volumetric_composite_bg_3d".to_owned(),
                layout: composite_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: composite_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(vol_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(prepass_tex),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(lin_samp),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                ],
            })?);
            let composite_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "volumetric_composite_3d".to_owned(),
                wgsl: VOLUMETRIC_COMPOSITE_3D_WGSL.to_owned(),
            })?);
            let composite_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "volumetric_composite_pipeline_3d".to_owned(),
                shader: composite_shader,
                vertex_entry: "vs_vol_composite".to_owned(),
                fragment_entry: Some("fs_vol_composite".to_owned()),
                bind_group_layouts: vec![composite_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Additive,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);

            Ok(Volumetric3dResources {
                half_width,
                half_height,
                prepass_tex,
                prepass_depth_tex,
                vol_tex,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                nearest_sampler,
                raymarch_ubo,
                raymarch_bgl,
                raymarch_bg,
                raymarch_shader,
                raymarch_pipeline,
                composite_ubo,
                composite_bgl,
                composite_bg,
                composite_shader,
                composite_pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.volumetric = Some(res);
                Ok(())
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    fn ensure_dof_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.dof.is_some() {
            return Ok(());
        }
        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let (w, h) = (self.config.width, self.config.height);
        let frame_ubo = self.frame_uniform_buf;
        let obj_bgl = self.object_bgl;
        let lin_samp = self.linear_sampler;
        let use_ba = self.use_binding_array_materials;
        let mat_bgl = if use_ba {
            self.texture_table.bind_group_layout()
        } else {
            self.material_bounded_bgl
                .expect("bounded material bgl present when not binding-array")
        };
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Dof3dResources, GpuError> {
            let prepass_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "dof_prepass_3d".to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_depth_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "dof_prepass_depth_3d".to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let hdr_snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "dof_hdr_snapshot_3d".to_owned(),
                width: w,
                height: h,
                format: hdr_format,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let prepass_frame_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "dof_prepass_frame_bgl_3d".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?);
            let prepass_frame_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "dof_prepass_frame_bg_3d".to_owned(),
                layout: prepass_frame_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: frame_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?);
            let dof_prepass_wgsl = if use_ba {
                DOF_PREPASS_BINDING_ARRAY_3D_WGSL
            } else {
                DOF_PREPASS_3D_WGSL
            };
            let prepass_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "dof_prepass_3d".to_owned(),
                wgsl: dof_prepass_wgsl.to_owned(),
            })?);
            let prepass_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 24,
                        shader_location: 2,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let dof_desc_back = RenderPipelineDesc {
                label: "dof_prepass_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_dof_prepass".to_owned(),
                fragment_entry: Some("fs_dof_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl, mat_bgl],
                vertex_buffers: vec![prepass_vtx_layout.clone(), inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let prepass_pipeline = rb.pipe(gpu.create_render_pipeline(&dof_desc_back)?);
            let prepass_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "dof_prepass_cw_pipeline_3d".to_owned(),
                    ..dof_desc_back
                },
            )?);
            let dof_desc_ds = RenderPipelineDesc {
                label: "dof_prepass_ds_pipeline_3d".to_owned(),
                shader: prepass_shader,
                vertex_entry: "vs_dof_prepass".to_owned(),
                fragment_entry: Some("fs_dof_prepass".to_owned()),
                bind_group_layouts: vec![prepass_frame_bgl, obj_bgl, mat_bgl],
                vertex_buffers: vec![prepass_vtx_layout, inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            };
            let prepass_double_sided_pipeline = rb.pipe(gpu.create_render_pipeline(&dof_desc_ds)?);
            let prepass_double_sided_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "dof_prepass_ds_cw_pipeline_3d".to_owned(),
                    ..dof_desc_ds
                },
            )?);
            let nearest_sampler = rb.samp(gpu.create_sampler(&SamplerDesc {
                label: "dof_nearest_sampler_3d".to_owned(),
                mag_filter: FilterMode::Nearest,
                min_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?);
            let dof_ubo = rb.buf(gpu.create_buffer_init(
                "dof_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&DofUniform3d::default()),
            )?);
            let dof_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "dof_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let dof_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "dof_bg_3d".to_owned(),
                layout: dof_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: dof_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(hdr_snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(prepass_tex),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(lin_samp),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                ],
            })?);
            let dof_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "dof_bokeh_3d".to_owned(),
                wgsl: DOF_BOKEH_3D_WGSL.to_owned(),
            })?);
            let dof_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "dof_bokeh_pipeline_3d".to_owned(),
                shader: dof_shader,
                vertex_entry: "vs_dof".to_owned(),
                fragment_entry: Some("fs_dof".to_owned()),
                bind_group_layouts: vec![dof_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);

            Ok(Dof3dResources {
                prepass_tex,
                prepass_depth_tex,
                hdr_snapshot_tex,
                prepass_frame_bgl,
                prepass_frame_bg,
                prepass_shader,
                prepass_pipeline,
                prepass_double_sided_pipeline,
                prepass_cw_pipeline,
                prepass_double_sided_cw_pipeline,
                nearest_sampler,
                dof_ubo,
                dof_bgl,
                dof_bg,
                dof_shader,
                dof_pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.dof = Some(res);
                Ok(())
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    fn ensure_fxaa_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.fxaa.is_some() {
            return Ok(());
        }
        let (w, h) = (self.config.width, self.config.height);
        let lin_samp = self.linear_sampler;
        let present_format = self.config.present_format;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Fxaa3dResources, GpuError> {
            let ldr_snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "fxaa_ldr_snapshot_3d".to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let fxaa_ubo = rb.buf(gpu.create_buffer_init(
                "fxaa_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&FxaaUniform3d::default()),
            )?);
            let fxaa_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "fxaa_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?);
            let fxaa_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "fxaa_bg_3d".to_owned(),
                layout: fxaa_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: fxaa_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(ldr_snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(lin_samp),
                    },
                ],
            })?);
            let fxaa_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "fxaa_3d".to_owned(),
                wgsl: FXAA_3D_WGSL.to_owned(),
            })?);
            let fxaa_ldr_pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "fxaa_ldr_pipeline_3d".to_owned(),
                shader: fxaa_shader,
                vertex_entry: "vs_fxaa".to_owned(),
                fragment_entry: Some("fs_fxaa".to_owned()),
                bind_group_layouts: vec![fxaa_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);
            let fxaa_present_pipeline = if let Some(surface_fmt) = present_format {
                let frag_entry = if surface_fmt.is_srgb() {
                    "fs_fxaa_srgb_target"
                } else {
                    "fs_fxaa"
                };
                Some(rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "fxaa_present_pipeline_3d".to_owned(),
                    shader: fxaa_shader,
                    vertex_entry: "vs_fxaa".to_owned(),
                    fragment_entry: Some(frag_entry.to_owned()),
                    bind_group_layouts: vec![fxaa_bgl],
                    vertex_buffers: Vec::new(),
                    color_targets: vec![ColorTargetState {
                        format: surface_fmt,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })?))
            } else {
                None
            };

            Ok(Fxaa3dResources {
                ldr_snapshot_tex,
                fxaa_ubo,
                fxaa_bgl,
                fxaa_bg,
                fxaa_shader,
                fxaa_ldr_pipeline,
                fxaa_present_pipeline,
                fxaa_ext_pipelines: Vec::new(),
            })
        })();
        match built {
            Ok(res) => {
                self.fxaa = Some(res);
                Ok(())
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    fn ensure_selection_id_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.selection_id.is_some() {
            return Ok(());
        }
        let width = self.config.width;
        let height = self.config.height;
        let frame_ubo = self.frame_uniform_buf;
        let obj_bgl = self.object_bgl;
        let present_fmt = self.config.present_format;
        let use_ba = self.use_binding_array_materials;
        let mat_bgl = if use_ba {
            self.texture_table.bind_group_layout()
        } else {
            self.material_bounded_bgl
                .expect("bounded material bgl present when not binding-array")
        };
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<SelectionId3dResources, GpuError> {
            let object_id_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "object_id_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?);
            let object_id_depth_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "object_id_depth_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
            let ldr_snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "selection_ldr_snapshot_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
            let nearest_sampler = rb.samp(gpu.create_sampler(&SamplerDesc {
                label: "selection_nearest_sampler_3d".to_owned(),
                mag_filter: FilterMode::Nearest,
                min_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?);
            let id_pass_ubo = rb.buf(gpu.create_buffer_init(
                "object_id_pass_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&ObjectIdPassUniform3d::default()),
            )?);
            let outline_ubo = rb.buf(gpu.create_buffer_init(
                "selection_outline_ubo_3d",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&SelectionOutlineUniform3d::default()),
            )?);
            let id_pass_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "object_id_pass_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?);
            let id_pass_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "object_id_pass_bg_3d".to_owned(),
                layout: id_pass_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: frame_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: id_pass_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?);
            let id_wgsl = if use_ba {
                OBJECT_ID_BINDING_ARRAY_3D_WGSL
            } else {
                OBJECT_ID_3D_WGSL
            };
            let id_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "object_id_3d".to_owned(),
                wgsl: id_wgsl.to_owned(),
            })?);
            let id_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 4,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 24,
                        shader_location: 12,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let id_inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 4,
                        shader_location: 1,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 8,
                        shader_location: 2,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let id_desc_back = RenderPipelineDesc {
                label: "object_id_pipeline_3d".to_owned(),
                shader: id_shader,
                vertex_entry: "vs_object_id".to_owned(),
                fragment_entry: Some("fs_object_id".to_owned()),
                bind_group_layouts: vec![id_pass_bgl, obj_bgl, mat_bgl],
                vertex_buffers: vec![id_vtx_layout.clone(), id_inst_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let id_pipeline = rb.pipe(gpu.create_render_pipeline(&id_desc_back)?);
            let id_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "object_id_cw_pipeline_3d".to_owned(),
                    ..id_desc_back
                },
            )?);
            let id_double_sided_pipeline =
                rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "object_id_ds_pipeline_3d".to_owned(),
                    shader: id_shader,
                    vertex_entry: "vs_object_id".to_owned(),
                    fragment_entry: Some("fs_object_id".to_owned()),
                    bind_group_layouts: vec![id_pass_bgl, obj_bgl, mat_bgl],
                    vertex_buffers: vec![id_vtx_layout, id_inst_layout],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: Some(DepthState {
                        format: TextureFormat::Depth24Plus,
                        depth_write: true,
                        depth_compare: CompareOp::LessEqual,
                        bias: DepthBias::default(),
                    }),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })?);
            let outline_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "selection_outline_bgl_3d".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?);
            let outline_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "selection_outline_bg_3d".to_owned(),
                layout: outline_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(ldr_snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(object_id_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(nearest_sampler),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer {
                            buffer: outline_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?);
            let outline_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "selection_outline_3d".to_owned(),
                wgsl: SELECTION_OUTLINE_3D_WGSL.to_owned(),
            })?);
            let outline_ldr_pipeline =
                rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "selection_outline_ldr_pipeline_3d".to_owned(),
                    shader: outline_shader,
                    vertex_entry: "vs_selection_outline".to_owned(),
                    fragment_entry: Some("fs_selection_outline".to_owned()),
                    bind_group_layouts: vec![outline_bgl],
                    vertex_buffers: Vec::new(),
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })?);
            let outline_present_pipeline = if let Some(surface_fmt) = present_fmt {
                let frag_entry = if surface_fmt.is_srgb() {
                    "fs_selection_outline_srgb_target"
                } else {
                    "fs_selection_outline"
                };
                Some(rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "selection_outline_present_pipeline_3d".to_owned(),
                    shader: outline_shader,
                    vertex_entry: "vs_selection_outline".to_owned(),
                    fragment_entry: Some(frag_entry.to_owned()),
                    bind_group_layouts: vec![outline_bgl],
                    vertex_buffers: Vec::new(),
                    color_targets: vec![ColorTargetState {
                        format: surface_fmt,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })?))
            } else {
                None
            };
            Ok(SelectionId3dResources {
                object_id_tex,
                object_id_depth_tex,
                ldr_snapshot_tex,
                nearest_sampler,
                id_pass_ubo,
                outline_ubo,
                id_pass_bgl,
                id_pass_bg,
                id_shader,
                id_pipeline,
                id_double_sided_pipeline,
                id_cw_pipeline,
                outline_bgl,
                outline_bg,
                outline_shader,
                outline_ldr_pipeline,
                outline_present_pipeline,
                outline_ext_pipelines: Vec::new(),
            })
        })();
        match built {
            Ok(res) => {
                self.selection_id = Some(res);
                Ok(())
            }
            Err(e) => {
                rb.rollback(gpu);
                Err(e)
            }
        }
    }

    fn ensure_depth_pin_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.ensure_selection_id_resources(gpu)?;
        if self.depth_pin.is_some() {
            return Ok(());
        }
        let width = self.config.width;
        let height = self.config.height;
        let obj_bgl = self.object_bgl;
        let mat_bgl = if self.use_binding_array_materials {
            self.texture_table.bind_group_layout()
        } else {
            self.material_bounded_bgl
                .expect("bounded material bgl present when not binding-array")
        };
        let (id_shader, id_pass_bgl) = {
            let sel = self
                .selection_id
                .as_ref()
                .expect("selection_id ensured above");
            (sel.id_shader, sel.id_pass_bgl)
        };
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<DepthPin3dResources, GpuError> {
            let depth_rgba8_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "object_id_depth_rgba8_3d".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?);
            let id_vtx_layout = VertexBufferLayout {
                array_stride: 56,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 12,
                        shader_location: 4,
                        format: VertexFormat::Float32x3,
                    },
                    VertexAttribute {
                        offset: 24,
                        shader_location: 12,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 5,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 52,
                        shader_location: 6,
                        format: VertexFormat::Unorm8x4,
                    },
                ],
            };
            let id_inst_layout = VertexBufferLayout {
                array_stride: INSTANCE_GPU_3D_STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 4,
                        shader_location: 1,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 8,
                        shader_location: 2,
                        format: VertexFormat::Uint32,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 7,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 8,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 9,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 10,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 11,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let mrt_targets = vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
            ];
            let pin_desc_back = RenderPipelineDesc {
                label: "object_id_depth_pin_pipeline_3d".to_owned(),
                shader: id_shader,
                vertex_entry: "vs_object_id".to_owned(),
                fragment_entry: Some("fs_object_id_and_depth".to_owned()),
                bind_group_layouts: vec![id_pass_bgl, obj_bgl, mat_bgl],
                vertex_buffers: vec![id_vtx_layout.clone(), id_inst_layout.clone()],
                color_targets: mrt_targets.clone(),
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let pin_pipeline = rb.pipe(gpu.create_render_pipeline(&pin_desc_back)?);
            let pin_cw_pipeline = rb.pipe(create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: "object_id_depth_pin_cw_pipeline_3d".to_owned(),
                    ..pin_desc_back
                },
            )?);
            let pin_double_sided_pipeline =
                rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "object_id_depth_pin_ds_pipeline_3d".to_owned(),
                    shader: id_shader,
                    vertex_entry: "vs_object_id".to_owned(),
                    fragment_entry: Some("fs_object_id_and_depth".to_owned()),
                    bind_group_layouts: vec![id_pass_bgl, obj_bgl, mat_bgl],
                    vertex_buffers: vec![id_vtx_layout, id_inst_layout],
                    color_targets: mrt_targets,
                    depth: Some(DepthState {
                        format: TextureFormat::Depth24Plus,
                        depth_write: true,
                        depth_compare: CompareOp::LessEqual,
                        bias: DepthBias::default(),
                    }),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })?);
            Ok(DepthPin3dResources {
                depth_rgba8_tex,
                pin_pipeline,
                pin_double_sided_pipeline,
                pin_cw_pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.depth_pin = Some(res);
                Ok(())
            }
            Err(e) => {
                rb.rollback(gpu);
                Err(e)
            }
        }
    }

    /// Renders ONLY the lightweight GPU Object/Instance-ID pass (`OBJECT_ID_3D_WGSL`) for `scene`
    /// into `object_id_tex` (`Rgba8Unorm`, `COPY_SRC`) and returns its handle.
    ///
    /// Honors GPU skeletal skinning, dynamic morph targets, hardware instancing (preserving exact
    /// pre-cull `batch_index` and `instance_index` even after frustum culling), `double_sided`,
    /// and camera-relative `f64` precision across WebGPU, Vulkan, GL, and WebGL2.
    pub fn render_object_id_buffer(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
    ) -> Result<TextureHandle, GpuError> {
        Ok(self
            .render_object_id_buffer_internal(gpu, scene, None, false, None)?
            .0)
    }

    /// Renders the lightweight GPU Object/Instance-ID pass (`OBJECT_ID_3D_WGSL`) for `scene`
    /// together with optional instanced 3D destruction debris (`pool`, `materials`, `chunks`,
    /// `budget`) into `object_id_tex` (`Rgba8Unorm`, `COPY_SRC`) and returns its handle.
    ///
    /// When `!budget.enabled`, `chunks.is_empty()`, or `materials.is_empty()`, allocates zero
    /// debris GPU buffers (`has_debris_gpu_resources() == false`) and issues zero debris draws.
    /// Admitted debris chunks encode `R = 192..=207` and `(G | (B << 8)) = admitted_index`,
    /// decoding via [`crate::decode_object_id_rgba8`] into [`GpuObjectPick3d::Debris`] and
    /// resolving via [`DebrisBatchPool3d::resolve_gpu_pick`] directly to `Option<PieceKey>`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_object_id_buffer_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
    ) -> Result<TextureHandle, GpuError> {
        Ok(self
            .render_object_id_buffer_internal(
                gpu,
                scene,
                Some((pool, materials, chunks, budget)),
                false,
                None,
            )?
            .0)
    }

    /// Renders both the GPU Object/Instance-ID buffer (`@location(0)`) and the 24-bit fixed-point
    /// WebGPU `[0.0, 1.0]` NDC depth buffer (`@location(1)`, `Rgba8Unorm`, `COPY_SRC`) in a single
    /// MRT pass (`fs_object_id_and_depth`, native and `wasm32`).
    pub fn render_object_id_and_depth_buffers(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
    ) -> Result<(TextureHandle, TextureHandle), GpuError> {
        self.render_object_id_and_depth_scissored(gpu, scene, None, None)
    }

    /// Renders both the GPU Object/Instance/Debris-ID buffer (`@location(0)`) and the 24-bit
    /// fixed-point WebGPU `[0.0, 1.0]` NDC depth buffer (`@location(1)`) in a single MRT pass
    /// including optional 3D destruction debris (native and `wasm32`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_object_id_and_depth_buffers_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
    ) -> Result<(TextureHandle, TextureHandle), GpuError> {
        self.render_object_id_and_depth_scissored(
            gpu,
            scene,
            Some((pool, materials, chunks, budget)),
            None,
        )
    }

    pub(crate) fn render_object_id_and_depth_scissored(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
        scissor_px: Option<[u32; 2]>,
    ) -> Result<(TextureHandle, TextureHandle), GpuError> {
        let (id_tex, depth_opt) =
            self.render_object_id_buffer_internal(gpu, scene, debris, true, scissor_px)?;
        let depth_tex = depth_opt.ok_or_else(|| GpuError::InvalidDescriptor {
            field: "depth_pin",
            detail: "depth_rgba8_tex missing after MRT object-ID/depth pass".to_owned(),
        })?;
        Ok((id_tex, depth_tex))
    }

    fn render_object_id_buffer_internal(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
        with_depth_rgba8: bool,
        scissor_px: Option<[u32; 2]>,
    ) -> Result<(TextureHandle, Option<TextureHandle>), GpuError> {
        self.shared_depth_cached = None;
        if with_depth_rgba8 {
            self.ensure_depth_pin_resources(gpu)?;
        } else {
            self.ensure_selection_id_resources(gpu)?;
        }
        #[allow(clippy::cast_possible_truncation)]
        let width_f = (f64::from(self.config.width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let height_f = (f64::from(self.config.height.max(1)) as f32).max(1.0);
        let aspect = width_f / height_f.max(1.0);
        let view = scene.camera.view_matrix_camera_relative();
        let view_proj = scene
            .camera
            .view_proj_camera_relative_with_projection(aspect, scene.projection);
        let frustum_planes = FrustumPlanes3d::from_view_proj(view_proj);

        let max_objs = usize::try_from(MAX_OBJECTS_3D).unwrap_or(64);
        let active_item_count = scene.items.len().min(max_objs);
        let stylized_params = scene_stylized_params_3d(scene);
        let mut object_table = ObjectTable3d::default();
        let mut regular_instances = Vec::with_capacity(active_item_count);
        let mut item_mirrored = Vec::with_capacity(active_item_count);
        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
            let _mesh = self
                .meshes
                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "DrawItem3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                })?;
            let model = scene.item_model_matrix_camera_relative(i);
            item_mirrored.push(is_model_mirrored_3d(model));
            object_table.items[i] = self.pack_object_uniform(
                model,
                item.material,
                item.skin_joint_base,
                scene.camera.position_world,
                stylized_params,
            );
            regular_instances.push(InstanceGpu3d::regular(u32::try_from(i).unwrap_or(0)));
        }

        self.instance_ring.begin_frame();
        let instance_slice = if !regular_instances.is_empty() {
            Some(
                self.instance_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&regular_instances))?,
            )
        } else {
            None
        };

        struct PickBatch {
            mesh_index: usize,
            material: Material3d,
            mirrored: bool,
            visible_slice: engine_gpu::RingSlice,
            visible_count: u32,
        }
        let mut pick_batches = Vec::with_capacity(scene.instanced_batches.len());
        let mut next_obj_slot = active_item_count;
        for (batch_idx, batch) in scene.instanced_batches.iter().enumerate() {
            let mesh_index = usize::try_from(batch.mesh.0).unwrap_or(usize::MAX);
            let mesh = self
                .meshes
                .get(mesh_index)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "InstancedBatch3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", batch.mesh.0),
                })?;
            if batch.instances.is_empty() || next_obj_slot >= max_objs {
                continue;
            }
            let obj_slot_u32 = u32::try_from(next_obj_slot).unwrap_or(0);
            object_table.items[next_obj_slot] = self.pack_object_uniform(
                Mat4::IDENTITY,
                batch.material,
                None,
                scene.camera.position_world,
                stylized_params,
            );
            next_obj_slot += 1;

            let batch_idx_u32 = u32::try_from(batch_idx).unwrap_or(0);
            let mut visible_ccw = Vec::with_capacity(batch.instances.len());
            let mut visible_cw = Vec::new();
            for (inst_idx, inst) in batch.instances.iter().enumerate() {
                let model = scene.batch_instance_model_matrix_camera_relative(batch_idx, inst_idx);
                let sphere = world_bounding_sphere_from_model(
                    mesh.local_bound_center,
                    mesh.local_bound_radius,
                    model,
                    false,
                );
                if frustum_planes.sphere_visible([sphere[0], sphere[1], sphere[2]], sphere[3]) {
                    let inst_idx_u32 = u32::try_from(inst_idx).unwrap_or(0);
                    let inst_sel = scene
                        .selection
                        .is_instance_selected(batch_idx_u32, inst_idx_u32);
                    let rec = InstanceGpu3d::batched_with_pick_id_and_selection(
                        obj_slot_u32,
                        batch_idx_u32,
                        inst_idx_u32,
                        model,
                        inst.tint,
                        inst_sel,
                    );
                    if !batch.material.double_sided && is_model_mirrored_3d(model) {
                        visible_cw.push(rec);
                    } else {
                        visible_ccw.push(rec);
                    }
                }
            }
            if !visible_ccw.is_empty() {
                let visible_count = u32::try_from(visible_ccw.len()).unwrap_or(0);
                let visible_slice = self
                    .instance_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&visible_ccw))?;
                pick_batches.push(PickBatch {
                    mesh_index,
                    material: batch.material,
                    mirrored: false,
                    visible_slice,
                    visible_count,
                });
            }
            if !visible_cw.is_empty() {
                let visible_count = u32::try_from(visible_cw.len()).unwrap_or(0);
                let visible_slice = self
                    .instance_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&visible_cw))?;
                pick_batches.push(PickBatch {
                    mesh_index,
                    material: batch.material,
                    mirrored: true,
                    visible_slice,
                    visible_count,
                });
            }
        }

        struct DebrisPickPlan {
            buckets: [DebrisDrawBucket3d; MAX_DEBRIS_BUCKETS_3D],
            bucket_count: usize,
            mat_materials: [Material3d; 8],
            mat_lod0_mesh: [usize; 8],
            mat_lod1_mesh: [usize; 8],
            mat_count: usize,
            visible_buf: BufferHandle,
        }
        let mut debris_pick_plan: Option<DebrisPickPlan> = None;
        if let Some((pool, materials, chunks, budget)) = debris
            && budget.enabled
            && !chunks.is_empty()
            && !materials.is_empty()
        {
            let max_debris_mats = usize::try_from(MAX_DEBRIS_MATERIAL_SLOTS_3D).unwrap_or(8);
            let avail_slots = max_objs.saturating_sub(next_obj_slot);
            let mat_count = materials.len().min(max_debris_mats).min(avail_slots);
            if mat_count > 0 {
                let debris_obj_slot_base = next_obj_slot;
                let debris_obj_slot_base_u32 = u32::try_from(debris_obj_slot_base).unwrap_or(0);
                let mut mat_materials = [Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5); 8];
                let mut mat_lod0_mesh = [0usize; 8];
                let mut mat_lod1_mesh = [0usize; 8];
                for (m_idx, entry) in materials[..mat_count].iter().enumerate() {
                    let lod0_idx = usize::try_from(entry.lod0_mesh.0).unwrap_or(usize::MAX);
                    if lod0_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod0_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod0_mesh.0),
                        });
                    }
                    let lod1_idx = usize::try_from(entry.lod1_mesh.0).unwrap_or(usize::MAX);
                    if lod1_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod1_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod1_mesh.0),
                        });
                    }
                    mat_materials[m_idx] = entry.material;
                    mat_lod0_mesh[m_idx] = lod0_idx;
                    mat_lod1_mesh[m_idx] = lod1_idx;
                    object_table.items[debris_obj_slot_base + m_idx] = self.pack_object_uniform(
                        Mat4::IDENTITY,
                        entry.material,
                        None,
                        scene.camera.position_world,
                        stylized_params,
                    );
                }

                let _ = pool.prepare_frame_with_selection(
                    &scene.camera,
                    &frustum_planes,
                    mat_count,
                    chunks,
                    budget,
                    debris_obj_slot_base_u32,
                    scene.selection.enabled.then_some(&scene.selection),
                );
                if !pool.visible_instances().is_empty() {
                    self.ensure_debris_resources(gpu)?;
                    let deb = self
                        .debris3d
                        .as_ref()
                        .expect("debris3d persistent GPU buffers initialized");
                    gpu.write_buffer(
                        deb.visible_instance_buf,
                        0,
                        bytemuck::cast_slice(pool.visible_instances()),
                    )?;
                    debris_pick_plan = Some(DebrisPickPlan {
                        buckets: *pool.buckets(),
                        bucket_count: (mat_count * 2).min(MAX_DEBRIS_BUCKETS_3D),
                        mat_materials,
                        mat_lod0_mesh,
                        mat_lod1_mesh,
                        mat_count,
                        visible_buf: deb.visible_instance_buf,
                    });
                }
            }
        }

        let frame_u = FrameUniform3d {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            ..FrameUniform3d::default()
        };
        gpu.write_buffer(self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u))?;
        gpu.write_buffer(self.object_table_buf, 0, bytemuck::bytes_of(&object_table))?;
        gpu.write_buffer(
            self.skin_palette_buf,
            0,
            bytemuck::bytes_of(&scene.skin_palette),
        )?;

        let id_u = scene.selection.to_id_pass_uniform();
        let (
            object_id_tex,
            object_id_depth_tex,
            depth_rgba8_opt,
            id_pass_bg,
            id_pipe,
            id_ds_pipe,
            id_cw_pipe,
        ) = {
            let sel = self
                .selection_id
                .as_ref()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "selection_id",
                    detail: "selection ID resources missing after ensure".to_owned(),
                })?;
            gpu.write_buffer(sel.id_pass_ubo, 0, bytemuck::bytes_of(&id_u))?;
            if with_depth_rgba8 {
                let dp = self
                    .depth_pin
                    .as_ref()
                    .ok_or_else(|| GpuError::InvalidDescriptor {
                        field: "depth_pin",
                        detail: "depth pin resources missing after ensure".to_owned(),
                    })?;
                (
                    sel.object_id_tex,
                    sel.object_id_depth_tex,
                    Some(dp.depth_rgba8_tex),
                    sel.id_pass_bg,
                    dp.pin_pipeline,
                    dp.pin_double_sided_pipeline,
                    dp.pin_cw_pipeline,
                )
            } else {
                (
                    sel.object_id_tex,
                    sel.object_id_depth_tex,
                    None,
                    sel.id_pass_bg,
                    sel.id_pipeline,
                    sel.id_double_sided_pipeline,
                    sel.id_cw_pipeline,
                )
            }
        };

        let mut enc = gpu.create_encoder("object_id_pick_3d");
        let mut color_attachments = vec![ColorAttachment::clear_texture(
            object_id_tex,
            ClearColor::TRANSPARENT,
        )];
        if let Some(depth_rgba8_tex) = depth_rgba8_opt {
            color_attachments.push(ColorAttachment::clear_texture(
                depth_rgba8_tex,
                ClearColor {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 0.0,
                },
            ));
        }
        let id_desc = RenderPassDesc {
            label: "object_id_3d".to_owned(),
            color_attachments,
            depth_attachment: Some(DepthAttachment::clear(object_id_depth_tex, 1.0)),
        };
        enc.render_pass(gpu, None, &id_desc, |pass| {
            if let Some([sx, sy]) = scissor_px {
                pass.set_scissor_rect(sx, sy, 1, 1);
            }
            let mut active_pipe = id_pipe;
            let mut bound_mat_bg =
                self.resolve_material_bind_group(MaterialTexturesHandle3d::default());
            pass.set_pipeline(active_pipe)?;
            pass.set_bind_group(0, id_pass_bg)?;
            pass.set_bind_group(1, self.object_bg)?;
            pass.set_bind_group(2, bound_mat_bg)?;
            if let Some(ring_slice) = instance_slice {
                for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                    if matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                        && item.material.opacity <= 0.001
                    {
                        continue;
                    }
                    let target_pipe = select_3way_cull_pipeline(
                        id_pipe,
                        id_ds_pipe,
                        id_cw_pipe,
                        item.material.double_sided,
                        item_mirrored[i],
                    );
                    if target_pipe != active_pipe {
                        active_pipe = target_pipe;
                        pass.set_pipeline(target_pipe)?;
                    }
                    if matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                        let target_bg = self.resolve_material_bind_group(item.material.textures);
                        if target_bg != bound_mat_bg {
                            pass.set_bind_group(2, target_bg)?;
                            bound_mat_bg = target_bg;
                        }
                    }
                    let mesh = &self.meshes[usize::try_from(item.mesh.0).unwrap_or(0)];
                    let inst_off = ring_slice
                        .offset
                        .checked_add(
                            u64::try_from(i)
                                .unwrap_or(0)
                                .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                        )
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "object_id::item_instance_offset",
                        })?;
                    pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                    pass.set_vertex_buffer_slice(
                        1,
                        ring_slice.buffer,
                        inst_off,
                        Some(INSTANCE_GPU_3D_STRIDE),
                    )?;
                    pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            for pb in &pick_batches {
                if matches!(pb.material.alpha_mode, AlphaMode3d::Blend)
                    && pb.material.opacity <= 0.001
                {
                    continue;
                }
                let target_pipe = select_3way_cull_pipeline(
                    id_pipe,
                    id_ds_pipe,
                    id_cw_pipe,
                    pb.material.double_sided,
                    pb.mirrored,
                );
                if target_pipe != active_pipe {
                    active_pipe = target_pipe;
                    pass.set_pipeline(target_pipe)?;
                }
                if matches!(pb.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                    let target_bg = self.resolve_material_bind_group(pb.material.textures);
                    if target_bg != bound_mat_bg {
                        pass.set_bind_group(2, target_bg)?;
                        bound_mat_bg = target_bg;
                    }
                }
                let mesh = &self.meshes[pb.mesh_index];
                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                pass.set_vertex_buffer_slice(
                    1,
                    pb.visible_slice.buffer,
                    pb.visible_slice.offset,
                    Some(pb.visible_slice.size_bytes),
                )?;
                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                pass.draw_indexed(0..mesh.index_count, 0, 0..pb.visible_count);
            }
            if let Some(dplan) = &debris_pick_plan {
                for bucket in &dplan.buckets[..dplan.bucket_count] {
                    if bucket.visible_count == 0 {
                        continue;
                    }
                    let m_idx = usize::from(bucket.material_slot);
                    if m_idx >= dplan.mat_count {
                        continue;
                    }
                    let mat = dplan.mat_materials[m_idx];
                    if matches!(mat.alpha_mode, AlphaMode3d::Blend) && mat.opacity <= 0.001 {
                        continue;
                    }
                    let target_pipe = if mat.double_sided {
                        id_ds_pipe
                    } else {
                        id_pipe
                    };
                    if target_pipe != active_pipe {
                        active_pipe = target_pipe;
                        pass.set_pipeline(target_pipe)?;
                    }
                    if matches!(mat.alpha_mode, AlphaMode3d::Mask { .. }) {
                        let target_bg = self.resolve_material_bind_group(mat.textures);
                        if target_bg != bound_mat_bg {
                            pass.set_bind_group(2, target_bg)?;
                            bound_mat_bg = target_bg;
                        }
                    }
                    let mesh_idx = if bucket.lod == 0 {
                        dplan.mat_lod0_mesh[m_idx]
                    } else {
                        dplan.mat_lod1_mesh[m_idx]
                    };
                    let mesh = &self.meshes[mesh_idx];
                    let byte_off = u64::from(bucket.visible_offset)
                        .checked_mul(INSTANCE_GPU_3D_STRIDE)
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "object_id_debris::offset",
                        })?;
                    let byte_len = u64::from(bucket.visible_count)
                        .checked_mul(INSTANCE_GPU_3D_STRIDE)
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "object_id_debris::size",
                        })?;
                    pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                    pass.set_vertex_buffer_slice(1, dplan.visible_buf, byte_off, Some(byte_len))?;
                    pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                    pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                }
            }
            Ok(())
        })?;
        gpu.try_submit(enc)?;
        Ok((object_id_tex, depth_rgba8_opt))
    }

    /// Renders the GPU Object/Instance-ID buffer and decodes the exact item or instanced-batch
    /// instance at viewport pixel `(x, y)` (native only; returns `Ok(None)` for empty sky or
    /// out-of-bounds pixels).
    #[cfg(not(target_family = "wasm"))]
    pub fn pick_object_at_pixel(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        x: u32,
        y: u32,
    ) -> Result<Option<GpuObjectPick3d>, GpuError> {
        if x >= self.config.width || y >= self.config.height {
            return Ok(None);
        }
        let (tex, _) =
            self.render_object_id_buffer_internal(gpu, scene, None, false, Some([x, y]))?;
        self.decode_picked_pixel_from_tex(gpu, tex, x, y)
    }

    /// Renders the GPU Object/Instance-ID buffer including optional instanced 3D destruction debris
    /// and decodes the exact item, instanced batch, or [`GpuObjectPick3d::Debris`] chunk at
    /// viewport pixel `(x, y)` (native only; returns `Ok(None)` for empty sky or out-of-bounds
    /// pixels).
    ///
    /// Resolve [`GpuObjectPick3d::Debris`] directly to `Option<PieceKey>` via
    /// [`DebrisBatchPool3d::resolve_gpu_pick`].
    #[cfg(not(target_family = "wasm"))]
    #[allow(clippy::too_many_arguments)]
    pub fn pick_object_at_pixel_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        x: u32,
        y: u32,
    ) -> Result<Option<GpuObjectPick3d>, GpuError> {
        if x >= self.config.width || y >= self.config.height {
            return Ok(None);
        }
        let (tex, _) = self.render_object_id_buffer_internal(
            gpu,
            scene,
            Some((pool, materials, chunks, budget)),
            false,
            Some([x, y]),
        )?;
        self.decode_picked_pixel_from_tex(gpu, tex, x, y)
    }

    #[cfg(not(target_family = "wasm"))]
    fn decode_picked_pixel_from_tex(
        &self,
        gpu: &mut GpuDevice,
        tex: TextureHandle,
        x: u32,
        y: u32,
    ) -> Result<Option<GpuObjectPick3d>, GpuError> {
        let img = gpu.readback_rgba8_canonical_region(tex, 0, [x, y], [1, 1])?;
        Ok(img.pixel_rgba8(0, 0).and_then(decode_object_id_rgba8))
    }

    /// Returns `true` if lazy persistent GPU buffers for instanced destruction debris have been
    /// allocated (guaranteed `false` when destruction debris is disabled or empty).
    #[must_use]
    pub const fn has_debris_gpu_resources(&self) -> bool {
        self.debris3d.is_some()
    }

    fn ensure_debris_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.debris3d.is_some() {
            return Ok(());
        }
        let cap_bytes = u64::from(MAX_DEBRIS_CHUNKS_3D)
            .checked_mul(INSTANCE_GPU_3D_STRIDE)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "debris3d::cap_bytes",
            })?;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Debris3dResources, GpuError> {
            let visible_instance_buf = rb.buf(gpu.create_buffer(&engine_gpu::BufferDesc {
                label: "debris3d_visible_instances".to_owned(),
                size_bytes: cap_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?);
            let shadow_instance_buf = rb.buf(gpu.create_buffer(&engine_gpu::BufferDesc {
                label: "debris3d_shadow_instances".to_owned(),
                size_bytes: cap_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?);
            Ok(Debris3dResources {
                visible_instance_buf,
                shadow_instance_buf,
            })
        })();
        match built {
            Ok(res) => {
                self.debris3d = Some(res);
                Ok(())
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    fn ensure_foliage_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.foliage.is_some() {
            return Ok(());
        }
        let hdr_format = if self.used_hdr_float {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let frame_ubo = self.frame_uniform_buf;
        let shadow_depth = self.shadow_depth_tex;
        let shadow_samp = self.shadow_sampler;
        let msaa = self.active_msaa_samples;
        let mut rb = ResourceInitRollback3d::default();
        let built = (|| -> Result<Foliage3dResources, GpuError> {
            let (tuft_verts, tuft_indices) = generate_grass_tuft_mesh_3d();
            let tuft_idx_count = u32::try_from(tuft_indices.len()).unwrap_or(0);
            let tuft_vtx_buf = rb.buf(gpu.create_buffer_init(
                "foliage3d_tuft_vbo",
                BufferUsage::VERTEX,
                bytemuck::cast_slice(&tuft_verts),
            )?);
            let tuft_idx_buf = rb.buf(gpu.create_buffer_init(
                "foliage3d_tuft_ibo",
                BufferUsage::INDEX,
                bytemuck::cast_slice(&tuft_indices),
            )?);
            let inst_cap_bytes = u64::from(MAX_FOLIAGE_INSTANCES_3D)
                .checked_mul(
                    u64::try_from(std::mem::size_of::<FoliageInstanceGpu3d>()).unwrap_or(48),
                )
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "foliage3d::inst_cap_bytes",
                })?;
            let inst_buf = rb.buf(gpu.create_buffer(&engine_gpu::BufferDesc {
                label: "foliage3d_instances".to_owned(),
                size_bytes: inst_cap_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?);
            let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "foliage3d_bgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::DepthTexture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::ComparisonSampler,
                        array_count: None,
                    },
                ],
            })?);
            let mut ubos_vec = Vec::with_capacity(4);
            let mut bgs_vec = Vec::with_capacity(4);
            for slot in 0..4u32 {
                let ubo = rb.buf(gpu.create_buffer_init(
                    format!("foliage3d_field{slot}_ubo"),
                    BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                    bytemuck::bytes_of(&FoliageUniform3d::default()),
                )?);
                let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: format!("foliage3d_field{slot}_bg"),
                    layout: bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: frame_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer {
                                buffer: ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(shadow_depth),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Sampler(shadow_samp),
                        },
                    ],
                })?);
                ubos_vec.push(ubo);
                bgs_vec.push(bg);
            }
            let field_ubos: [BufferHandle; 4] =
                ubos_vec
                    .try_into()
                    .map_err(|_| GpuError::InvalidDescriptor {
                        field: "foliage3d_field_ubos",
                        detail: "expected 4 foliage field UBOs".to_owned(),
                    })?;
            let field_bgs: [BindGroupHandle; 4] =
                bgs_vec
                    .try_into()
                    .map_err(|_| GpuError::InvalidDescriptor {
                        field: "foliage3d_field_bgs",
                        detail: "expected 4 foliage field bind groups".to_owned(),
                    })?;
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "foliage_3d".to_owned(),
                wgsl: FOLIAGE_3D_WGSL.to_owned(),
            })?);
            let vtx_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<FoliageVertex3d>()).unwrap_or(32),
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 1,
                        format: VertexFormat::Float32x3,
                    },
                ],
            };
            let inst_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<FoliageInstanceGpu3d>())
                    .unwrap_or(48),
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 3,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 4,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 5,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "foliage_3d_pipeline".to_owned(),
                shader,
                vertex_entry: "vs_foliage".to_owned(),
                fragment_entry: Some("fs_foliage".to_owned()),
                bind_group_layouts: vec![bgl],
                vertex_buffers: vec![vtx_layout, inst_layout],
                color_targets: vec![ColorTargetState {
                    format: hdr_format,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(DepthState {
                    format: TextureFormat::Depth24Plus,
                    depth_write: true,
                    depth_compare: CompareOp::LessEqual,
                    bias: DepthBias::default(),
                }),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: msaa,
            })?);

            Ok(Foliage3dResources {
                tuft_vtx_buf,
                tuft_idx_buf,
                tuft_idx_count,
                inst_buf,
                field_ubos,
                bgl,
                field_bgs,
                shader,
                pipeline,
            })
        })();
        match built {
            Ok(res) => {
                self.foliage = Some(res);
                Ok(())
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    fn pack_object_uniform(
        &self,
        model: Mat4,
        mat: Material3d,
        skin_joint_base: Option<u32>,
        cam_world: [f64; 3],
        stylized_params: (f32, f32, f32),
    ) -> ObjectUniform3d {
        let (lamp_scale, inv_ref_ratio, stylized_max_gain) = stylized_params;
        let nmat = normal_matrix_from_model(model);
        let style_f = match mat.style {
            ShadingStyle3d::Pbr => 0.0,
            ShadingStyle3d::Cel => 1.0,
            ShadingStyle3d::Unlit => 2.0,
            ShadingStyle3d::StylizedBanded { .. } => 3.0,
        };
        let scale_emissive = |c: f32| -> f32 { if lamp_scale == 1.0 { c } else { c * lamp_scale } };
        let emissive_xyz = match mat.style {
            ShadingStyle3d::Cel => mat.emissive_or_rim,
            ShadingStyle3d::Pbr | ShadingStyle3d::Unlit | ShadingStyle3d::StylizedBanded { .. } => {
                mat.emissive_or_rim.map(scale_emissive)
            }
        };
        let mat_set = self
            .material_sets
            .get(usize::try_from(mat.textures.0).unwrap_or(0))
            .unwrap_or(&self.material_sets[0]);
        let alb_idx = self
            .texture_table
            .resolve_or_error(mat_set.albedo_slot)
            .shader_index;
        let nrm_idx = self
            .texture_table
            .resolve_or_error(mat_set.normal_slot)
            .shader_index;
        let orm_idx = self
            .texture_table
            .resolve_or_error(mat_set.orm_slot)
            .shader_index;
        let emi_idx = self
            .texture_table
            .resolve_or_error(mat_set.emissive_slot)
            .shader_index;
        let cutoff_u32 = match mat.alpha_mode {
            AlphaMode3d::Mask { cutoff } => {
                let clean = if cutoff.is_finite() {
                    cutoff.clamp(0.001, 1.0)
                } else {
                    0.5
                };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q = (clean * 1000.0 + 0.5) as u32;
                q.clamp(1, 1000)
            }
            _ => 0,
        };
        let packed_cutoff_emissive = (cutoff_u32 & 0xFFFF) | ((emi_idx & 0xFFFF) << 16);
        let tri_scale = if mat.triplanar_scale.is_finite() {
            mat.triplanar_scale.max(0.0)
        } else {
            0.0
        };
        let tri_phase = if tri_scale > 0.0 && cam_world.iter().all(|v| v.is_finite()) {
            let s64 = f64::from(tri_scale);
            [
                f64_to_f32_camera_rel((cam_world[0] * s64).rem_euclid(1.0)),
                f64_to_f32_camera_rel((cam_world[1] * s64).rem_euclid(1.0)),
                f64_to_f32_camera_rel((cam_world[2] * s64).rem_euclid(1.0)),
            ]
        } else {
            [0.0, 0.0, 0.0]
        };
        let (uv_scale_xy, uv_offset_xy) = mat.resolved_uv_scale_offset();
        let packed_orm_slot_flag =
            (orm_idx & 0xFFFF) | (if mat.use_orm_maps { 0x1_0000 } else { 0 });
        ObjectUniform3d {
            model: model.to_cols_array_2d(),
            normal_c0_metallic: [nmat[0][0], nmat[0][1], nmat[0][2], mat.metallic],
            normal_c1_roughness: [nmat[1][0], nmat[1][1], nmat[1][2], mat.roughness],
            normal_c2_checker: [nmat[2][0], nmat[2][1], nmat[2][2], mat.checker_scale],
            base_color_tonemap: [
                mat.base_color[0],
                mat.base_color[1],
                mat.base_color[2],
                mat.tonemap_influence,
            ],
            emissive_style: [emissive_xyz[0], emissive_xyz[1], emissive_xyz[2], style_f],
            cel_params: [
                mat.rim_strength,
                uv_offset_xy[0],
                uv_offset_xy[1],
                match mat.style {
                    ShadingStyle3d::StylizedBanded { bands, .. } => {
                        f32::from(u16::try_from(bands.min(16)).unwrap_or(0))
                    }
                    _ => mat.outline_width.max(0.0),
                },
            ],
            outline_color_pad: match mat.style {
                ShadingStyle3d::StylizedBanded { wrap_milli, .. } => [
                    inv_ref_ratio,
                    f32::from(wrap_milli.min(1000)) * 0.001,
                    stylized_max_gain,
                    mat.opacity.clamp(0.0, 1.0),
                ],
                _ => [
                    mat.outline_color[0],
                    mat.outline_color[1],
                    mat.outline_color[2],
                    mat.opacity.clamp(0.0, 1.0),
                ],
            },
            texture_slots: [
                alb_idx,
                nrm_idx,
                packed_orm_slot_flag,
                packed_cutoff_emissive,
            ],
            uv_normal_params: [
                uv_scale_xy[0],
                mat.normal_strength.max(0.0),
                uv_scale_xy[1],
                skin_joint_base.map_or(0.0, |base| {
                    f32::from(u16::try_from(base.min(63)).unwrap_or(0)) + 1.0
                }),
            ],
            pbr_ext: [
                mat.clearcoat.clamp(0.0, 1.0),
                mat.clearcoat_roughness.clamp(0.04, 1.0),
                tri_scale,
                mat.subsurface.clamp(0.0, 1.0),
            ],
            triplanar_phase_sharp: [
                tri_phase[0],
                tri_phase[1],
                tri_phase[2],
                mat.triplanar_sharpness.clamp(1.0, 16.0),
            ],
        }
    }

    #[inline]
    fn resolve_material_bind_group(&self, textures: MaterialTexturesHandle3d) -> BindGroupHandle {
        if self.use_binding_array_materials {
            self.texture_table.error_binding().bind_group
        } else {
            self.material_sets
                .get(usize::try_from(textures.0).unwrap_or(0))
                .unwrap_or(&self.material_sets[0])
                .bounded_bg
                .expect("bounded material bind group present")
        }
    }

    fn ensure_cutout_shadow_pipelines(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.cutout_shadows.is_some() {
            return Ok(());
        }
        let mat_bgl = if self.use_binding_array_materials {
            self.texture_table.bind_group_layout()
        } else {
            self.material_bounded_bgl
                .expect("bounded material bgl present when not binding-array")
        };
        let cutout_vtx_layout = VertexBufferLayout {
            array_stride: 56,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 52,
                    shader_location: 6,
                    format: VertexFormat::Unorm8x4,
                },
            ],
        };
        let instance_idx_layout = VertexBufferLayout {
            array_stride: INSTANCE_GPU_3D_STRIDE,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 3,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 7,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 8,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 9,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 64,
                    shader_location: 10,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 80,
                    shader_location: 11,
                    format: VertexFormat::Float32x4,
                },
            ],
        };
        let shadow_depth = Some(DepthState {
            format: TextureFormat::Depth24Plus,
            depth_write: true,
            depth_compare: CompareOp::LessEqual,
            bias: DepthBias::shadow_default(),
        });

        let csm_wgsl = if self.use_binding_array_materials {
            SHADOW_CUTOUT_BINDING_ARRAY_WGSL
        } else {
            SHADOW_CUTOUT_BOUNDED_WGSL
        };
        let spot_wgsl = if self.use_binding_array_materials {
            SPOT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL
        } else {
            SPOT_SHADOW_CUTOUT_BOUNDED_WGSL
        };
        let point_wgsl = if self.use_binding_array_materials {
            POINT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL
        } else {
            POINT_SHADOW_CUTOUT_BOUNDED_WGSL
        };

        let mut shaders: Vec<ShaderHandle> = Vec::with_capacity(3);
        let mut pipes: Vec<RenderPipelineHandle> = Vec::with_capacity(9);
        let rollback =
            |gpu: &mut GpuDevice, pipes: &[RenderPipelineHandle], shaders: &[ShaderHandle]| {
                for &p in pipes.iter().rev() {
                    let _ = gpu.destroy_render_pipeline(p);
                }
                for &s in shaders.iter().rev() {
                    let _ = gpu.destroy_shader(s);
                }
            };

        let mut build_triple = |gpu: &mut GpuDevice,
                                prefix: &str,
                                wgsl: &str,
                                vs_entry: &str,
                                fs_entry: &str,
                                frame_bgl: engine_gpu::BindGroupLayoutHandle|
         -> Result<
            (
                ShaderHandle,
                RenderPipelineHandle,
                RenderPipelineHandle,
                RenderPipelineHandle,
            ),
            GpuError,
        > {
            let sh = match gpu.create_shader(&ShaderDesc {
                label: format!("{prefix}_shader_3d"),
                wgsl: wgsl.to_owned(),
            }) {
                Ok(s) => {
                    shaders.push(s);
                    s
                }
                Err(e) => {
                    rollback(gpu, &pipes, &shaders);
                    return Err(e);
                }
            };
            let back_desc = RenderPipelineDesc {
                label: format!("{prefix}_pipeline_3d"),
                shader: sh,
                vertex_entry: vs_entry.to_owned(),
                fragment_entry: Some(fs_entry.to_owned()),
                bind_group_layouts: vec![frame_bgl, self.object_bgl, mat_bgl],
                vertex_buffers: vec![cutout_vtx_layout.clone(), instance_idx_layout.clone()],
                color_targets: Vec::new(),
                depth: shadow_depth,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::Back,
                sample_count: 1,
            };
            let p_back = match gpu.create_render_pipeline(&back_desc) {
                Ok(p) => {
                    pipes.push(p);
                    p
                }
                Err(e) => {
                    rollback(gpu, &pipes, &shaders);
                    return Err(e);
                }
            };
            let p_cw = match create_cw_pipeline(
                gpu,
                &RenderPipelineDesc {
                    label: format!("{prefix}_cw_pipeline_3d"),
                    ..back_desc.clone()
                },
            ) {
                Ok(p) => {
                    pipes.push(p);
                    p
                }
                Err(e) => {
                    rollback(gpu, &pipes, &shaders);
                    return Err(e);
                }
            };
            let p_ds = match gpu.create_render_pipeline(&RenderPipelineDesc {
                label: format!("{prefix}_double_sided_pipeline_3d"),
                cull_mode: CullMode::None,
                ..back_desc
            }) {
                Ok(p) => {
                    pipes.push(p);
                    p
                }
                Err(e) => {
                    rollback(gpu, &pipes, &shaders);
                    return Err(e);
                }
            };
            Ok((sh, p_back, p_ds, p_cw))
        };

        let (csm_shader, csm_pipeline, csm_double_sided_pipeline, csm_cw_pipeline) = build_triple(
            gpu,
            "shadow_cutout",
            csm_wgsl,
            "vs_shadow_cutout",
            "fs_shadow_cutout",
            self.shadow_bgl_frame,
        )?;
        let (spot_shader, spot_pipeline, spot_double_sided_pipeline, spot_cw_pipeline) =
            build_triple(
                gpu,
                "spot_shadow_cutout",
                spot_wgsl,
                "vs_spot_shadow_cutout",
                "fs_spot_shadow_cutout",
                self.shadow_bgl_frame,
            )?;
        let (point_shader, point_pipeline, point_double_sided_pipeline, point_cw_pipeline) =
            build_triple(
                gpu,
                "point_shadow_cutout",
                point_wgsl,
                "vs_point_shadow_cutout",
                "fs_point_shadow_cutout",
                self.point_shadow_bgl,
            )?;

        self.cutout_shadows = Some(CutoutShadowPipelines3d {
            csm_shader,
            csm_pipeline,
            csm_double_sided_pipeline,
            csm_cw_pipeline,
            spot_shader,
            spot_pipeline,
            spot_double_sided_pipeline,
            spot_cw_pipeline,
            point_shader,
            point_pipeline,
            point_double_sided_pipeline,
            point_cw_pipeline,
        });
        Ok(())
    }

    /// Renders `scene` into the offscreen LDR texture and optionally presents to `surface`.
    ///
    /// Returns frame statistics plus optional [`FrameTimings`] (native GPU timestamps when
    /// `has_timestamps` is true, or CPU pass list otherwise).
    pub fn render_frame(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        surface: Option<&SurfaceFrame>,
    ) -> Result<(Frame3dStats, Option<FrameTimings>), GpuError> {
        self.render_frame_internal(gpu, scene, surface, None)
    }

    /// Renders `scene` together with optional solver-independent hardware-instanced 3D destruction
    /// debris batches (`pool`, `materials`, `chunks`, `budget`).
    ///
    /// When `!budget.enabled`, `chunks.is_empty()`, or `materials.is_empty()`, this performs ZERO
    /// GPU allocations, issues ZERO debris draw calls, and produces bit-identical output to
    /// [`Self::render_frame`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        surface: Option<&SurfaceFrame>,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
    ) -> Result<(Frame3dStats, Option<FrameTimings>), GpuError> {
        self.render_frame_internal(gpu, scene, surface, Some((pool, materials, chunks, budget)))
    }

    /// Encodes all 3D passes for `scene` onto caller-owned `encoder`, resolving the terminal LDR
    /// pass (`SelectionOutline` > `FXAA` > `Tonemap`) directly into `target.texture` inside
    /// `target.viewport_rect_px` using `target.load_op` without submitting `encoder`.
    ///
    /// Automatically resizes internal 3D viewport targets to `target.viewport_rect_px[2..4]` and
    /// linearizes sRGB output when `target.format.is_srgb()` so `Rgba8Unorm` and `*Srgb` targets
    /// produce matching visual output without double-gamma.
    pub fn encode_to_target(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        scene: &Scene3d,
        target: ExternalTarget3d,
    ) -> Result<Frame3dStats, GpuError> {
        self.encode_to_target_internal(gpu, encoder, scene, target, None)
    }

    /// Encodes `scene` together with optional solver-independent hardware-instanced 3D destruction
    /// debris batches onto caller-owned `encoder`, resolving directly into `target` without submitting.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_target_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        scene: &Scene3d,
        target: ExternalTarget3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
    ) -> Result<Frame3dStats, GpuError> {
        self.encode_to_target_internal(
            gpu,
            encoder,
            scene,
            target,
            Some((pool, materials, chunks, budget)),
        )
    }

    /// Encodes `scene` directly into a caller-owned `SceneTarget` color (+ optional `lamp_share`
    /// `R8Unorm` MRT) and shared `Depth24PlusStencil8` Z-buffer (`ADR-0010` §4.1.1 Route A1
    /// `Opaque3dRoute2d::ObliqueSharedDepth`) without sky clear or intermediate HDR tonemap blits.
    pub fn encode_oblique_shared_depth(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        scene: &Scene3d,
        target: SharedDepthTarget3d,
        phase: SharedDepthPhase3d,
    ) -> Result<Frame3dStats, GpuError> {
        self.encode_oblique_shared_depth_internal(gpu, encoder, scene, target, phase, None)
    }

    /// Variant of [`Self::encode_oblique_shared_depth`] also rendering solver-independent
    /// hardware-instanced 3D destruction debris (`0` cost when `!budget.enabled` or empty).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_oblique_shared_depth_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        scene: &Scene3d,
        target: SharedDepthTarget3d,
        phase: SharedDepthPhase3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
    ) -> Result<Frame3dStats, GpuError> {
        self.encode_oblique_shared_depth_internal(
            gpu,
            encoder,
            scene,
            target,
            phase,
            Some((pool, materials, chunks, budget)),
        )
    }

    fn validate_shared_depth_target(
        gpu: &GpuDevice,
        target: SharedDepthTarget3d,
    ) -> Result<(TextureFormat, TextureFormat, [u32; 4], [u32; 4]), GpuError> {
        let color_fmt = gpu.texture_format(target.color)?;
        if !matches!(
            color_fmt,
            TextureFormat::Rgba8Unorm
                | TextureFormat::Rgba8UnormSrgb
                | TextureFormat::Bgra8Unorm
                | TextureFormat::Bgra8UnormSrgb
        ) {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.color",
                detail: format!("requires 8-bit LDR renderable color format, got {color_fmt:?}"),
            });
        }
        let (cw, ch) = gpu.texture_dimensions(target.color)?;
        if [cw, ch] != target.target_size_px {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.target_size_px",
                detail: format!(
                    "expected {}x{}, got {cw}x{ch}",
                    target.target_size_px[0], target.target_size_px[1]
                ),
            });
        }
        if let Some(share_tex) = target.lamp_share {
            let s_fmt = gpu.texture_format(share_tex)?;
            if s_fmt != TextureFormat::R8Unorm {
                return Err(GpuError::InvalidDescriptor {
                    field: "SharedDepthTarget3d.lamp_share",
                    detail: format!("lamp_share MRT requires R8Unorm, got {s_fmt:?}"),
                });
            }
            let (sw, sh) = gpu.texture_dimensions(share_tex)?;
            if [sw, sh] != target.target_size_px {
                return Err(GpuError::InvalidDescriptor {
                    field: "SharedDepthTarget3d.lamp_share",
                    detail: format!("lamp_share {sw}x{sh} does not match target {cw}x{ch}"),
                });
            }
        }
        let depth_fmt = gpu.texture_format(target.depth_stencil)?;
        if !matches!(
            depth_fmt,
            TextureFormat::Depth24PlusStencil8
                | TextureFormat::Depth24Plus
                | TextureFormat::Depth32Float
        ) {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.depth_stencil",
                detail: format!(
                    "shared depth requires Depth24PlusStencil8, Depth24Plus, or Depth32Float, got {depth_fmt:?}"
                ),
            });
        }
        let (dw, dh) = gpu.texture_dimensions(target.depth_stencil)?;
        if [dw, dh] != target.target_size_px {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.depth_stencil",
                detail: format!("depth_stencil {dw}x{dh} does not match target {cw}x{ch}"),
            });
        }
        let vp = target.viewport_rect_px.unwrap_or([0, 0, cw, ch]);
        if vp[2] == 0
            || vp[3] == 0
            || u64::from(vp[0]).saturating_add(u64::from(vp[2])) > u64::from(cw)
            || u64::from(vp[1]).saturating_add(u64::from(vp[3])) > u64::from(ch)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.viewport_rect_px",
                detail: format!("viewport {vp:?} invalid for target {cw}x{ch}"),
            });
        }
        let sc = target.scissor_rect_px.unwrap_or(vp);
        if sc[2] == 0
            || sc[3] == 0
            || u64::from(sc[0]).saturating_add(u64::from(sc[2])) > u64::from(cw)
            || u64::from(sc[1]).saturating_add(u64::from(sc[3])) > u64::from(ch)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "SharedDepthTarget3d.scissor_rect_px",
                detail: format!("scissor {sc:?} invalid for target {cw}x{ch}"),
            });
        }
        Ok((color_fmt, depth_fmt, vp, sc))
    }

    fn ensure_shared_depth_ldr_pipelines(
        &mut self,
        gpu: &mut GpuDevice,
        key: SharedDepthLdrKey3d,
    ) -> Result<SharedDepthLdrPipelineSet3d, GpuError> {
        if let Some(found) = self.shared_depth_ldr.iter().find(|s| s.key == key).copied() {
            return Ok(found);
        }
        let forward_mat_bgl = if self.use_binding_array_materials {
            self.texture_table.bind_group_layout()
        } else {
            self.material_bounded_bgl
                .expect("bounded material bgl present when not binding-array")
        };
        let instance_idx_layout = VertexBufferLayout {
            array_stride: INSTANCE_GPU_3D_STRIDE,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 3,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 7,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 8,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 9,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 64,
                    shader_location: 10,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 80,
                    shader_location: 11,
                    format: VertexFormat::Float32x4,
                },
            ],
        };
        let mut opaque_targets = vec![ColorTargetState {
            format: key.color_format,
            blend: BlendMode::Opaque,
        }];
        let mut trans_targets = vec![ColorTargetState {
            format: key.color_format,
            blend: BlendMode::AlphaBlend,
        }];
        if key.has_lamp_share {
            opaque_targets.push(ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: BlendMode::Opaque,
            });
            trans_targets.push(ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: BlendMode::AlphaBlend,
            });
        }
        let opaque_fs = if key.has_lamp_share {
            "fs_forward_ldr_mrt"
        } else {
            "fs_forward_ldr"
        };
        let trans_fs = if key.has_lamp_share {
            "fs_forward_transparent_ldr_mrt"
        } else {
            "fs_forward_transparent_ldr"
        };

        let op_back_desc = RenderPipelineDesc {
            label: format!(
                "shared_depth_opaque_{:?}_{:?}_mrt{}_3d",
                key.color_format,
                key.depth_format,
                u8::from(key.has_lamp_share)
            ),
            shader: self.forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some(opaque_fs.to_owned()),
            bind_group_layouts: vec![self.forward_bgl_scene, self.object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout.clone()],
            color_targets: opaque_targets.clone(),
            depth: Some(DepthState {
                format: key.depth_format,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: 1,
        };
        let opaque_pipeline = gpu.create_render_pipeline(&op_back_desc)?;
        let opaque_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: format!("{}_cw", op_back_desc.label),
                ..op_back_desc.clone()
            },
        )?;
        let op_ds_desc = RenderPipelineDesc {
            label: format!("{}_ds", op_back_desc.label),
            cull_mode: CullMode::None,
            ..op_back_desc
        };
        let opaque_double_sided_pipeline = gpu.create_render_pipeline(&op_ds_desc)?;
        let opaque_double_sided_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: format!("{}_cw", op_ds_desc.label),
                ..op_ds_desc
            },
        )?;

        let tr_back_desc = RenderPipelineDesc {
            label: format!(
                "shared_depth_trans_{:?}_{:?}_mrt{}_3d",
                key.color_format,
                key.depth_format,
                u8::from(key.has_lamp_share)
            ),
            shader: self.forward_shader,
            vertex_entry: "vs_forward".to_owned(),
            fragment_entry: Some(trans_fs.to_owned()),
            bind_group_layouts: vec![self.forward_bgl_scene, self.object_bgl, forward_mat_bgl],
            vertex_buffers: vec![Vertex3d::layout(), instance_idx_layout],
            color_targets: trans_targets,
            depth: Some(DepthState {
                format: key.depth_format,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            sample_count: 1,
        };
        let trans_pipeline = gpu.create_render_pipeline(&tr_back_desc)?;
        let trans_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: format!("{}_cw", tr_back_desc.label),
                ..tr_back_desc.clone()
            },
        )?;
        let tr_ds_desc = RenderPipelineDesc {
            label: format!("{}_ds", tr_back_desc.label),
            cull_mode: CullMode::None,
            ..tr_back_desc
        };
        let trans_double_sided_pipeline = gpu.create_render_pipeline(&tr_ds_desc)?;
        let trans_double_sided_cw_pipeline = create_cw_pipeline(
            gpu,
            &RenderPipelineDesc {
                label: format!("{}_cw", tr_ds_desc.label),
                ..tr_ds_desc
            },
        )?;

        let set = SharedDepthLdrPipelineSet3d {
            key,
            opaque_pipeline,
            opaque_double_sided_pipeline,
            opaque_cw_pipeline,
            opaque_double_sided_cw_pipeline,
            trans_pipeline,
            trans_double_sided_pipeline,
            trans_cw_pipeline,
            trans_double_sided_cw_pipeline,
        };
        self.shared_depth_ldr.push(set);
        Ok(set)
    }

    #[allow(clippy::too_many_lines)]
    fn encode_oblique_shared_depth_internal(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        scene: &Scene3d,
        target: SharedDepthTarget3d,
        phase: SharedDepthPhase3d,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
    ) -> Result<Frame3dStats, GpuError> {
        let (color_fmt, depth_fmt, vp, sc) = Self::validate_shared_depth_target(gpu, target)?;
        let pipes = self.ensure_shared_depth_ldr_pipelines(
            gpu,
            SharedDepthLdrKey3d {
                color_format: color_fmt,
                depth_format: depth_fmt,
                has_lamp_share: target.lamp_share.is_some(),
            },
        )?;
        let [vp_x, vp_y, vp_w, vp_h] = vp;
        #[allow(clippy::cast_possible_truncation)]
        let (vp_x_f, vp_y_f, vp_w_f, vp_h_f) = (
            (f64::from(vp_x) as f32),
            (f64::from(vp_y) as f32),
            (f64::from(vp_w.max(1)) as f32).max(1.0),
            (f64::from(vp_h.max(1)) as f32).max(1.0),
        );

        let build_attachments = || -> (Vec<ColorAttachment>, DepthAttachment) {
            let load_color = target.clear_color.map_or(LoadOp::Load, LoadOp::Clear);
            let mut colors = vec![ColorAttachment {
                target: ColorTarget::Texture(target.color),
                resolve_target: None,
                load: load_color,
                store: StoreOp::Store,
            }];
            if let Some(share_tex) = target.lamp_share {
                colors.push(ColorAttachment {
                    target: ColorTarget::Texture(share_tex),
                    resolve_target: None,
                    load: if target.clear_color.is_some() {
                        LoadOp::Clear(ClearColor::TRANSPARENT)
                    } else {
                        LoadOp::Load
                    },
                    store: StoreOp::Store,
                });
            }
            let depth_att = DepthAttachment {
                texture: target.depth_stencil,
                load: target.clear_depth.map_or(LoadOp::Load, LoadOp::Clear),
                store: StoreOp::Store,
                stencil: (depth_fmt == TextureFormat::Depth24PlusStencil8).then_some(
                    engine_gpu::StencilOps {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                ),
            };
            (colors, depth_att)
        };

        let max_objs = usize::try_from(MAX_OBJECTS_3D).unwrap_or(64);
        let active_item_count_probe = scene.items.len().min(max_objs);
        let cur_scene_sig = shared_depth_scene_signature_3d(scene, active_item_count_probe, vp);

        // Fast-path: when `SharedDepthPhase3d::Transparent` follows `OpaqueAndMask` in the same frame
        // on the same target & scene, reuse the exact prepared ring slices and uniforms!
        if phase == SharedDepthPhase3d::Transparent
            && let Some(cached) = self.shared_depth_cached.take()
            && cached.recovery_epoch == gpu.recovery_epoch()
            && cached.target_color == target.color
            && cached.target_depth == target.depth_stencil
            && cached.scene_signature == cur_scene_sig
        {
            let mut stats = cached.stats_template;
            let has_trans_batches = cached.prepared_batches.iter().any(|b| {
                matches!(b.material.alpha_mode, AlphaMode3d::Blend) && b.visible_count > 0
            });
            let has_trans_items = !cached.transparent_order.is_empty()
                && cached.instance_slice.is_some()
                && cached.active_item_count <= scene.items.len();
            if has_trans_items
                || has_trans_batches
                || target.clear_color.is_some()
                || target.clear_depth.is_some()
            {
                let (color_attachments, depth_att) = build_attachments();
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "shared_depth_transparent_3d".to_owned(),
                        color_attachments,
                        depth_attachment: Some(depth_att),
                    },
                    |pass| {
                        pass.set_viewport(vp_x_f, vp_y_f, vp_w_f, vp_h_f, 0.0, 1.0);
                        pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
                        let mut active_pipe = pipes.trans_pipeline;
                        pass.set_pipeline(active_pipe)?;
                        pass.set_bind_group(0, self.forward_bg_scene)?;
                        pass.set_bind_group(1, self.object_bg)?;
                        let mut bound_mat_bg: Option<BindGroupHandle> = None;
                        if self.use_binding_array_materials {
                            let array_bg = self.texture_table.error_binding().bind_group;
                            pass.set_bind_group(2, array_bg)?;
                            bound_mat_bg = Some(array_bg);
                        }
                        if has_trans_items && let Some(ring_slice) = cached.instance_slice {
                            for &(i, _) in &cached.transparent_order {
                                if cached.cpu_cull_batch.forward[i].instance_count == 0 {
                                    continue;
                                }
                                let item = &scene.items[i];
                                let target_pipe = select_4way_pipeline(
                                    pipes.trans_pipeline,
                                    pipes.trans_double_sided_pipeline,
                                    pipes.trans_cw_pipeline,
                                    pipes.trans_double_sided_cw_pipeline,
                                    item.material.double_sided,
                                    cached.item_mirrored[i],
                                );
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                }
                                if !self.use_binding_array_materials {
                                    let target_bg =
                                        self.resolve_material_bind_group(item.material.textures);
                                    if bound_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_mat_bg = Some(target_bg);
                                        stats.material_bind_group_switches += 1;
                                    }
                                }
                                let mesh = self
                                    .meshes
                                    .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                    .ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "DrawItem3d.mesh",
                                        detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                    })?;
                                let inst_off = ring_slice
                                    .offset
                                    .checked_add(
                                        u64::try_from(i)
                                            .unwrap_or(0)
                                            .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                    )
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_depth_transparent::instance_offset",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    ring_slice.buffer,
                                    inst_off,
                                    Some(INSTANCE_GPU_3D_STRIDE),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                                stats.transparent_draws += 1;
                            }
                        }
                        for batch in &cached.prepared_batches {
                            if !matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                                || batch.visible_count == 0
                            {
                                continue;
                            }
                            if let Some(slice) = batch.visible_slice {
                                let target_pipe = select_4way_pipeline(
                                    pipes.trans_pipeline,
                                    pipes.trans_double_sided_pipeline,
                                    pipes.trans_cw_pipeline,
                                    pipes.trans_double_sided_cw_pipeline,
                                    batch.material.double_sided,
                                    batch.mirrored,
                                );
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                }
                                if !self.use_binding_array_materials {
                                    let target_bg =
                                        self.resolve_material_bind_group(batch.material.textures);
                                    if bound_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_mat_bg = Some(target_bg);
                                        stats.material_bind_group_switches += 1;
                                    }
                                }
                                let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "InstancedBatch3d.mesh",
                                        detail: format!("unknown mesh slot {}", batch.mesh_index),
                                    }
                                })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                                stats.transparent_draws += 1;
                                stats.instanced_batches_drawn += 1;
                                stats.instanced_instances_drawn = stats
                                    .instanced_instances_drawn
                                    .saturating_add(batch.visible_count);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            return Ok(stats);
        }
        self.shared_depth_cached = None;

        // Full prep + shadow/cluster passes for `OpaqueAndMask`, `All`, or standalone `Transparent`:
        let aspect = vp_w_f / vp_h_f.max(1.0);
        let is_perspective = matches!(scene.projection, ProjectionMode3d::Perspective);
        let (near, far) = scene.camera.safe_clip_planes();
        let (tan_x, tan_y) = scene.camera.frustum_tangents(aspect);
        let view = scene.camera.view_matrix_camera_relative();
        let view_proj = scene
            .camera
            .view_proj_camera_relative_with_projection(aspect, scene.projection);
        let light_view_projs_4 = scene
            .sun
            .csm_4_view_projs_camera_relative(&scene.camera, self.shadow_tile_dim);

        let stylized_params = scene_stylized_params_3d(scene);
        let lamp_scale = stylized_params.0;
        let scale_lamp = |v: f32| -> f32 { if lamp_scale == 1.0 { v } else { v * lamp_scale } };

        let mut light_table = PointLightTable3d::default();
        let max_lights = usize::try_from(MAX_POINT_LIGHTS_3D).unwrap_or(32);
        let mut light_cursor = 0usize;
        let mut point_shadow_table = PointShadowTable3d::default();
        let mut point_shadow_slots_used = 0usize;
        let point_texel_u = 0.5
            / f32::from(u16::try_from(self.point_shadow_tile_dim.saturating_mul(3)).unwrap_or(768));
        let max_point_shadows = usize::try_from(MAX_SHADOW_POINT_LIGHTS_3D).unwrap_or(2);
        for pl in &scene.point_lights {
            if light_cursor >= max_lights {
                break;
            }
            let rel = scene.camera.relative_position(pl.position_world);
            let mut packed = PointLightGpu3d::point(
                [rel.x, rel.y, rel.z],
                pl.radius,
                pl.color,
                scale_lamp(pl.intensity),
            );
            if pl.casts_shadow && point_shadow_slots_used < max_point_shadows {
                let slot = point_shadow_slots_used;
                let (p_near, p_far) = point_light_shadow_clip_planes(pl.radius);
                point_shadow_table.pos_range[slot] = [rel.x, rel.y, rel.z, p_far];
                point_shadow_table.params[slot] = [
                    1.0,
                    pl.shadow_bias.clamp(0.0002, 0.05),
                    p_near,
                    point_texel_u,
                ];
                let face_mats = point_light_cube_face_view_projs(pl, &scene.camera);
                for (face_i, vp_face) in face_mats.iter().enumerate() {
                    let tile_idx = slot * 6 + face_i;
                    let face_u = PointShadowFaceUniform3d {
                        view_proj: vp_face.to_cols_array_2d(),
                    };
                    gpu.write_buffer(
                        self.point_shadow_face_bufs[tile_idx],
                        0,
                        bytemuck::bytes_of(&face_u),
                    )?;
                }
                packed.spot_params[2] = f32::from(u8::try_from(slot + 1).unwrap_or(1));
                point_shadow_slots_used += 1;
            }
            light_table.items[light_cursor] = packed;
            light_cursor += 1;
        }
        let point_shadow_lights_active = u32::try_from(point_shadow_slots_used).unwrap_or(0);
        gpu.write_buffer(
            self.point_shadow_table_buf,
            0,
            bytemuck::bytes_of(&point_shadow_table),
        )?;

        let mut spot_shadow_table = SpotShadowTable3d::default();
        let mut spot_shadow_slots_used = 0usize;
        let spot_texel_half =
            0.5 / f32::from(u16::try_from(self.spot_shadow_tile_dim).unwrap_or(256));
        let max_spot_shadows = usize::try_from(MAX_SHADOW_SPOT_LIGHTS_3D).unwrap_or(4);
        for sl in &scene.spot_lights {
            if light_cursor >= max_lights {
                break;
            }
            let rel = scene.camera.relative_position(sl.position_world);
            let mut packed = PointLightGpu3d::spot(
                [rel.x, rel.y, rel.z],
                sl.direction,
                sl.range,
                sl.color,
                scale_lamp(sl.intensity),
                sl.inner_angle_rad,
                sl.outer_angle_rad,
            );
            if sl.casts_shadow && spot_shadow_slots_used < max_spot_shadows {
                let slot = spot_shadow_slots_used;
                let vp_spot = spot_light_view_proj_camera_relative(sl, &scene.camera);
                spot_shadow_table.view_projs[slot] = vp_spot.to_cols_array_2d();
                spot_shadow_table.params[slot] = [
                    1.0,
                    sl.shadow_bias.clamp(0.0002, 0.05),
                    spot_texel_half,
                    0.0,
                ];
                packed.spot_params[2] = f32::from(u8::try_from(slot + 1).unwrap_or(1));
                spot_shadow_slots_used += 1;
            }
            light_table.items[light_cursor] = packed;
            light_cursor += 1;
        }
        let spot_shadow_lights_active = u32::try_from(spot_shadow_slots_used).unwrap_or(0);
        gpu.write_buffer(
            self.spot_shadow_table_buf,
            0,
            bytemuck::bytes_of(&spot_shadow_table),
        )?;
        let active_light_usize = light_cursor;
        let active_point_lights = u32::try_from(active_light_usize).unwrap_or(0);
        gpu.write_buffer(self.light_table_buf, 0, bytemuck::bytes_of(&light_table))?;

        let frustum_planes = FrustumPlanes3d::from_view_proj(view_proj);
        let max_objs = usize::try_from(MAX_OBJECTS_3D).unwrap_or(64);
        let active_item_count = scene.items.len().min(max_objs);
        let active_items_u32 = u32::try_from(active_item_count).unwrap_or(0);
        let mut object_table = ObjectTable3d::default();
        let mut cull_objects = CullObjectTable3d::default();
        let mut regular_instances = Vec::with_capacity(active_item_count);
        let mut item_mirrored = Vec::with_capacity(active_item_count);
        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
            let mesh = self
                .meshes
                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "DrawItem3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                })?;
            let model: Mat4 = scene.item_model_matrix_camera_relative(i);
            item_mirrored.push(is_model_mirrored_3d(model));
            cull_objects.items[i] = CullObjectGpu3d {
                sphere_center_radius: item_cull_bounding_sphere_3d(
                    mesh,
                    model,
                    item.skin_joint_base,
                    &scene.skin_palette,
                ),
                index_count: mesh.index_count,
                has_outline: u32::from(item.material.has_cel_outline()),
                _pad0: 0,
                _pad1: 0,
            };
            object_table.items[i] = self.pack_object_uniform(
                model,
                item.material,
                item.skin_joint_base,
                scene.camera.position_world,
                stylized_params,
            );
            regular_instances.push(InstanceGpu3d::regular(u32::try_from(i).unwrap_or(0)));
        }

        struct LocalPreparedBatch {
            mesh_index: usize,
            material: Material3d,
            mirrored: bool,
            casts_shadow: bool,
            shadow_slice: Option<engine_gpu::RingSlice>,
            shadow_count: u32,
            visible_slice: Option<engine_gpu::RingSlice>,
            visible_count: u32,
        }

        self.instance_ring.begin_frame();
        let instance_slice = if !regular_instances.is_empty() {
            Some(
                self.instance_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&regular_instances))?,
            )
        } else {
            None
        };

        let mut prepared_batches = Vec::with_capacity(scene.instanced_batches.len());
        let mut instanced_instances_culled = 0u32;
        let mut next_obj_slot = active_item_count;
        for (batch_idx, batch) in scene.instanced_batches.iter().enumerate() {
            let mesh_index = usize::try_from(batch.mesh.0).unwrap_or(usize::MAX);
            let mesh = self
                .meshes
                .get(mesh_index)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "InstancedBatch3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", batch.mesh.0),
                })?;
            if batch.instances.is_empty() || next_obj_slot >= max_objs {
                continue;
            }
            let obj_slot_u32 = u32::try_from(next_obj_slot).unwrap_or(0);
            object_table.items[next_obj_slot] = self.pack_object_uniform(
                Mat4::IDENTITY,
                batch.material,
                None,
                scene.camera.position_world,
                stylized_params,
            );
            next_obj_slot += 1;

            let batch_idx_u32 = u32::try_from(batch_idx).unwrap_or(0);
            let is_transparent = matches!(batch.material.alpha_mode, AlphaMode3d::Blend);
            let mut shadow_ccw: Vec<InstanceGpu3d> = Vec::new();
            let mut shadow_cw: Vec<InstanceGpu3d> = Vec::new();
            let mut visible_ccw: Vec<(InstanceGpu3d, f32)> = Vec::new();
            let mut visible_cw: Vec<(InstanceGpu3d, f32)> = Vec::new();
            for (inst_idx, inst) in batch.instances.iter().enumerate() {
                let model = scene.batch_instance_model_matrix_camera_relative(batch_idx, inst_idx);
                let mirrored = is_model_mirrored_3d(model);
                let inst_idx_u32 = u32::try_from(inst_idx).unwrap_or(0);
                let rec = InstanceGpu3d::batched_with_pick_id_and_selection(
                    obj_slot_u32,
                    batch_idx_u32,
                    inst_idx_u32,
                    model,
                    inst.tint,
                    scene
                        .selection
                        .is_instance_selected(batch_idx_u32, inst_idx_u32),
                );
                if batch.casts_shadow {
                    if mirrored {
                        shadow_cw.push(rec);
                    } else {
                        shadow_ccw.push(rec);
                    }
                }
                let sphere = world_bounding_sphere_from_model(
                    mesh.local_bound_center,
                    mesh.local_bound_radius,
                    model,
                    false,
                );
                if frustum_planes.sphere_visible([sphere[0], sphere[1], sphere[2]], sphere[3]) {
                    let dist_sq = if is_transparent {
                        transparent_sort_depth_3d(
                            &scene.camera,
                            scene.projection,
                            inst.position_world,
                        )
                    } else {
                        0.0
                    };
                    if mirrored {
                        visible_cw.push((rec, dist_sq));
                    } else {
                        visible_ccw.push((rec, dist_sq));
                    }
                } else {
                    instanced_instances_culled = instanced_instances_culled.saturating_add(1);
                }
            }
            for (mirrored, mut vis_dist, shd_recs) in [
                (false, visible_ccw, shadow_ccw),
                (true, visible_cw, shadow_cw),
            ] {
                if vis_dist.is_empty() && shd_recs.is_empty() {
                    continue;
                }
                if is_transparent {
                    vis_dist.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
                let vis_recs: Vec<InstanceGpu3d> = vis_dist.into_iter().map(|(r, _)| r).collect();
                let visible_count = u32::try_from(vis_recs.len()).unwrap_or(0);
                let shadow_count = u32::try_from(shd_recs.len()).unwrap_or(0);
                let visible_slice = if !vis_recs.is_empty() {
                    Some(
                        self.instance_ring
                            .write_bytes(gpu, bytemuck::cast_slice(&vis_recs))?,
                    )
                } else {
                    None
                };
                let shadow_slice = if batch.casts_shadow && !shd_recs.is_empty() {
                    Some(
                        self.instance_ring
                            .write_bytes(gpu, bytemuck::cast_slice(&shd_recs))?,
                    )
                } else {
                    None
                };
                prepared_batches.push(LocalPreparedBatch {
                    mesh_index,
                    material: batch.material,
                    mirrored,
                    casts_shadow: batch.casts_shadow,
                    shadow_slice,
                    shadow_count,
                    visible_slice,
                    visible_count,
                });
            }
        }

        struct LocalDebrisPlan {
            buckets: [DebrisDrawBucket3d; MAX_DEBRIS_BUCKETS_3D],
            bucket_count: usize,
            mat_materials: [Material3d; 8],
            mat_lod0_mesh: [usize; 8],
            mat_lod1_mesh: [usize; 8],
            mat_count: usize,
            shadow_cascade_count: usize,
            visible_buf: BufferHandle,
            shadow_buf: BufferHandle,
        }
        let mut debris_report = DebrisPrepareReport3d::default();
        let mut debris_plan: Option<LocalDebrisPlan> = None;
        if let Some((pool, materials, chunks, budget)) = debris
            && budget.enabled
            && !chunks.is_empty()
            && !materials.is_empty()
        {
            let max_debris_mats = usize::try_from(MAX_DEBRIS_MATERIAL_SLOTS_3D).unwrap_or(8);
            let avail_slots = max_objs.saturating_sub(next_obj_slot);
            let mat_count = materials.len().min(max_debris_mats).min(avail_slots);
            if mat_count > 0 {
                let debris_obj_slot_base = next_obj_slot;
                let debris_obj_slot_base_u32 = u32::try_from(debris_obj_slot_base).unwrap_or(0);
                let mut mat_materials = [Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.8); 8];
                let mut mat_lod0_mesh = [0usize; 8];
                let mut mat_lod1_mesh = [0usize; 8];
                for (m_idx, entry) in materials[..mat_count].iter().enumerate() {
                    let lod0_idx = usize::try_from(entry.lod0_mesh.0).unwrap_or(usize::MAX);
                    if lod0_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod0_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod0_mesh.0),
                        });
                    }
                    let lod1_idx = usize::try_from(entry.lod1_mesh.0).unwrap_or(usize::MAX);
                    if lod1_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod1_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod1_mesh.0),
                        });
                    }
                    mat_materials[m_idx] = entry.material;
                    mat_lod0_mesh[m_idx] = lod0_idx;
                    mat_lod1_mesh[m_idx] = lod1_idx;
                    object_table.items[debris_obj_slot_base + m_idx] = self.pack_object_uniform(
                        Mat4::IDENTITY,
                        entry.material,
                        None,
                        scene.camera.position_world,
                        stylized_params,
                    );
                }
                debris_report = pool.prepare_frame_with_selection(
                    &scene.camera,
                    &frustum_planes,
                    mat_count,
                    chunks,
                    budget,
                    debris_obj_slot_base_u32,
                    scene.selection.enabled.then_some(&scene.selection),
                );
                if !pool.visible_instances().is_empty() || !pool.shadow_instances().is_empty() {
                    self.ensure_debris_resources(gpu)?;
                    let deb = self
                        .debris3d
                        .as_ref()
                        .expect("debris3d persistent GPU buffers initialized");
                    if !pool.visible_instances().is_empty() {
                        gpu.write_buffer(
                            deb.visible_instance_buf,
                            0,
                            bytemuck::cast_slice(pool.visible_instances()),
                        )?;
                    }
                    if !pool.shadow_instances().is_empty() {
                        gpu.write_buffer(
                            deb.shadow_instance_buf,
                            0,
                            bytemuck::cast_slice(pool.shadow_instances()),
                        )?;
                    }
                    debris_plan = Some(LocalDebrisPlan {
                        buckets: *pool.buckets(),
                        bucket_count: (mat_count * 2).min(MAX_DEBRIS_BUCKETS_3D),
                        mat_materials,
                        mat_lod0_mesh,
                        mat_lod1_mesh,
                        mat_count,
                        shadow_cascade_count: usize::try_from(budget.shadow_cascade_count.min(4))
                            .unwrap_or(0),
                        visible_buf: deb.visible_instance_buf,
                        shadow_buf: deb.shadow_instance_buf,
                    });
                }
            }
        }

        gpu.write_buffer(self.object_table_buf, 0, bytemuck::bytes_of(&object_table))?;
        gpu.write_buffer(
            self.skin_palette_buf,
            0,
            bytemuck::bytes_of(&scene.skin_palette),
        )?;

        let shadows_enabled = self.config.enable_shadows
            && matches!(
                self.compiled_plan
                    .feature_statuses
                    .get("directional_shadow_3d"),
                Some(FeatureStatus::Active)
            );
        let sun_dir: Vec3 = scene.sun.normalized_direction();
        let shadow_texel = 1.0 / f32::from(u16::try_from(self.shadow_tile_dim).unwrap_or(512));
        let mut sh_probe = scene.custom_sh_irradiance.unwrap_or_else(|| {
            if scene.sky_atmosphere.enabled {
                scene.sky_atmosphere.compute_sh_irradiance()
            } else {
                ShIrradianceL2::from_sky(
                    scene.sky_zenith,
                    scene.sky_horizon,
                    scene.ground_ambient,
                    scene.sun.direction_to_light,
                    scene.sun.color,
                    0.35,
                )
            }
        });
        // Pack inline LDR tonemap + sRGB + lamp_share + viewport offset parameters into unused `.w` lanes:
        sh_probe.coeffs[0][3] = clean_f32_3d(scene.exposure, 1.0, 0.01, 1.0e4);
        sh_probe.coeffs[1][3] = scene.tonemap_mode.as_f32();
        sh_probe.coeffs[2][3] = if color_fmt.is_srgb() { 0.0 } else { 1.0 };
        sh_probe.coeffs[3][3] = if target.lamp_share.is_some() {
            1.0
        } else {
            0.0
        };
        sh_probe.coeffs[4][3] = vp_x_f;
        sh_probe.coeffs[5][3] = vp_y_f;

        let csm_splits = scene.sun.csm_4_splits();
        let frame_u = FrameUniform3d {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            light_view_projs: [
                light_view_projs_4[0].to_cols_array_2d(),
                light_view_projs_4[1].to_cols_array_2d(),
                light_view_projs_4[2].to_cols_array_2d(),
                light_view_projs_4[3].to_cols_array_2d(),
            ],
            sun_dir_intensity: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                scene.sun.intensity.max(0.0),
            ],
            sun_color_shadow: [
                scene.sun.color[0],
                scene.sun.color[1],
                scene.sun.color[2],
                if shadows_enabled { 1.0 } else { 0.0 },
            ],
            sky_horizon_near: [
                scene.sky_horizon[0],
                scene.sky_horizon[1],
                scene.sky_horizon[2],
                near,
            ],
            sky_zenith_far: [
                scene.sky_zenith[0],
                scene.sky_zenith[1],
                scene.sky_zenith[2],
                far,
            ],
            ground_ambient_hdr_scale: [
                scene.ground_ambient[0],
                scene.ground_ambient[1],
                scene.ground_ambient[2],
                self.hdr_encode_scale,
            ],
            viewport_cluster: [vp_w_f, vp_h_f, (far / near).ln(), shadow_texel],
            counts: [active_point_lights, CLUSTER_X, CLUSTER_Y, CLUSTER_Z],
            debug_params: {
                let (proj_f, sx, sz) = match scene.projection {
                    ProjectionMode3d::Perspective => (0.0, 0.0, 0.0),
                    ProjectionMode3d::Orthographic { .. } => (1.0, 0.0, 0.0),
                    ProjectionMode3d::Oblique2p5d { .. } => {
                        let (_, _, f_north) = scene.camera.oblique_ground_frame();
                        let s_south = -f_north;
                        (2.0, s_south.x, s_south.z)
                    }
                };
                [scene.debug_view.as_f32(), proj_f, sx, sz]
            },
            csm_params: csm_splits,
            sh_irradiance: sh_probe.coeffs,
            fog_color_density: [
                clean_f32_3d(scene.fog.color[0], 0.5, 0.0, 16.0),
                clean_f32_3d(scene.fog.color[1], 0.6, 0.0, 16.0),
                clean_f32_3d(scene.fog.color[2], 0.7, 0.0, 16.0),
                if scene.fog.enabled {
                    clean_f32_3d(scene.fog.density, 0.0, 0.0, 64.0)
                } else {
                    0.0
                },
            ],
            fog_params: [
                clean_f32_3d(scene.fog.start_distance, 0.0, 0.0, 1.0e6),
                f64_to_f32_camera_rel(
                    if scene.fog.height_base_world.is_finite()
                        && scene.camera.position_world[1].is_finite()
                    {
                        scene.fog.height_base_world - scene.camera.position_world[1]
                    } else {
                        0.0
                    },
                ),
                clean_f32_3d(scene.fog.height_falloff, 0.0, 0.0, 64.0),
                clean_f32_3d(scene.fog.max_opacity, 1.0, 0.0, 1.0),
            ],
            fog_sun_scatter: [
                clean_f32_3d(scene.fog.sun_inscatter_color[0], 1.0, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_color[1], 0.9, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_color[2], 0.7, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_strength, 0.0, 0.0, 64.0),
            ],
        };
        gpu.write_buffer(self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u))?;

        if let Some(compute) = &self.compute_clusters {
            let (cull_view, cull_frustum, proj_mode_code) = scene
                .camera
                .cluster_cull_inputs_with_projection(aspect, scene.projection);
            let cull_u = ClusterCullUniform3d {
                view: cull_view.to_cols_array_2d(),
                frustum: cull_frustum,
                counts: [
                    active_point_lights | (proj_mode_code << 16),
                    CLUSTER_X,
                    CLUSTER_Y,
                    CLUSTER_Z,
                ],
            };
            gpu.write_buffer(compute.cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u))?;
        } else {
            let masks = if is_perspective {
                assign_clusters_cpu(
                    view,
                    near,
                    far,
                    tan_x,
                    tan_y,
                    &light_table.items[..active_light_usize],
                )
            } else {
                assign_clusters_cpu_with_projection(
                    &scene.camera,
                    aspect,
                    scene.projection,
                    &light_table.items[..active_light_usize],
                )
            };
            gpu.write_buffer(self.cluster_masks_buf, 0, bytemuck::bytes_of(&masks))?;
        }

        let cpu_cull_batch = cull_objects_cpu(&frustum_planes, &cull_objects, active_items_u32);
        let cpu_culled_items = active_items_u32
            .saturating_sub(cpu_cull_batch.visible_forward_count(active_item_count));

        let mut transparent_order: Vec<(usize, f32)> = scene.items[..active_item_count]
            .iter()
            .enumerate()
            .filter(|(_, item)| matches!(item.material.alpha_mode, AlphaMode3d::Blend))
            .map(|(i, item)| {
                (
                    i,
                    transparent_sort_depth_3d(&scene.camera, scene.projection, item.position_world),
                )
            })
            .collect();
        transparent_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let any_shadow_pass_active =
            shadows_enabled || spot_shadow_lights_active > 0 || point_shadow_lights_active > 0;
        let has_cutout_shadow_caster = any_shadow_pass_active
            && (scene.items[..active_item_count].iter().any(|it| {
                it.casts_shadow && matches!(it.material.alpha_mode, AlphaMode3d::Mask { .. })
            }) || prepared_batches.iter().any(|b| {
                b.casts_shadow
                    && b.shadow_count > 0
                    && matches!(b.material.alpha_mode, AlphaMode3d::Mask { .. })
            }) || debris_plan.as_ref().is_some_and(|dp| {
                dp.buckets[..dp.bucket_count].iter().any(|bk| {
                    bk.shadow_count > 0
                        && usize::from(bk.material_slot) < dp.mat_count
                        && matches!(
                            dp.mat_materials[usize::from(bk.material_slot)].alpha_mode,
                            AlphaMode3d::Mask { .. }
                        )
                })
            }));
        if has_cutout_shadow_caster {
            self.ensure_cutout_shadow_pipelines(gpu)?;
        }

        let mut shadow_draws = 0u32;
        let mut spot_shadow_draws = 0u32;
        let mut point_shadow_draws = 0u32;
        let mut debris_shadow_draws = 0u32;

        if shadows_enabled {
            let tile_u = self.shadow_tile_dim;
            let tile_f = dim_u32_to_f32_3d(tile_u);
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shared_depth_shadow_csm_3d".to_owned(),
                    color_attachments: Vec::new(),
                    depth_attachment: Some(DepthAttachment::clear(self.shadow_depth_tex, 1.0)),
                },
                |pass| {
                    let mut active_pipe = self.shadow_pipeline;
                    let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                    pass.set_pipeline(active_pipe)?;
                    pass.set_bind_group(1, self.object_bg)?;
                    for (cascade_idx, cascade_bg) in self.shadow_bgs.into_iter().enumerate() {
                        let col_u = u32::try_from(cascade_idx & 1).unwrap_or(0);
                        let row_u = u32::try_from(cascade_idx >> 1).unwrap_or(0);
                        let x_u = col_u.saturating_mul(tile_u);
                        let y_u = row_u.saturating_mul(tile_u);
                        let x_f = if col_u == 0 { 0.0 } else { tile_f };
                        let y_f = if row_u == 0 { 0.0 } else { tile_f };
                        pass.set_viewport(x_f, y_f, tile_f, tile_f, 0.0, 1.0);
                        pass.set_scissor_rect(x_u, y_u, tile_u, tile_u);
                        pass.set_bind_group(0, cascade_bg)?;
                        if let Some(ring_slice) = instance_slice {
                            for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                                if !item.casts_shadow
                                    || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                                {
                                    continue;
                                }
                                let is_mask =
                                    matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.csm_pipeline,
                                        cpipes.csm_double_sided_pipeline,
                                        cpipes.csm_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.shadow_pipeline,
                                        self.shadow_double_sided_pipeline,
                                        self.shadow_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(item.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self
                                    .meshes
                                    .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                    .ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "DrawItem3d.mesh",
                                        detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                    })?;
                                let inst_off = ring_slice
                                    .offset
                                    .checked_add(
                                        u64::try_from(i)
                                            .unwrap_or(0)
                                            .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                    )
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_depth_shadow::instance_offset",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    ring_slice.buffer,
                                    inst_off,
                                    Some(INSTANCE_GPU_3D_STRIDE),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                                shadow_draws += 1;
                            }
                        }
                        for batch in &prepared_batches {
                            if !batch.casts_shadow
                                || batch.shadow_count == 0
                                || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            if let Some(slice) = batch.shadow_slice {
                                let is_mask =
                                    matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.csm_pipeline,
                                        cpipes.csm_double_sided_pipeline,
                                        cpipes.csm_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.shadow_pipeline,
                                        self.shadow_double_sided_pipeline,
                                        self.shadow_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(batch.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "InstancedBatch3d.mesh",
                                        detail: format!("unknown mesh slot {}", batch.mesh_index),
                                    }
                                })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                                shadow_draws += 1;
                            }
                        }
                        if let Some(ref dplan) = debris_plan
                            && cascade_idx < dplan.shadow_cascade_count
                        {
                            for bucket in &dplan.buckets[..dplan.bucket_count] {
                                if bucket.shadow_count == 0 {
                                    continue;
                                }
                                let m_idx = usize::from(bucket.material_slot);
                                if m_idx >= dplan.mat_count {
                                    continue;
                                }
                                let mat = dplan.mat_materials[m_idx];
                                if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                    continue;
                                }
                                let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    if mat.double_sided {
                                        cpipes.csm_double_sided_pipeline
                                    } else {
                                        cpipes.csm_pipeline
                                    }
                                } else if mat.double_sided {
                                    self.shadow_double_sided_pipeline
                                } else {
                                    self.shadow_pipeline
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg = self.resolve_material_bind_group(mat.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh_idx = if bucket.lod == 0 {
                                    dplan.mat_lod0_mesh[m_idx]
                                } else {
                                    dplan.mat_lod1_mesh[m_idx]
                                };
                                let mesh = self.meshes.get(mesh_idx).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "DebrisMaterialEntry3d.mesh",
                                        detail: format!("unknown mesh slot {mesh_idx}"),
                                    }
                                })?;
                                let byte_off = u64::from(bucket.shadow_offset)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_shadow::offset",
                                    })?;
                                let byte_len = u64::from(bucket.shadow_count)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_shadow::size",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    dplan.shadow_buf,
                                    byte_off,
                                    Some(byte_len),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                                shadow_draws += 1;
                                debris_shadow_draws += 1;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }

        if spot_shadow_lights_active > 0 {
            let stile_u = self.spot_shadow_tile_dim;
            let stile_f = f32::from(u16::try_from(stile_u).unwrap_or(256));
            let active_slots = usize::try_from(spot_shadow_lights_active).unwrap_or(0);
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shared_depth_spot_shadow_3d".to_owned(),
                    color_attachments: Vec::new(),
                    depth_attachment: Some(DepthAttachment::clear(self.spot_shadow_depth_tex, 1.0)),
                },
                |pass| {
                    let mut active_pipe = self.spot_shadow_pipeline;
                    let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                    pass.set_pipeline(active_pipe)?;
                    pass.set_bind_group(1, self.object_bg)?;
                    for (slot_idx, &slot_bg) in
                        self.spot_shadow_bgs[..active_slots].iter().enumerate()
                    {
                        let col_u = u32::try_from(slot_idx & 1).unwrap_or(0);
                        let row_u = u32::try_from(slot_idx >> 1).unwrap_or(0);
                        let x_u = col_u.saturating_mul(stile_u);
                        let y_u = row_u.saturating_mul(stile_u);
                        let x_f = if col_u == 0 { 0.0 } else { stile_f };
                        let y_f = if row_u == 0 { 0.0 } else { stile_f };
                        pass.set_viewport(x_f, y_f, stile_f, stile_f, 0.0, 1.0);
                        pass.set_scissor_rect(x_u, y_u, stile_u, stile_u);
                        pass.set_bind_group(0, slot_bg)?;
                        if let Some(ring_slice) = instance_slice {
                            for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                                if !item.casts_shadow
                                    || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                                {
                                    continue;
                                }
                                let is_mask =
                                    matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.spot_pipeline,
                                        cpipes.spot_double_sided_pipeline,
                                        cpipes.spot_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.spot_shadow_pipeline,
                                        self.spot_shadow_double_sided_pipeline,
                                        self.spot_shadow_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(item.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self
                                    .meshes
                                    .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                    .ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "DrawItem3d.mesh",
                                        detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                    })?;
                                let inst_off = ring_slice
                                    .offset
                                    .checked_add(
                                        u64::try_from(i)
                                            .unwrap_or(0)
                                            .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                    )
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_spot_shadow::instance_offset",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    ring_slice.buffer,
                                    inst_off,
                                    Some(INSTANCE_GPU_3D_STRIDE),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                                spot_shadow_draws += 1;
                            }
                        }
                        for batch in &prepared_batches {
                            if !batch.casts_shadow
                                || batch.shadow_count == 0
                                || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            if let Some(slice) = batch.shadow_slice {
                                let is_mask =
                                    matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.spot_pipeline,
                                        cpipes.spot_double_sided_pipeline,
                                        cpipes.spot_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.spot_shadow_pipeline,
                                        self.spot_shadow_double_sided_pipeline,
                                        self.spot_shadow_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(batch.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "InstancedBatch3d.mesh",
                                        detail: format!("unknown mesh slot {}", batch.mesh_index),
                                    }
                                })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                                spot_shadow_draws += 1;
                            }
                        }
                        if let Some(ref dplan) = debris_plan {
                            for bucket in &dplan.buckets[..dplan.bucket_count] {
                                if bucket.shadow_count == 0 {
                                    continue;
                                }
                                let m_idx = usize::from(bucket.material_slot);
                                if m_idx >= dplan.mat_count {
                                    continue;
                                }
                                let mat = dplan.mat_materials[m_idx];
                                if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                    continue;
                                }
                                let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    if mat.double_sided {
                                        cpipes.spot_double_sided_pipeline
                                    } else {
                                        cpipes.spot_pipeline
                                    }
                                } else if mat.double_sided {
                                    self.spot_shadow_double_sided_pipeline
                                } else {
                                    self.spot_shadow_pipeline
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg = self.resolve_material_bind_group(mat.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh_idx = if bucket.lod == 0 {
                                    dplan.mat_lod0_mesh[m_idx]
                                } else {
                                    dplan.mat_lod1_mesh[m_idx]
                                };
                                let mesh = self.meshes.get(mesh_idx).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "DebrisMaterialEntry3d.mesh",
                                        detail: format!("unknown mesh slot {mesh_idx}"),
                                    }
                                })?;
                                let byte_off = u64::from(bucket.shadow_offset)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_spot_shadow::offset",
                                    })?;
                                let byte_len = u64::from(bucket.shadow_count)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_spot_shadow::size",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    dplan.shadow_buf,
                                    byte_off,
                                    Some(byte_len),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                                spot_shadow_draws += 1;
                                debris_shadow_draws += 1;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }

        if point_shadow_lights_active > 0 {
            let ptile_u = self.point_shadow_tile_dim;
            let ptile_f = f32::from(u16::try_from(ptile_u).unwrap_or(256));
            let active_tiles = usize::try_from(point_shadow_lights_active).unwrap_or(0) * 6;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shared_depth_point_shadow_3d".to_owned(),
                    color_attachments: Vec::new(),
                    depth_attachment: Some(DepthAttachment::clear(
                        self.point_shadow_depth_tex,
                        1.0,
                    )),
                },
                |pass| {
                    let mut active_pipe = self.point_shadow_pipeline;
                    let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                    pass.set_pipeline(active_pipe)?;
                    pass.set_bind_group(1, self.object_bg)?;
                    for (tile_idx, &tile_bg) in
                        self.point_shadow_bgs[..active_tiles].iter().enumerate()
                    {
                        let col_u = u32::try_from(tile_idx % 3).unwrap_or(0);
                        let row_u = u32::try_from(tile_idx / 3).unwrap_or(0);
                        let x_u = col_u.saturating_mul(ptile_u);
                        let y_u = row_u.saturating_mul(ptile_u);
                        #[allow(clippy::cast_precision_loss)]
                        let (x_f, y_f) = ((col_u as f32) * ptile_f, (row_u as f32) * ptile_f);
                        pass.set_viewport(x_f, y_f, ptile_f, ptile_f, 0.0, 1.0);
                        pass.set_scissor_rect(x_u, y_u, ptile_u, ptile_u);
                        pass.set_bind_group(0, tile_bg)?;
                        if let Some(ring_slice) = instance_slice {
                            for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                                if !item.casts_shadow
                                    || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                                {
                                    continue;
                                }
                                let is_mask =
                                    matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.point_pipeline,
                                        cpipes.point_double_sided_pipeline,
                                        cpipes.point_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.point_shadow_pipeline,
                                        self.point_shadow_double_sided_pipeline,
                                        self.point_shadow_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(item.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self
                                    .meshes
                                    .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                    .ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "DrawItem3d.mesh",
                                        detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                    })?;
                                let inst_off = ring_slice
                                    .offset
                                    .checked_add(
                                        u64::try_from(i)
                                            .unwrap_or(0)
                                            .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                    )
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_point_shadow::instance_offset",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    ring_slice.buffer,
                                    inst_off,
                                    Some(INSTANCE_GPU_3D_STRIDE),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                                point_shadow_draws += 1;
                            }
                        }
                        for batch in &prepared_batches {
                            if !batch.casts_shadow
                                || batch.shadow_count == 0
                                || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            if let Some(slice) = batch.shadow_slice {
                                let is_mask =
                                    matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.point_pipeline,
                                        cpipes.point_double_sided_pipeline,
                                        cpipes.point_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.point_shadow_pipeline,
                                        self.point_shadow_double_sided_pipeline,
                                        self.point_shadow_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(batch.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "InstancedBatch3d.mesh",
                                        detail: format!("unknown mesh slot {}", batch.mesh_index),
                                    }
                                })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                                point_shadow_draws += 1;
                            }
                        }
                        if let Some(ref dplan) = debris_plan {
                            for bucket in &dplan.buckets[..dplan.bucket_count] {
                                if bucket.shadow_count == 0 {
                                    continue;
                                }
                                let m_idx = usize::from(bucket.material_slot);
                                if m_idx >= dplan.mat_count {
                                    continue;
                                }
                                let mat = dplan.mat_materials[m_idx];
                                if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                    continue;
                                }
                                let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    if mat.double_sided {
                                        cpipes.point_double_sided_pipeline
                                    } else {
                                        cpipes.point_pipeline
                                    }
                                } else if mat.double_sided {
                                    self.point_shadow_double_sided_pipeline
                                } else {
                                    self.point_shadow_pipeline
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg = self.resolve_material_bind_group(mat.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh_idx = if bucket.lod == 0 {
                                    dplan.mat_lod0_mesh[m_idx]
                                } else {
                                    dplan.mat_lod1_mesh[m_idx]
                                };
                                let mesh = self.meshes.get(mesh_idx).ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "DebrisMaterialEntry3d.mesh",
                                        detail: format!("unknown mesh slot {mesh_idx}"),
                                    }
                                })?;
                                let byte_off = u64::from(bucket.shadow_offset)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_point_shadow::offset",
                                    })?;
                                let byte_len = u64::from(bucket.shadow_count)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "shared_debris_point_shadow::size",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    dplan.shadow_buf,
                                    byte_off,
                                    Some(byte_len),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                                point_shadow_draws += 1;
                                debris_shadow_draws += 1;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }

        if let Some(compute) = &self.compute_clusters {
            enc.compute_pass(gpu, "shared_depth_cluster_cull_3d", |cpass| {
                cpass.set_pipeline(compute.cull_pipeline)?;
                cpass.set_bind_group(0, compute.cull_bg)?;
                cpass.dispatch(1, 1, 1)?;
                Ok(())
            })?;
        }

        if let Some(ssao) = &self.ssao {
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shared_depth_ssao_neutral_clear_3d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        ssao.ping_tex,
                        ClearColor {
                            r: 1.0,
                            g: 1.0,
                            b: 1.0,
                            a: 1.0,
                        },
                    )],
                    depth_attachment: None,
                },
                |_| Ok(()),
            )?;
        }

        let mut forward_draws = 0u32;
        let mut transparent_draws = 0u32;
        let mut instanced_batches_drawn = 0u32;
        let mut instanced_instances_drawn = 0u32;
        let mut debris_forward_draws = 0u32;
        let mut material_bind_group_switches = 0u32;

        let do_opaque = matches!(
            phase,
            SharedDepthPhase3d::OpaqueAndMask | SharedDepthPhase3d::All
        );
        let do_trans = matches!(
            phase,
            SharedDepthPhase3d::Transparent | SharedDepthPhase3d::All
        );

        let (color_attachments, depth_att) = build_attachments();
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "shared_depth_forward_3d".to_owned(),
                color_attachments,
                depth_attachment: Some(depth_att),
            },
            |pass| {
                pass.set_viewport(vp_x_f, vp_y_f, vp_w_f, vp_h_f, 0.0, 1.0);
                pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
                let mut active_pipe = if do_opaque {
                    pipes.opaque_pipeline
                } else {
                    pipes.trans_pipeline
                };
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, self.forward_bg_scene)?;
                pass.set_bind_group(1, self.object_bg)?;
                let mut bound_mat_bg: Option<BindGroupHandle> = None;
                if self.use_binding_array_materials {
                    let array_bg = self.texture_table.error_binding().bind_group;
                    pass.set_bind_group(2, array_bg)?;
                    bound_mat_bg = Some(array_bg);
                    material_bind_group_switches = 1;
                }

                if do_opaque {
                    if let Some(ring_slice) = instance_slice {
                        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                            if matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                                || cpu_cull_batch.forward[i].instance_count == 0
                            {
                                continue;
                            }
                            let target_pipe = select_4way_pipeline(
                                pipes.opaque_pipeline,
                                pipes.opaque_double_sided_pipeline,
                                pipes.opaque_cw_pipeline,
                                pipes.opaque_double_sided_cw_pipeline,
                                item.material.double_sided,
                                item_mirrored[i],
                            );
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                            }
                            if !self.use_binding_array_materials {
                                let target_bg =
                                    self.resolve_material_bind_group(item.material.textures);
                                if bound_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_mat_bg = Some(target_bg);
                                    material_bind_group_switches += 1;
                                }
                            }
                            let mesh = self
                                .meshes
                                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                .ok_or_else(|| GpuError::InvalidDescriptor {
                                    field: "DrawItem3d.mesh",
                                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                })?;
                            let inst_off = ring_slice
                                .offset
                                .checked_add(
                                    u64::try_from(i)
                                        .unwrap_or(0)
                                        .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                )
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "shared_depth_opaque::instance_offset",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                ring_slice.buffer,
                                inst_off,
                                Some(INSTANCE_GPU_3D_STRIDE),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                            forward_draws += 1;
                        }
                    }
                    for batch in &prepared_batches {
                        if matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            || batch.visible_count == 0
                        {
                            continue;
                        }
                        if let Some(slice) = batch.visible_slice {
                            let target_pipe = select_4way_pipeline(
                                pipes.opaque_pipeline,
                                pipes.opaque_double_sided_pipeline,
                                pipes.opaque_cw_pipeline,
                                pipes.opaque_double_sided_cw_pipeline,
                                batch.material.double_sided,
                                batch.mirrored,
                            );
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                            }
                            if !self.use_binding_array_materials {
                                let target_bg =
                                    self.resolve_material_bind_group(batch.material.textures);
                                if bound_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_mat_bg = Some(target_bg);
                                    material_bind_group_switches += 1;
                                }
                            }
                            let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                GpuError::InvalidDescriptor {
                                    field: "InstancedBatch3d.mesh",
                                    detail: format!("unknown mesh slot {}", batch.mesh_index),
                                }
                            })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                slice.buffer,
                                slice.offset,
                                Some(slice.size_bytes),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                            forward_draws += 1;
                            instanced_batches_drawn += 1;
                            instanced_instances_drawn =
                                instanced_instances_drawn.saturating_add(batch.visible_count);
                        }
                    }
                    if let Some(ref dplan) = debris_plan {
                        for bucket in &dplan.buckets[..dplan.bucket_count] {
                            if bucket.visible_count == 0 {
                                continue;
                            }
                            let m_idx = usize::from(bucket.material_slot);
                            if m_idx >= dplan.mat_count {
                                continue;
                            }
                            let mat = dplan.mat_materials[m_idx];
                            let target_pipe = if mat.double_sided {
                                pipes.opaque_double_sided_pipeline
                            } else {
                                pipes.opaque_pipeline
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                            }
                            if !self.use_binding_array_materials {
                                let target_bg = self.resolve_material_bind_group(mat.textures);
                                if bound_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_mat_bg = Some(target_bg);
                                    material_bind_group_switches += 1;
                                }
                            }
                            let mesh_idx = if bucket.lod == 0 {
                                dplan.mat_lod0_mesh[m_idx]
                            } else {
                                dplan.mat_lod1_mesh[m_idx]
                            };
                            let mesh = self.meshes.get(mesh_idx).ok_or_else(|| {
                                GpuError::InvalidDescriptor {
                                    field: "DebrisMaterialEntry3d.mesh",
                                    detail: format!("unknown mesh slot {mesh_idx}"),
                                }
                            })?;
                            let byte_off = u64::from(bucket.visible_offset)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "shared_debris_forward::offset",
                                })?;
                            let byte_len = u64::from(bucket.visible_count)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "shared_debris_forward::size",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                dplan.visible_buf,
                                byte_off,
                                Some(byte_len),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                            forward_draws += 1;
                            debris_forward_draws += 1;
                        }
                    }
                }

                if do_trans {
                    if let Some(ring_slice) = instance_slice {
                        for &(i, _) in &transparent_order {
                            if cpu_cull_batch.forward[i].instance_count == 0 {
                                continue;
                            }
                            let item = &scene.items[i];
                            let target_pipe = select_4way_pipeline(
                                pipes.trans_pipeline,
                                pipes.trans_double_sided_pipeline,
                                pipes.trans_cw_pipeline,
                                pipes.trans_double_sided_cw_pipeline,
                                item.material.double_sided,
                                item_mirrored[i],
                            );
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                            }
                            if !self.use_binding_array_materials {
                                let target_bg =
                                    self.resolve_material_bind_group(item.material.textures);
                                if bound_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_mat_bg = Some(target_bg);
                                    material_bind_group_switches += 1;
                                }
                            }
                            let mesh = self
                                .meshes
                                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                .ok_or_else(|| GpuError::InvalidDescriptor {
                                    field: "DrawItem3d.mesh",
                                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                })?;
                            let inst_off = ring_slice
                                .offset
                                .checked_add(
                                    u64::try_from(i)
                                        .unwrap_or(0)
                                        .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                )
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "shared_depth_trans::instance_offset",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                ring_slice.buffer,
                                inst_off,
                                Some(INSTANCE_GPU_3D_STRIDE),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                            transparent_draws += 1;
                        }
                    }
                    for batch in &prepared_batches {
                        if !matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            || batch.visible_count == 0
                        {
                            continue;
                        }
                        if let Some(slice) = batch.visible_slice {
                            let target_pipe = select_4way_pipeline(
                                pipes.trans_pipeline,
                                pipes.trans_double_sided_pipeline,
                                pipes.trans_cw_pipeline,
                                pipes.trans_double_sided_cw_pipeline,
                                batch.material.double_sided,
                                batch.mirrored,
                            );
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                            }
                            if !self.use_binding_array_materials {
                                let target_bg =
                                    self.resolve_material_bind_group(batch.material.textures);
                                if bound_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_mat_bg = Some(target_bg);
                                    material_bind_group_switches += 1;
                                }
                            }
                            let mesh = self.meshes.get(batch.mesh_index).ok_or_else(|| {
                                GpuError::InvalidDescriptor {
                                    field: "InstancedBatch3d.mesh",
                                    detail: format!("unknown mesh slot {}", batch.mesh_index),
                                }
                            })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                slice.buffer,
                                slice.offset,
                                Some(slice.size_bytes),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                            transparent_draws += 1;
                            instanced_batches_drawn += 1;
                            instanced_instances_drawn =
                                instanced_instances_drawn.saturating_add(batch.visible_count);
                        }
                    }
                }
                Ok(())
            },
        )?;

        let active_features = self
            .compiled_plan
            .feature_statuses
            .iter()
            .filter_map(|(name, status)| {
                matches!(status, FeatureStatus::Active).then_some(name.clone())
            })
            .collect();

        let stats = Frame3dStats {
            tier: gpu.capabilities().tier,
            resource_table_mode: self.texture_table.mode(),
            msaa_samples: 1,
            used_compute_clusters: self.use_compute_clusters,
            used_gpu_frustum_culling: false,
            used_gpu_hiz_occlusion: false,
            cpu_culled_items,
            shadows_enabled,
            ssao_enabled: false,
            ssr_enabled: false,
            cel_outlines_enabled: false,
            bloom_enabled: false,
            used_hdr_float: false,
            cluster_count: CLUSTER_COUNT,
            active_point_lights,
            shadow_draws,
            spot_shadow_lights_active,
            spot_shadow_draws,
            point_shadow_lights_active,
            point_shadow_draws,
            forward_draws,
            transparent_draws,
            outline_draws: 0,
            instanced_batches_drawn,
            instanced_instances_drawn,
            instanced_instances_culled,
            debug_line_segments_drawn: 0,
            billboard_quads_drawn: 0,
            decals_drawn: 0,
            water_planes_drawn: 0,
            volumetric_light_enabled: false,
            dof_enabled: false,
            fxaa_enabled: false,
            selection_outline_enabled: false,
            color_lut_active: false,
            foliage_instances_drawn: 0,
            foliage_instances_culled: 0,
            debris_structural_drawn: debris_report.structural_drawn,
            debris_rubble_drawn: debris_report.rubble_drawn,
            debris_cosmetic_drawn: debris_report.cosmetic_drawn,
            debris_cosmetic_dropped: debris_report.cosmetic_dropped,
            debris_frustum_culled: debris_report.frustum_culled,
            debris_forward_draws,
            debris_shadow_draws,
            debris_lod0_drawn: debris_report.lod0_drawn,
            debris_lod1_drawn: debris_report.lod1_drawn,
            material_bind_group_switches,
            active_features,
        };

        if phase == SharedDepthPhase3d::OpaqueAndMask {
            let mut template = stats.clone();
            template.forward_draws = 0;
            template.shadow_draws = 0;
            template.spot_shadow_draws = 0;
            template.point_shadow_draws = 0;
            template.debris_forward_draws = 0;
            template.debris_shadow_draws = 0;
            template.instanced_batches_drawn = 0;
            template.instanced_instances_drawn = 0;
            self.shared_depth_cached = Some(SharedDepthCachedFrame3d {
                recovery_epoch: gpu.recovery_epoch(),
                target_color: target.color,
                target_depth: target.depth_stencil,
                scene_signature: cur_scene_sig,
                active_item_count,
                item_mirrored,
                instance_slice,
                prepared_batches: prepared_batches
                    .into_iter()
                    .map(|b| SharedDepthCachedBatch3d {
                        mesh_index: b.mesh_index,
                        material: b.material,
                        mirrored: b.mirrored,
                        visible_slice: b.visible_slice,
                        visible_count: b.visible_count,
                    })
                    .collect(),
                transparent_order,
                cpu_cull_batch,
                stats_template: template,
            });
        }

        Ok(stats)
    }

    fn validate_external_target(
        gpu: &GpuDevice,
        target: ExternalTarget3d,
    ) -> Result<(u32, u32), GpuError> {
        if !matches!(
            target.format,
            TextureFormat::Rgba8Unorm
                | TextureFormat::Rgba8UnormSrgb
                | TextureFormat::Bgra8Unorm
                | TextureFormat::Bgra8UnormSrgb
                | TextureFormat::Rgba16Float
        ) {
            return Err(GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.format",
                detail: format!(
                    "external 3D resolve target requires a renderable color format, got {:?}",
                    target.format
                ),
            });
        }
        let actual_fmt = gpu.texture_format(target.texture)?;
        if actual_fmt != target.format {
            return Err(GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.format",
                detail: format!("expected {:?}, got {:?}", target.format, actual_fmt),
            });
        }
        let (actual_w, actual_h) = gpu.texture_dimensions(target.texture)?;
        if [actual_w, actual_h] != target.target_size_px {
            return Err(GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.target_size_px",
                detail: format!(
                    "expected {}x{}, got {}x{}",
                    target.target_size_px[0], target.target_size_px[1], actual_w, actual_h
                ),
            });
        }
        let [vp_x, vp_y, vp_w, vp_h] = target.viewport_rect_px;
        if vp_w == 0 || vp_h == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.viewport_rect_px",
                detail: format!("viewport width and height must be > 0, got {vp_w}x{vp_h}"),
            });
        }
        let end_x =
            u64::from(vp_x)
                .checked_add(u64::from(vp_w))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "ExternalTarget3d::viewport_rect_px.x",
                })?;
        let end_y =
            u64::from(vp_y)
                .checked_add(u64::from(vp_h))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "ExternalTarget3d::viewport_rect_px.y",
                })?;
        if end_x > u64::from(actual_w) || end_y > u64::from(actual_h) {
            return Err(GpuError::InvalidDescriptor {
                field: "ExternalTarget3d.viewport_rect_px",
                detail: format!(
                    "viewport [{vp_x}, {vp_y}, {vp_w}, {vp_h}] exceeds target {actual_w}x{actual_h}"
                ),
            });
        }
        Ok((vp_w, vp_h))
    }

    fn ensure_tonemap_ext_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if format == TextureFormat::Rgba8Unorm {
            return Ok(self.tonemap_ldr_pipeline);
        }
        if self.config.present_format == Some(format)
            && let Some(p) = self.tonemap_present_pipeline
        {
            return Ok(p);
        }
        if let Some(&(_, p)) = self
            .tonemap_ext_pipelines
            .iter()
            .find(|&&(f, _)| f == format)
        {
            return Ok(p);
        }
        let frag_entry = if format.is_srgb() {
            "fs_tonemap_srgb_target"
        } else {
            "fs_tonemap"
        };
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("tonemap_ext_{format:?}_pipeline_3d"),
            shader: self.tonemap_shader,
            vertex_entry: "vs_tonemap".to_owned(),
            fragment_entry: Some(frag_entry.to_owned()),
            bind_group_layouts: vec![self.tonemap_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.tonemap_ext_pipelines.push((format, pipe));
        Ok(pipe)
    }

    fn ensure_fxaa_ext_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        self.ensure_fxaa_resources(gpu)?;
        let present_fmt = self.config.present_format;
        let fxaa = self.fxaa.as_mut().expect("fxaa resources initialized");
        if format == TextureFormat::Rgba8Unorm {
            return Ok(fxaa.fxaa_ldr_pipeline);
        }
        if present_fmt == Some(format)
            && let Some(p) = fxaa.fxaa_present_pipeline
        {
            return Ok(p);
        }
        if let Some(&(_, p)) = fxaa.fxaa_ext_pipelines.iter().find(|&&(f, _)| f == format) {
            return Ok(p);
        }
        let frag_entry = if format.is_srgb() {
            "fs_fxaa_srgb_target"
        } else {
            "fs_fxaa"
        };
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("fxaa_ext_{format:?}_pipeline_3d"),
            shader: fxaa.fxaa_shader,
            vertex_entry: "vs_fxaa".to_owned(),
            fragment_entry: Some(frag_entry.to_owned()),
            bind_group_layouts: vec![fxaa.fxaa_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        fxaa.fxaa_ext_pipelines.push((format, pipe));
        Ok(pipe)
    }

    fn ensure_selection_outline_ext_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        self.ensure_selection_id_resources(gpu)?;
        let present_fmt = self.config.present_format;
        let sel = self
            .selection_id
            .as_mut()
            .expect("selection_id resources initialized");
        if format == TextureFormat::Rgba8Unorm {
            return Ok(sel.outline_ldr_pipeline);
        }
        if present_fmt == Some(format)
            && let Some(p) = sel.outline_present_pipeline
        {
            return Ok(p);
        }
        if let Some(&(_, p)) = sel
            .outline_ext_pipelines
            .iter()
            .find(|&&(f, _)| f == format)
        {
            return Ok(p);
        }
        let frag_entry = if format.is_srgb() {
            "fs_selection_outline_srgb_target"
        } else {
            "fs_selection_outline"
        };
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("selection_outline_ext_{format:?}_pipeline_3d"),
            shader: sel.outline_shader,
            vertex_entry: "vs_selection_outline".to_owned(),
            fragment_entry: Some(frag_entry.to_owned()),
            bind_group_layouts: vec![sel.outline_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        sel.outline_ext_pipelines.push((format, pipe));
        Ok(pipe)
    }

    fn encode_to_target_internal(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        scene: &Scene3d,
        target: ExternalTarget3d,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
    ) -> Result<Frame3dStats, GpuError> {
        let (vp_w, vp_h) = Self::validate_external_target(gpu, target)?;
        self.resize(gpu, vp_w, vp_h)?;
        self.encode_frame_passes_internal(gpu, encoder, scene, None, Some(target), debris)
    }

    fn render_frame_internal(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        surface: Option<&SurfaceFrame>,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
    ) -> Result<(Frame3dStats, Option<FrameTimings>), GpuError> {
        let mut enc = gpu.create_encoder("renderer3d_frame");
        let stats =
            self.encode_frame_passes_internal(gpu, &mut enc, scene, surface, None, debris)?;
        let ts_sub = enc.resolve_timestamps(gpu);
        gpu.try_submit(enc)?;

        #[cfg(not(target_family = "wasm"))]
        let timings = Some(gpu.readback_timings(&ts_sub)?);
        #[cfg(target_family = "wasm")]
        let timings = {
            let _ = ts_sub;
            None
        };
        Ok((stats, timings))
    }

    fn encode_frame_passes_internal(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        scene: &Scene3d,
        surface: Option<&SurfaceFrame>,
        external_target: Option<ExternalTarget3d>,
        debris: Option<(
            &mut DebrisBatchPool3d,
            &[DebrisMaterialEntry3d],
            &[DebrisChunkInput3d],
            &DebrisBudget3d,
        )>,
    ) -> Result<Frame3dStats, GpuError> {
        self.shared_depth_cached = None;
        #[allow(clippy::cast_possible_truncation)]
        let width_f = (f64::from(self.config.width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let height_f = (f64::from(self.config.height.max(1)) as f32).max(1.0);
        let aspect = width_f / height_f.max(1.0);
        let is_perspective = matches!(scene.projection, ProjectionMode3d::Perspective);
        let (near, far) = scene.camera.safe_clip_planes();
        let (tan_x, tan_y) = scene.camera.frustum_tangents(aspect);
        let view = scene.camera.view_matrix_camera_relative();
        let view_proj = scene
            .camera
            .view_proj_camera_relative_with_projection(aspect, scene.projection);
        let light_view_projs_4 = scene
            .sun
            .csm_4_view_projs_camera_relative(&scene.camera, self.shadow_tile_dim);

        let stylized_params = scene_stylized_params_3d(scene);
        let lamp_scale = stylized_params.0;
        let scale_lamp = |v: f32| -> f32 { if lamp_scale == 1.0 { v } else { v * lamp_scale } };

        // 1. Pack local point lights + spotlights in camera-relative world coordinates (up to 32).
        let mut light_table = PointLightTable3d::default();
        let max_lights = usize::try_from(MAX_POINT_LIGHTS_3D).unwrap_or(32);
        let mut light_cursor = 0usize;
        let mut point_shadow_table = PointShadowTable3d::default();
        let mut point_shadow_slots_used = 0usize;
        let point_texel_u = 0.5
            / f32::from(u16::try_from(self.point_shadow_tile_dim.saturating_mul(3)).unwrap_or(768));
        let max_point_shadows = usize::try_from(MAX_SHADOW_POINT_LIGHTS_3D).unwrap_or(2);
        for pl in &scene.point_lights {
            if light_cursor >= max_lights {
                break;
            }
            let rel = scene.camera.relative_position(pl.position_world);
            let mut packed = PointLightGpu3d::point(
                [rel.x, rel.y, rel.z],
                pl.radius,
                pl.color,
                scale_lamp(pl.intensity),
            );
            if pl.casts_shadow && point_shadow_slots_used < max_point_shadows {
                let slot = point_shadow_slots_used;
                let (p_near, p_far) = point_light_shadow_clip_planes(pl.radius);
                point_shadow_table.pos_range[slot] = [rel.x, rel.y, rel.z, p_far];
                point_shadow_table.params[slot] = [
                    1.0,
                    pl.shadow_bias.clamp(0.0002, 0.05),
                    p_near,
                    point_texel_u,
                ];
                let face_mats = point_light_cube_face_view_projs(pl, &scene.camera);
                for (face_i, vp) in face_mats.iter().enumerate() {
                    let tile_idx = slot * 6 + face_i;
                    let face_u = PointShadowFaceUniform3d {
                        view_proj: vp.to_cols_array_2d(),
                    };
                    gpu.write_buffer(
                        self.point_shadow_face_bufs[tile_idx],
                        0,
                        bytemuck::bytes_of(&face_u),
                    )?;
                }
                let slot_encoded = f32::from(u8::try_from(slot + 1).unwrap_or(1));
                packed.spot_params[2] = slot_encoded;
                point_shadow_slots_used += 1;
            }
            light_table.items[light_cursor] = packed;
            light_cursor += 1;
        }
        let point_shadow_lights_active = u32::try_from(point_shadow_slots_used).unwrap_or(0);
        gpu.write_buffer(
            self.point_shadow_table_buf,
            0,
            bytemuck::bytes_of(&point_shadow_table),
        )?;
        let mut spot_shadow_table = SpotShadowTable3d::default();
        let mut spot_shadow_slots_used = 0usize;
        let spot_texel_half =
            0.5 / f32::from(u16::try_from(self.spot_shadow_tile_dim).unwrap_or(256));
        let max_spot_shadows = usize::try_from(MAX_SHADOW_SPOT_LIGHTS_3D).unwrap_or(4);
        for sl in &scene.spot_lights {
            if light_cursor >= max_lights {
                break;
            }
            let rel = scene.camera.relative_position(sl.position_world);
            let mut packed = PointLightGpu3d::spot(
                [rel.x, rel.y, rel.z],
                sl.direction,
                sl.range,
                sl.color,
                scale_lamp(sl.intensity),
                sl.inner_angle_rad,
                sl.outer_angle_rad,
            );
            if sl.casts_shadow && spot_shadow_slots_used < max_spot_shadows {
                let slot = spot_shadow_slots_used;
                let vp = spot_light_view_proj_camera_relative(sl, &scene.camera);
                spot_shadow_table.view_projs[slot] = vp.to_cols_array_2d();
                spot_shadow_table.params[slot] = [
                    1.0,
                    sl.shadow_bias.clamp(0.0002, 0.05),
                    spot_texel_half,
                    0.0,
                ];
                let slot_encoded = f32::from(u8::try_from(slot + 1).unwrap_or(1));
                packed.spot_params[2] = slot_encoded;
                spot_shadow_slots_used += 1;
            }
            light_table.items[light_cursor] = packed;
            light_cursor += 1;
        }
        let spot_shadow_lights_active = u32::try_from(spot_shadow_slots_used).unwrap_or(0);
        gpu.write_buffer(
            self.spot_shadow_table_buf,
            0,
            bytemuck::bytes_of(&spot_shadow_table),
        )?;
        let active_light_usize = light_cursor;
        let active_point_lights = u32::try_from(active_light_usize).unwrap_or(0);
        gpu.write_buffer(self.light_table_buf, 0, bytemuck::bytes_of(&light_table))?;

        // 2. Pack camera-relative ObjectTable3d + CullObjectTable3d + DynamicBufferRing instance records
        //    for both regular DrawItem3d items and hardware-instanced InstancedBatch3d batches.
        let frustum_planes = FrustumPlanes3d::from_view_proj(view_proj);
        let max_objs = usize::try_from(MAX_OBJECTS_3D).unwrap_or(64);
        let active_item_count = scene.items.len().min(max_objs);
        let active_items_u32 = u32::try_from(active_item_count).unwrap_or(0);
        let mut object_table = ObjectTable3d::default();
        let mut cull_objects = CullObjectTable3d::default();
        let mut regular_instances = Vec::with_capacity(active_item_count);
        let mut item_mirrored = Vec::with_capacity(active_item_count);
        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
            let mesh = self
                .meshes
                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "DrawItem3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                })?;
            let model: Mat4 = scene.item_model_matrix_camera_relative(i);
            item_mirrored.push(is_model_mirrored_3d(model));
            cull_objects.items[i] = CullObjectGpu3d {
                sphere_center_radius: item_cull_bounding_sphere_3d(
                    mesh,
                    model,
                    item.skin_joint_base,
                    &scene.skin_palette,
                ),
                index_count: mesh.index_count,
                has_outline: u32::from(item.material.has_cel_outline()),
                _pad0: 0,
                _pad1: 0,
            };
            object_table.items[i] = self.pack_object_uniform(
                model,
                item.material,
                item.skin_joint_base,
                scene.camera.position_world,
                stylized_params,
            );
            regular_instances.push(InstanceGpu3d::regular(u32::try_from(i).unwrap_or(0)));
        }

        struct PreparedInstancedBatch {
            mesh_index: usize,
            material: Material3d,
            mirrored: bool,
            casts_shadow: bool,
            shadow_slice: Option<engine_gpu::RingSlice>,
            shadow_count: u32,
            visible_slice: Option<engine_gpu::RingSlice>,
            visible_count: u32,
        }

        self.instance_ring.begin_frame();
        let instance_slice = if !regular_instances.is_empty() {
            Some(
                self.instance_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&regular_instances))?,
            )
        } else {
            None
        };

        let mut prepared_batches = Vec::with_capacity(scene.instanced_batches.len());
        let mut instanced_instances_culled = 0u32;
        let mut next_obj_slot = active_item_count;
        for (batch_idx, batch) in scene.instanced_batches.iter().enumerate() {
            let mesh_index = usize::try_from(batch.mesh.0).unwrap_or(usize::MAX);
            let mesh = self
                .meshes
                .get(mesh_index)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "InstancedBatch3d.mesh",
                    detail: format!("unknown MeshHandle3d({})", batch.mesh.0),
                })?;
            if batch.instances.is_empty() || next_obj_slot >= max_objs {
                continue;
            }
            let obj_slot_u32 = u32::try_from(next_obj_slot).unwrap_or(0);
            object_table.items[next_obj_slot] = self.pack_object_uniform(
                Mat4::IDENTITY,
                batch.material,
                None,
                scene.camera.position_world,
                stylized_params,
            );
            next_obj_slot += 1;

            let batch_idx_u32 = u32::try_from(batch_idx).unwrap_or(0);
            let is_transparent = matches!(batch.material.alpha_mode, AlphaMode3d::Blend);
            let mut shadow_ccw: Vec<InstanceGpu3d> = if batch.casts_shadow {
                Vec::with_capacity(batch.instances.len())
            } else {
                Vec::new()
            };
            let mut shadow_cw: Vec<InstanceGpu3d> = Vec::new();
            let mut visible_ccw_with_dist: Vec<(InstanceGpu3d, f32)> =
                Vec::with_capacity(batch.instances.len());
            let mut visible_cw_with_dist: Vec<(InstanceGpu3d, f32)> = Vec::new();
            for (inst_idx, inst) in batch.instances.iter().enumerate() {
                let model = scene.batch_instance_model_matrix_camera_relative(batch_idx, inst_idx);
                let mirrored = is_model_mirrored_3d(model);
                let inst_idx_u32 = u32::try_from(inst_idx).unwrap_or(0);
                let inst_sel = scene
                    .selection
                    .is_instance_selected(batch_idx_u32, inst_idx_u32);
                let rec = InstanceGpu3d::batched_with_pick_id_and_selection(
                    obj_slot_u32,
                    batch_idx_u32,
                    inst_idx_u32,
                    model,
                    inst.tint,
                    inst_sel,
                );
                if batch.casts_shadow {
                    if mirrored {
                        shadow_cw.push(rec);
                    } else {
                        shadow_ccw.push(rec);
                    }
                }
                let sphere = world_bounding_sphere_from_model(
                    mesh.local_bound_center,
                    mesh.local_bound_radius,
                    model,
                    false,
                );
                if frustum_planes.sphere_visible([sphere[0], sphere[1], sphere[2]], sphere[3]) {
                    let dist_sq = if is_transparent {
                        transparent_sort_depth_3d(
                            &scene.camera,
                            scene.projection,
                            inst.position_world,
                        )
                    } else {
                        0.0
                    };
                    if mirrored {
                        visible_cw_with_dist.push((rec, dist_sq));
                    } else {
                        visible_ccw_with_dist.push((rec, dist_sq));
                    }
                } else {
                    instanced_instances_culled = instanced_instances_culled.saturating_add(1);
                }
            }

            for (mirrored, mut vis_dist, shd_recs) in [
                (false, visible_ccw_with_dist, shadow_ccw),
                (true, visible_cw_with_dist, shadow_cw),
            ] {
                if vis_dist.is_empty() && shd_recs.is_empty() {
                    continue;
                }
                if is_transparent && vis_dist.len() > 1 {
                    vis_dist.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
                let visible_records: Vec<InstanceGpu3d> =
                    vis_dist.into_iter().map(|(r, _)| r).collect();
                let visible_count = u32::try_from(visible_records.len()).unwrap_or(0);
                let shadow_count = u32::try_from(shd_recs.len()).unwrap_or(0);

                let (visible_slice, shadow_slice) = if batch.casts_shadow
                    && !is_transparent
                    && shd_recs.len() == visible_records.len()
                    && !visible_records.is_empty()
                {
                    let shared = self
                        .instance_ring
                        .write_bytes(gpu, bytemuck::cast_slice(&visible_records))?;
                    (Some(shared), Some(shared))
                } else {
                    let vis = if !visible_records.is_empty() {
                        Some(
                            self.instance_ring
                                .write_bytes(gpu, bytemuck::cast_slice(&visible_records))?,
                        )
                    } else {
                        None
                    };
                    let shd = if batch.casts_shadow && !shd_recs.is_empty() {
                        Some(
                            self.instance_ring
                                .write_bytes(gpu, bytemuck::cast_slice(&shd_recs))?,
                        )
                    } else {
                        None
                    };
                    (vis, shd)
                };

                prepared_batches.push(PreparedInstancedBatch {
                    mesh_index,
                    material: batch.material,
                    mirrored,
                    casts_shadow: batch.casts_shadow,
                    shadow_slice,
                    shadow_count,
                    visible_slice,
                    visible_count,
                });
            }
        }

        // 2a. Optional solver-independent hardware-instanced 3D destruction debris batches
        //     (strict zero-cost gate when disabled/empty; zero steady-state heap allocations!).
        struct ActiveDebrisDrawPlan {
            buckets: [DebrisDrawBucket3d; MAX_DEBRIS_BUCKETS_3D],
            bucket_count: usize,
            mat_materials: [Material3d; 8],
            mat_lod0_mesh: [usize; 8],
            mat_lod1_mesh: [usize; 8],
            mat_count: usize,
            shadow_cascade_count: usize,
            visible_buf: BufferHandle,
            shadow_buf: BufferHandle,
        }
        let mut debris_report = DebrisPrepareReport3d::default();
        let mut debris_plan: Option<ActiveDebrisDrawPlan> = None;
        if let Some((pool, materials, chunks, budget)) = debris
            && budget.enabled
            && !chunks.is_empty()
            && !materials.is_empty()
        {
            let max_debris_mats = usize::try_from(MAX_DEBRIS_MATERIAL_SLOTS_3D).unwrap_or(8);
            let avail_slots = max_objs.saturating_sub(next_obj_slot);
            let mat_count = materials.len().min(max_debris_mats).min(avail_slots);
            if mat_count > 0 {
                let debris_obj_slot_base = next_obj_slot;
                let debris_obj_slot_base_u32 = u32::try_from(debris_obj_slot_base).unwrap_or(0);
                let mut mat_materials = [Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.8); 8];
                let mut mat_lod0_mesh = [0usize; 8];
                let mut mat_lod1_mesh = [0usize; 8];
                for (m_idx, entry) in materials[..mat_count].iter().enumerate() {
                    let lod0_idx = usize::try_from(entry.lod0_mesh.0).unwrap_or(usize::MAX);
                    if lod0_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod0_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod0_mesh.0),
                        });
                    }
                    let lod1_idx = usize::try_from(entry.lod1_mesh.0).unwrap_or(usize::MAX);
                    if lod1_idx >= self.meshes.len() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DebrisMaterialEntry3d.lod1_mesh",
                            detail: format!("unknown MeshHandle3d({})", entry.lod1_mesh.0),
                        });
                    }
                    mat_materials[m_idx] = entry.material;
                    mat_lod0_mesh[m_idx] = lod0_idx;
                    mat_lod1_mesh[m_idx] = lod1_idx;
                    object_table.items[debris_obj_slot_base + m_idx] = self.pack_object_uniform(
                        Mat4::IDENTITY,
                        entry.material,
                        None,
                        scene.camera.position_world,
                        stylized_params,
                    );
                }
                next_obj_slot += mat_count;
                let _ = next_obj_slot;

                debris_report = pool.prepare_frame_with_selection(
                    &scene.camera,
                    &frustum_planes,
                    mat_count,
                    chunks,
                    budget,
                    debris_obj_slot_base_u32,
                    scene.selection.enabled.then_some(&scene.selection),
                );
                if !pool.visible_instances().is_empty() || !pool.shadow_instances().is_empty() {
                    self.ensure_debris_resources(gpu)?;
                    let deb = self
                        .debris3d
                        .as_ref()
                        .expect("debris3d persistent GPU buffers initialized");
                    if !pool.visible_instances().is_empty() {
                        gpu.write_buffer(
                            deb.visible_instance_buf,
                            0,
                            bytemuck::cast_slice(pool.visible_instances()),
                        )?;
                    }
                    if !pool.shadow_instances().is_empty() {
                        gpu.write_buffer(
                            deb.shadow_instance_buf,
                            0,
                            bytemuck::cast_slice(pool.shadow_instances()),
                        )?;
                    }
                    debris_plan = Some(ActiveDebrisDrawPlan {
                        buckets: *pool.buckets(),
                        bucket_count: (mat_count * 2).min(MAX_DEBRIS_BUCKETS_3D),
                        mat_materials,
                        mat_lod0_mesh,
                        mat_lod1_mesh,
                        mat_count,
                        shadow_cascade_count: usize::try_from(budget.shadow_cascade_count.min(4))
                            .unwrap_or(0),
                        visible_buf: deb.visible_instance_buf,
                        shadow_buf: deb.shadow_instance_buf,
                    });
                }
            }
        }

        gpu.write_buffer(self.object_table_buf, 0, bytemuck::bytes_of(&object_table))?;
        gpu.write_buffer(
            self.skin_palette_buf,
            0,
            bytemuck::bytes_of(&scene.skin_palette),
        )?;

        // 2b. Upload camera-relative f64 debug line segments (depth-tested + X-ray overlay).
        self.debug_line_ring.begin_frame();
        let max_line_segs = usize::try_from(MAX_DEBUG_LINE_SEGMENTS).unwrap_or(4096);
        let depth_line_verts = DebugLines3d::build_vertices(
            &scene.debug_lines.depth_tested,
            &scene.camera,
            max_line_segs,
        );
        let remaining_segs = max_line_segs.saturating_sub(depth_line_verts.len() / 2);
        let overlay_line_verts =
            DebugLines3d::build_vertices(&scene.debug_lines.overlay, &scene.camera, remaining_segs);
        let debug_depth_slice = if !depth_line_verts.is_empty() {
            Some((
                self.debug_line_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&depth_line_verts))?,
                u32::try_from(depth_line_verts.len()).unwrap_or(0),
            ))
        } else {
            None
        };
        let debug_overlay_slice = if !overlay_line_verts.is_empty() {
            Some((
                self.debug_line_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&overlay_line_verts))?,
                u32::try_from(overlay_line_verts.len()).unwrap_or(0),
            ))
        } else {
            None
        };
        let debug_line_segments_drawn = u32::try_from(
            (depth_line_verts.len() / 2).saturating_add(overlay_line_verts.len() / 2),
        )
        .unwrap_or(0);

        // 2c. Upload camera-relative f64 3D billboards & ribbon trails (alpha + additive).
        self.billboard_ring.begin_frame();
        let max_bb_quads = usize::try_from(MAX_BILLBOARD_QUADS_3D).unwrap_or(1024);
        let (bb_alpha_verts, bb_add_verts) = if scene.billboards.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            scene.billboards.build_vertices_with_projection(
                &scene.camera,
                scene.projection,
                max_bb_quads,
            )
        };
        let bb_alpha_slice = if !bb_alpha_verts.is_empty() {
            Some((
                self.billboard_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&bb_alpha_verts))?,
                u32::try_from(bb_alpha_verts.len()).unwrap_or(0),
            ))
        } else {
            None
        };
        let bb_add_slice = if !bb_add_verts.is_empty() {
            Some((
                self.billboard_ring
                    .write_bytes(gpu, bytemuck::cast_slice(&bb_add_verts))?,
                u32::try_from(bb_add_verts.len()).unwrap_or(0),
            ))
        } else {
            None
        };
        let billboard_quads_drawn =
            u32::try_from((bb_alpha_verts.len() / 6).saturating_add(bb_add_verts.len() / 6))
                .unwrap_or(0);

        // 3. Upload FrameUniform3d, SkyUniform3d, BloomUniform3d, TonemapUniform3d
        let shadows_enabled = self.config.enable_shadows
            && matches!(
                self.compiled_plan
                    .feature_statuses
                    .get("directional_shadow_3d"),
                Some(FeatureStatus::Active)
            );
        let cel_outlines_enabled = self.cel_outline.is_some()
            && !scene.debug_view.is_diagnostic()
            && matches!(
                self.compiled_plan.feature_statuses.get("cel_outline_3d"),
                Some(FeatureStatus::Active)
            );
        let bloom_enabled = self.bloom.is_some()
            && !scene.debug_view.is_diagnostic()
            && matches!(
                self.compiled_plan.feature_statuses.get("hdr_bloom_3d"),
                Some(FeatureStatus::Active)
            );
        let ssr_enabled = is_perspective
            && self.ssr.is_some()
            && (matches!(scene.debug_view, DebugView3d::Lit | DebugView3d::Ssr))
            && matches!(
                self.compiled_plan.feature_statuses.get("ssr_3d"),
                Some(FeatureStatus::Active)
            );
        let sun_dir: Vec3 = scene.sun.normalized_direction();
        let shadow_texel = 1.0 / f32::from(u16::try_from(self.shadow_tile_dim).unwrap_or(512));
        let mut sh_probe = scene.custom_sh_irradiance.unwrap_or_else(|| {
            if scene.sky_atmosphere.enabled {
                scene.sky_atmosphere.compute_sh_irradiance()
            } else {
                ShIrradianceL2::from_sky(
                    scene.sky_zenith,
                    scene.sky_horizon,
                    scene.ground_ambient,
                    scene.sun.direction_to_light,
                    scene.sun.color,
                    0.35,
                )
            }
        });
        sh_probe.coeffs[4][3] = 0.0;
        sh_probe.coeffs[5][3] = 0.0;
        let csm_splits = scene.sun.csm_4_splits();
        let frame_u = FrameUniform3d {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            light_view_projs: [
                light_view_projs_4[0].to_cols_array_2d(),
                light_view_projs_4[1].to_cols_array_2d(),
                light_view_projs_4[2].to_cols_array_2d(),
                light_view_projs_4[3].to_cols_array_2d(),
            ],
            sun_dir_intensity: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                scene.sun.intensity.max(0.0),
            ],
            sun_color_shadow: [
                scene.sun.color[0],
                scene.sun.color[1],
                scene.sun.color[2],
                if shadows_enabled { 1.0 } else { 0.0 },
            ],
            sky_horizon_near: [
                scene.sky_horizon[0],
                scene.sky_horizon[1],
                scene.sky_horizon[2],
                near,
            ],
            sky_zenith_far: [
                scene.sky_zenith[0],
                scene.sky_zenith[1],
                scene.sky_zenith[2],
                far,
            ],
            ground_ambient_hdr_scale: [
                scene.ground_ambient[0],
                scene.ground_ambient[1],
                scene.ground_ambient[2],
                self.hdr_encode_scale,
            ],
            viewport_cluster: [width_f, height_f, (far / near).ln(), shadow_texel],
            counts: [active_point_lights, CLUSTER_X, CLUSTER_Y, CLUSTER_Z],
            debug_params: {
                let (proj_f, sx, sz) = match scene.projection {
                    ProjectionMode3d::Perspective => (0.0, 0.0, 0.0),
                    ProjectionMode3d::Orthographic { .. } => (1.0, 0.0, 0.0),
                    ProjectionMode3d::Oblique2p5d { .. } => {
                        let (_, _, f_north) = scene.camera.oblique_ground_frame();
                        let s_south = -f_north;
                        (2.0, s_south.x, s_south.z)
                    }
                };
                [scene.debug_view.as_f32(), proj_f, sx, sz]
            },
            csm_params: csm_splits,
            sh_irradiance: sh_probe.coeffs,
            fog_color_density: [
                clean_f32_3d(scene.fog.color[0], 0.5, 0.0, 16.0),
                clean_f32_3d(scene.fog.color[1], 0.6, 0.0, 16.0),
                clean_f32_3d(scene.fog.color[2], 0.7, 0.0, 16.0),
                if scene.fog.enabled {
                    clean_f32_3d(scene.fog.density, 0.0, 0.0, 64.0)
                } else {
                    0.0
                },
            ],
            fog_params: [
                clean_f32_3d(scene.fog.start_distance, 0.0, 0.0, 1.0e6),
                f64_to_f32_camera_rel(
                    if scene.fog.height_base_world.is_finite()
                        && scene.camera.position_world[1].is_finite()
                    {
                        scene.fog.height_base_world - scene.camera.position_world[1]
                    } else {
                        0.0
                    },
                ),
                clean_f32_3d(scene.fog.height_falloff, 0.0, 0.0, 64.0),
                clean_f32_3d(scene.fog.max_opacity, 1.0, 0.0, 1.0),
            ],
            fog_sun_scatter: [
                clean_f32_3d(scene.fog.sun_inscatter_color[0], 1.0, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_color[1], 0.9, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_color[2], 0.7, 0.0, 16.0),
                clean_f32_3d(scene.fog.sun_inscatter_strength, 0.0, 0.0, 64.0),
            ],
        };
        gpu.write_buffer(self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u))?;

        if let Some(ssao) = &self.ssao {
            let sw_f = dim_u32_to_f32_3d(ssao.width);
            let sh_f = dim_u32_to_f32_3d(ssao.height);
            let ssao_u = SsaoUniform3d {
                params0: [
                    tan_x,
                    tan_y,
                    far,
                    clean_f32_3d(scene.ssao_radius, 0.55, 0.05, 64.0),
                ],
                params1: [
                    0.06,
                    clean_f32_3d(scene.ssao_intensity, 0.0, 0.0, 16.0),
                    1.0 / sw_f,
                    1.0 / sh_f,
                ],
            };
            gpu.write_buffer(ssao.ssao_uniform_buf, 0, bytemuck::bytes_of(&ssao_u))?;
        }

        if let Some(ssr) = &self.ssr {
            let sw_f = dim_u32_to_f32_3d(ssr.width);
            let ssr_u = SsrUniform3d {
                params0: [
                    tan_x,
                    tan_y,
                    far,
                    clean_f32_3d(scene.ssr_max_distance, 18.0, 1.0, 1.0e5),
                ],
                params1: [
                    clean_f32_3d(scene.ssr_thickness, 0.35, 0.05, 64.0),
                    clean_f32_3d(scene.ssr_intensity, 0.0, 0.0, 16.0),
                    clean_f32_3d(scene.ssr_max_roughness, 0.55, 0.05, 0.95),
                    1.0 / sw_f,
                ],
            };
            gpu.write_buffer(ssr.ssr_uniform_buf, 0, bytemuck::bytes_of(&ssr_u))?;
        }

        if let Some(bloom) = &self.bloom {
            let _ = (bloom.width, bloom.height);
            let extract_u = BloomUniform3d {
                param0: clean_f32_3d(scene.bloom_threshold, 1.0, 0.0, 1.0e4),
                param1: 0.25,
                param2: self.hdr_decode_scale,
                param3: self.hdr_encode_scale,
            };
            gpu.write_buffer(bloom.extract_uniform_buf, 0, bytemuck::bytes_of(&extract_u))?;
        }

        let (cam_right, cam_up, cam_fwd) = scene.camera.basis_vectors();
        let (sky_tan_x, sky_tan_y, sky_fwd) = match scene.projection {
            ProjectionMode3d::Perspective => (tan_x, tan_y, cam_fwd),
            ProjectionMode3d::Orthographic { .. } => (0.0, 0.0, cam_fwd),
            ProjectionMode3d::Oblique2p5d { .. } => {
                let (_, _, f_north) = scene.camera.oblique_ground_frame();
                (0.0, 0.0, (-Vec3::Y + f_north).normalize_or(cam_fwd))
            }
        };
        let atmo = scene.sky_atmosphere.sanitized();
        let atmo_sun = atmo.sun_direction();
        let clean_rgb = |rgb: [f32; 3], fb: [f32; 3]| -> [f32; 3] {
            [
                if rgb[0].is_finite() {
                    rgb[0].clamp(0.0, 16.0)
                } else {
                    fb[0]
                },
                if rgb[1].is_finite() {
                    rgb[1].clamp(0.0, 16.0)
                } else {
                    fb[1]
                },
                if rgb[2].is_finite() {
                    rgb[2].clamp(0.0, 16.0)
                } else {
                    fb[2]
                },
            ]
        };
        let (eff_horizon, eff_zenith, eff_ground) = if atmo.enabled {
            (atmo.horizon_tint, atmo.zenith_tint, atmo.ground_color)
        } else {
            (
                clean_rgb(scene.sky_horizon, [0.55, 0.72, 0.90]),
                clean_rgb(scene.sky_zenith, [0.16, 0.34, 0.68]),
                clean_rgb(scene.ground_ambient, [0.10, 0.09, 0.08]),
            )
        };
        let sun_int = if scene.sun.intensity.is_finite() {
            scene.sun.intensity.clamp(0.0, 256.0)
        } else {
            0.0
        };
        let sky_u = SkyUniform3d {
            cam_right_tan_x: [cam_right.x, cam_right.y, cam_right.z, sky_tan_x],
            cam_up_tan_y: [cam_up.x, cam_up.y, cam_up.z, sky_tan_y],
            cam_forward_hdr_scale: [sky_fwd.x, sky_fwd.y, sky_fwd.z, self.hdr_encode_scale],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, sun_int],
            sky_horizon: [eff_horizon[0], eff_horizon[1], eff_horizon[2], 0.0],
            sky_zenith: [eff_zenith[0], eff_zenith[1], eff_zenith[2], 0.0],
            ground_color: [eff_ground[0], eff_ground[1], eff_ground[2], 0.0],
            atmo_params: [
                if atmo.enabled { 1.0 } else { 0.0 },
                atmo.rayleigh_strength,
                atmo.mie_strength,
                atmo.mie_g,
            ],
            sun_disk_params: [
                atmo.sun_disk_cos_radius,
                atmo.sun_disk_intensity,
                atmo_sun.y,
                atmo.exposure_scale,
            ],
            cloud_params: [
                atmo.cloud_coverage,
                atmo.cloud_density,
                atmo.cloud_altitude,
                atmo.time_secs,
            ],
            star_wind_params: [
                atmo.star_intensity,
                atmo.cloud_speed,
                atmo.night_factor(),
                0.0,
            ],
            sunset_tint: [
                atmo.sunset_tint[0],
                atmo.sunset_tint[1],
                atmo.sunset_tint[2],
                0.0,
            ],
            cloud_tint: [
                atmo.cloud_color[0],
                atmo.cloud_color[1],
                atmo.cloud_color[2],
                0.0,
            ],
            atmo_sun_dir: [atmo_sun.x, atmo_sun.y, atmo_sun.z, 0.0],
        };
        gpu.write_buffer(self.sky_uniform_buf, 0, bytemuck::bytes_of(&sky_u))?;

        let ssr_debug = matches!(scene.debug_view, DebugView3d::Ssr);
        let fxaa_enabled = scene.fxaa.enabled && !scene.debug_view.is_diagnostic();
        let selection_outline_enabled =
            scene.selection.is_active() && !scene.debug_view.is_diagnostic();
        let ext_tonemap_terminal =
            external_target.is_some() && !fxaa_enabled && !selection_outline_enabled;
        let ext_fxaa_terminal =
            external_target.is_some() && fxaa_enabled && !selection_outline_enabled;
        let ext_sel_terminal = external_target.is_some() && selection_outline_enabled;
        let ext_is_srgb = external_target.is_some_and(|t| t.format.is_srgb());
        let pfx = scene.post_fx;
        let tm_u = TonemapUniform3d {
            exposure: clean_f32_3d(scene.exposure, 1.0, 0.01, 1.0e4),
            hdr_decode_scale: self.hdr_decode_scale,
            mode: scene.tonemap_mode.as_f32(),
            bloom_intensity: if bloom_enabled {
                clean_f32_3d(scene.bloom_intensity, 0.0, 0.0, 64.0)
            } else {
                0.0
            },
            debug_bypass: if scene.debug_view.is_diagnostic() && !ssr_debug {
                1.0
            } else {
                0.0
            },
            ssr_scale: if ssr_enabled { 1.0 } else { 0.0 },
            ssr_debug: if ssr_debug { 1.0 } else { 0.0 },
            lut_intensity: if scene.debug_view.is_diagnostic() {
                0.0
            } else {
                clean_f32_3d(pfx.lut_intensity, 0.0, 0.0, 1.0)
            },
            color_filter_sat: [
                clean_f32_3d(pfx.color_filter[0], 1.0, 0.0, 16.0),
                clean_f32_3d(pfx.color_filter[1], 1.0, 0.0, 16.0),
                clean_f32_3d(pfx.color_filter[2], 1.0, 0.0, 16.0),
                clean_f32_3d(pfx.saturation, 1.0, 0.0, 8.0),
            ],
            grade_params: [
                clean_f32_3d(pfx.contrast, 1.0, 0.0, 8.0),
                clean_f32_3d(pfx.temperature, 0.0, -1.0, 1.0),
                clean_f32_3d(pfx.tint, 0.0, -1.0, 1.0),
                clean_f32_3d(pfx.vignette_intensity, 0.0, 0.0, 1.0),
            ],
            lens_params: [
                clean_f32_3d(pfx.vignette_smoothness, 0.5, 0.05, 1.0),
                clean_f32_3d(pfx.chromatic_aberration, 0.0, 0.0, 0.05),
                0.0,
                0.0,
            ],
        };
        gpu.write_buffer(self.tonemap_uniform_buf, 0, bytemuck::bytes_of(&tm_u))?;

        // 4. Cluster culling inputs (Tier1+ upload cull uniform; Tier0 run CPU assignment & upload).
        if let Some(compute) = &self.compute_clusters {
            let (cull_view, cull_frustum, proj_mode_code) = scene
                .camera
                .cluster_cull_inputs_with_projection(aspect, scene.projection);
            let cull_u = ClusterCullUniform3d {
                view: cull_view.to_cols_array_2d(),
                frustum: cull_frustum,
                counts: [
                    active_point_lights | (proj_mode_code << 16),
                    CLUSTER_X,
                    CLUSTER_Y,
                    CLUSTER_Z,
                ],
            };
            gpu.write_buffer(compute.cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u))?;
        } else {
            let masks = if is_perspective {
                assign_clusters_cpu(
                    view,
                    near,
                    far,
                    tan_x,
                    tan_y,
                    &light_table.items[..active_light_usize],
                )
            } else {
                assign_clusters_cpu_with_projection(
                    &scene.camera,
                    aspect,
                    scene.projection,
                    &light_table.items[..active_light_usize],
                )
            };
            gpu.write_buffer(self.cluster_masks_buf, 0, bytemuck::bytes_of(&masks))?;
        }

        // 4b. Frustum + optional Hi-Z occlusion culling inputs (Tier1+ GPU @compute; Tier0 CPU fallback).
        let used_gpu_hiz_occlusion =
            is_perspective && self.compute_frustum_cull.is_some() && self.hiz_build.is_some();
        let cpu_cull_batch = if let Some(fcull) = &self.compute_frustum_cull {
            let fcull_u = FrustumCullUniform3d {
                planes: frustum_planes.planes,
                view: view.to_cols_array_2d(),
                proj_params: [1.0 / tan_x.max(1e-4), 1.0 / tan_y.max(1e-4), near, far],
                item_count: active_items_u32,
                hiz_enabled: u32::from(used_gpu_hiz_occlusion),
                hiz_bias: DEFAULT_HIZ_DEPTH_BIAS,
                _pad0: 0,
            };
            gpu.write_buffer(fcull.cull_uniform_buf, 0, bytemuck::bytes_of(&fcull_u))?;
            gpu.write_buffer(fcull.cull_objects_buf, 0, bytemuck::bytes_of(&cull_objects))?;
            None
        } else {
            Some(cull_objects_cpu(
                &frustum_planes,
                &cull_objects,
                active_items_u32,
            ))
        };
        let cpu_culled_items = cpu_cull_batch.as_ref().map_or(0, |batch| {
            active_items_u32.saturating_sub(batch.visible_forward_count(active_item_count))
        });

        // 4c. Prepare frustum-culled, deterministically sorted projected 3D decals (lazy GPU init).
        let mut prepared_decals: Vec<(DecalBlend3d, u32)> = Vec::new();
        if !scene.decals.is_empty() && !scene.debug_view.is_diagnostic() {
            let mut visible_decals: Vec<(i32, usize, crate::decals::Decal3d)> = scene
                .decals
                .decals
                .iter()
                .enumerate()
                .filter_map(|(idx, &d)| {
                    if d.color[3] <= 0.001 {
                        return None;
                    }
                    let (center, radius) = d.bounding_sphere_camera_relative(&scene.camera);
                    frustum_planes
                        .sphere_visible(center, radius)
                        .then_some((d.sort_order, idx, d))
                })
                .collect();
            visible_decals.sort_unstable_by_key(|(order, idx, _)| (*order, *idx));
            let max_decals = usize::try_from(MAX_DECALS_3D).unwrap_or(64);
            visible_decals.truncate(max_decals);
            if !visible_decals.is_empty() {
                self.ensure_decal_resources(gpu)?;
                let mut decal_table = DecalTable3d::default();
                let decal_inv_space = match scene.projection {
                    ProjectionMode3d::Perspective | ProjectionMode3d::Orthographic { .. } => view,
                    ProjectionMode3d::Oblique2p5d { .. } => view_proj,
                };
                for (slot, (_, _, decal)) in visible_decals.iter().enumerate() {
                    decal_table.items[slot] =
                        decal.to_gpu_with_inv_basis(&scene.camera, view, decal_inv_space);
                    let raw_slot = decal.textures.index();
                    let mat_slot = if matches!(decal.shape, DecalShape3d::Textured)
                        && raw_slot != 0
                        && usize::try_from(raw_slot)
                            .ok()
                            .is_some_and(|idx| idx < self.material_sets.len())
                    {
                        raw_slot
                    } else {
                        0
                    };
                    prepared_decals.push((decal.blend, mat_slot));
                }
                // Pre-create any missing albedo bind groups for valid uploaded textured decals before recording passes.
                if let Some(dres) = &mut self.decals {
                    for &(_, mat_slot) in &prepared_decals {
                        if mat_slot != 0
                            && !dres.material_albedo_bgs.iter().any(|(k, _)| *k == mat_slot)
                            && let Some(entry) = usize::try_from(mat_slot)
                                .ok()
                                .and_then(|idx| self.material_sets.get(idx))
                        {
                            let mat_tex = self.texture_table.texture_or_error(entry.albedo_slot);
                            let bg = gpu.create_bind_group(&BindGroupDesc {
                                label: format!("decal_albedo_mat{mat_slot}_bg_3d"),
                                layout: dres.albedo_bgl,
                                entries: vec![
                                    BindGroupEntry {
                                        binding: 0,
                                        resource: BindingResource::Texture(mat_tex),
                                    },
                                    BindGroupEntry {
                                        binding: 1,
                                        resource: BindingResource::Sampler(self.linear_sampler),
                                    },
                                ],
                            })?;
                            dres.material_albedo_bgs.push((mat_slot, bg));
                        }
                    }
                    let (decal_scale_x, decal_scale_y) = match scene.projection {
                        ProjectionMode3d::Perspective => (tan_x, tan_y),
                        ProjectionMode3d::Orthographic { vertical_size } => {
                            let half_h = 0.5
                                * ProjectionMode3d::sanitized_ortho_vertical_size(vertical_size);
                            let clean_aspect = if aspect.is_finite() {
                                aspect.clamp(0.05, 100.0)
                            } else {
                                1.0
                            };
                            (half_h * clean_aspect, half_h)
                        }
                        ProjectionMode3d::Oblique2p5d { .. } => (1.0, 1.0),
                    };
                    let pass_u = DecalPassUniform3d {
                        inv_wh_far_scale: [
                            1.0 / width_f.max(1.0),
                            1.0 / height_f.max(1.0),
                            far,
                            self.hdr_encode_scale,
                        ],
                        tan_xy_amb_rg: [
                            decal_scale_x,
                            decal_scale_y,
                            scene.ground_ambient[0],
                            scene.ground_ambient[1],
                        ],
                    };
                    gpu.write_buffer(dres.pass_ubo, 0, bytemuck::bytes_of(&pass_u))?;
                    gpu.write_buffer(dres.table_ubo, 0, bytemuck::bytes_of(&decal_table))?;
                }
            }
        }
        let decals_drawn = u32::try_from(prepared_decals.len()).unwrap_or(0);

        // 4d. Prepare camera-relative 3D Gerstner water planes (lazy GPU init).
        let water_cap = usize::try_from(MAX_WATER_PLANES_3D).unwrap_or(8);
        let water_planes_drawn =
            if !scene.water_planes.is_empty() && !scene.debug_view.is_diagnostic() {
                let count = scene.water_planes.len().min(water_cap);
                self.ensure_water3d_resources(gpu)?;
                if let Some(w3d) = &self.water3d {
                    for (slot, wp) in scene.water_planes[..count].iter().enumerate() {
                        let wu = wp.to_uniform_with_projection(
                            &scene.camera,
                            scene.projection,
                            self.config.width,
                            self.config.height,
                            far,
                            self.hdr_encode_scale,
                        );
                        gpu.write_buffer(w3d.plane_ubos[slot], 0, bytemuck::bytes_of(&wu))?;
                    }
                }
                u32::try_from(count).unwrap_or(0)
            } else {
                0
            };

        // 4e. Prepare half-resolution CSM volumetric light shafts (lazy GPU init).
        let volumetric_light_enabled =
            scene.volumetric_light.enabled && !scene.debug_view.is_diagnostic();
        if volumetric_light_enabled {
            self.ensure_volumetric_resources(gpu)?;
            if let Some(vol) = &self.volumetric {
                let ray_u = scene.volumetric_light.to_raymarch_uniform_with_projection(
                    &scene.camera,
                    scene.projection,
                    self.config.width,
                    self.config.height,
                    vol.half_width,
                    vol.half_height,
                    scene.sun.color,
                    self.hdr_encode_scale,
                    shadows_enabled,
                );
                let hw_f = dim_u32_to_f32_3d(vol.half_width);
                let hh_f = dim_u32_to_f32_3d(vol.half_height);
                let comp_u = VolumetricCompositeUniform3d {
                    inv_half_wh_far_sigma: [
                        1.0 / hw_f,
                        1.0 / hh_f,
                        ray_u.far_maxdist_camy_falloff[0],
                        clean_f32_3d(scene.volumetric_light.blur_depth_sigma, 1.5, 1e-3, 1.0e4),
                    ],
                    params_pad: [1.0, 0.0, 0.0, 0.0],
                };
                gpu.write_buffer(vol.raymarch_ubo, 0, bytemuck::bytes_of(&ray_u))?;
                gpu.write_buffer(vol.composite_ubo, 0, bytemuck::bytes_of(&comp_u))?;
            }
        }

        // 4f. Prepare Cinema Bokeh Depth-of-Field & FXAA 3.11 (lazy GPU init).
        let dof_enabled = scene.dof.enabled && !scene.debug_view.is_diagnostic();
        if dof_enabled {
            self.ensure_dof_resources(gpu)?;
            if let Some(dof) = &self.dof {
                let dof_u = scene.dof.to_uniform(
                    self.config.width,
                    self.config.height,
                    far,
                    self.hdr_decode_scale,
                );
                gpu.write_buffer(dof.dof_ubo, 0, bytemuck::bytes_of(&dof_u))?;
            }
        }
        if fxaa_enabled {
            self.ensure_fxaa_resources(gpu)?;
            if let Some(fxaa) = &self.fxaa {
                let fxaa_u = scene.fxaa.to_uniform(self.config.width, self.config.height);
                gpu.write_buffer(fxaa.fxaa_ubo, 0, bytemuck::bytes_of(&fxaa_u))?;
            }
        }
        if selection_outline_enabled {
            self.ensure_selection_id_resources(gpu)?;
            if let Some(sel) = &self.selection_id {
                let id_u = scene.selection.to_id_pass_uniform();
                let out_u = scene
                    .selection
                    .to_outline_uniform(self.config.width, self.config.height);
                gpu.write_buffer(sel.id_pass_ubo, 0, bytemuck::bytes_of(&id_u))?;
                gpu.write_buffer(sel.outline_ubo, 0, bytemuck::bytes_of(&out_u))?;
            }
        }
        let _ = ext_is_srgb;
        let ext_terminal_pipe = if let Some(ext) = external_target {
            if ext_sel_terminal {
                Some(self.ensure_selection_outline_ext_pipeline(gpu, ext.format)?)
            } else if ext_fxaa_terminal {
                Some(self.ensure_fxaa_ext_pipeline(gpu, ext.format)?)
            } else {
                Some(self.ensure_tonemap_ext_pipeline(gpu, ext.format)?)
            }
        } else {
            None
        };

        // 4g. Prepare camera-relative GPU wind-animated 3D foliage meadows (lazy GPU init).
        let mut foliage_ranges: Vec<(usize, u32, u32)> = Vec::new();
        let mut foliage_instances_drawn = 0u32;
        let mut foliage_instances_culled = 0u32;
        if !scene.foliage_fields.is_empty() && !scene.debug_view.is_diagnostic() {
            let max_total = usize::try_from(MAX_FOLIAGE_INSTANCES_3D).unwrap_or(4_096);
            let mut packed_fol: Vec<FoliageInstanceGpu3d> = Vec::new();
            let active_fields = scene.foliage_fields.len().min(4);
            for (field_slot, field) in scene.foliage_fields[..active_fields].iter().enumerate() {
                let start_u32 = u32::try_from(packed_fol.len()).unwrap_or(0);
                let max_d_sq = if field.max_draw_distance > 0.0 {
                    field.max_draw_distance * field.max_draw_distance
                } else {
                    f32::INFINITY
                };
                for inst in &field.instances {
                    if packed_fol.len() >= max_total {
                        foliage_instances_culled = foliage_instances_culled.saturating_add(1);
                        continue;
                    }
                    let rel = scene.camera.relative_position(inst.position_world);
                    let clean_s = if inst.scale.is_finite() {
                        inst.scale.clamp(0.05, 64.0)
                    } else {
                        1.0
                    };
                    let clean_hs = if inst.height_scale.is_finite() {
                        inst.height_scale.clamp(0.05, 64.0)
                    } else {
                        1.0
                    };
                    let wind_margin = if field.wind_strength.is_finite() {
                        field.wind_strength.abs().clamp(0.0, 16.0)
                    } else {
                        0.32
                    };
                    let trample_margin = if field.trample_world.is_some() {
                        clean_s * 0.85
                    } else {
                        0.0
                    };
                    let bound_r =
                        (clean_s * clean_hs).max(clean_s) * 1.35 + wind_margin + trample_margin;
                    if rel.length_squared() > max_d_sq
                        || !frustum_planes.sphere_visible(
                            (rel + Vec3::new(0.0, bound_r * 0.4, 0.0)).to_array(),
                            bound_r,
                        )
                    {
                        foliage_instances_culled = foliage_instances_culled.saturating_add(1);
                        continue;
                    }
                    packed_fol.push(field.pack_instance_gpu(inst, &scene.camera));
                }
                let end_u32 = u32::try_from(packed_fol.len()).unwrap_or(start_u32);
                if end_u32 > start_u32 {
                    foliage_ranges.push((field_slot, start_u32, end_u32));
                }
            }
            if !packed_fol.is_empty() {
                self.ensure_foliage_resources(gpu)?;
                if let Some(fol) = &self.foliage {
                    gpu.write_buffer(fol.inst_buf, 0, bytemuck::cast_slice(&packed_fol))?;
                    for &(slot, _, _) in &foliage_ranges {
                        let fu = scene.foliage_fields[slot].to_uniform(
                            &scene.camera,
                            self.hdr_encode_scale,
                            shadows_enabled,
                            scene.fog.height_base_world,
                        );
                        gpu.write_buffer(fol.field_ubos[slot], 0, bytemuck::bytes_of(&fu))?;
                    }
                }
                foliage_instances_drawn = u32::try_from(packed_fol.len()).unwrap_or(0);
            }
        }

        // 5. Record GPU passes
        let mut shadow_draws = 0u32;
        let mut spot_shadow_draws = 0u32;
        let mut point_shadow_draws = 0u32;
        let mut forward_draws = 0u32;
        let mut transparent_draws = 0u32;
        let mut outline_draws = 0u32;
        let mut instanced_batches_drawn = 0u32;
        let mut instanced_instances_drawn = 0u32;
        let mut debris_forward_draws = 0u32;
        let mut debris_shadow_draws = 0u32;
        let mut material_bind_group_switches = 0u32;

        // Collect back-to-front sorted transparent item indices (furthest from camera drawn first).
        let mut transparent_order: Vec<(usize, f32)> = scene.items[..active_item_count]
            .iter()
            .enumerate()
            .filter(|(_, item)| matches!(item.material.alpha_mode, AlphaMode3d::Blend))
            .map(|(i, item)| {
                (
                    i,
                    transparent_sort_depth_3d(&scene.camera, scene.projection, item.position_world),
                )
            })
            .collect();
        transparent_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let any_shadow_pass_active =
            shadows_enabled || spot_shadow_lights_active > 0 || point_shadow_lights_active > 0;
        let has_cutout_shadow_caster = any_shadow_pass_active
            && (scene.items[..active_item_count].iter().any(|it| {
                it.casts_shadow && matches!(it.material.alpha_mode, AlphaMode3d::Mask { .. })
            }) || prepared_batches.iter().any(|b| {
                b.casts_shadow
                    && b.shadow_count > 0
                    && matches!(b.material.alpha_mode, AlphaMode3d::Mask { .. })
            }) || debris_plan.as_ref().is_some_and(|dp| {
                dp.buckets[..dp.bucket_count].iter().any(|bk| {
                    bk.shadow_count > 0
                        && usize::from(bk.material_slot) < dp.mat_count
                        && matches!(
                            dp.mat_materials[usize::from(bk.material_slot)].alpha_mode,
                            AlphaMode3d::Mask { .. }
                        )
                })
            }));
        if has_cutout_shadow_caster {
            self.ensure_cutout_shadow_pipelines(gpu)?;
        }

        // Pass A: Removable 4-cascade CSM directional shadow-map pass (2x2 atlas: C0=TL, C1=TR, C2=BL, C3=BR)
        if shadows_enabled {
            let tile_u = self.shadow_tile_dim;
            let tile_f = dim_u32_to_f32_3d(tile_u);
            let shadow_desc = RenderPassDesc {
                label: "shadow_depth_3d".to_owned(),
                color_attachments: Vec::new(),
                depth_attachment: Some(DepthAttachment::clear(self.shadow_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &shadow_desc, |pass| {
                let mut active_pipe = self.shadow_pipeline;
                let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(1, self.object_bg)?;
                for (cascade_idx, cascade_bg) in self.shadow_bgs.into_iter().enumerate() {
                    let col_u = u32::try_from(cascade_idx & 1).unwrap_or(0);
                    let row_u = u32::try_from(cascade_idx >> 1).unwrap_or(0);
                    let x_u = col_u.saturating_mul(tile_u);
                    let y_u = row_u.saturating_mul(tile_u);
                    let x_f = if col_u == 0 { 0.0 } else { tile_f };
                    let y_f = if row_u == 0 { 0.0 } else { tile_f };
                    pass.set_viewport(x_f, y_f, tile_f, tile_f, 0.0, 1.0);
                    pass.set_scissor_rect(x_u, y_u, tile_u, tile_u);
                    pass.set_bind_group(0, cascade_bg)?;
                    if let Some(ring_slice) = instance_slice {
                        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                            if !item.casts_shadow
                                || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            let is_mask =
                                matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                select_3way_cull_pipeline(
                                    cpipes.csm_pipeline,
                                    cpipes.csm_double_sided_pipeline,
                                    cpipes.csm_cw_pipeline,
                                    item.material.double_sided,
                                    item_mirrored[i],
                                )
                            } else {
                                select_3way_cull_pipeline(
                                    self.shadow_pipeline,
                                    self.shadow_double_sided_pipeline,
                                    self.shadow_cw_pipeline,
                                    item.material.double_sided,
                                    item_mirrored[i],
                                )
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg =
                                    self.resolve_material_bind_group(item.material.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh = self
                                .meshes
                                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                .ok_or_else(|| GpuError::InvalidDescriptor {
                                    field: "DrawItem3d.mesh",
                                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                })?;
                            let inst_off = ring_slice
                                .offset
                                .checked_add(
                                    u64::try_from(i)
                                        .unwrap_or(0)
                                        .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                )
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "shadow_pass::instance_offset",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                ring_slice.buffer,
                                inst_off,
                                Some(INSTANCE_GPU_3D_STRIDE),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                            shadow_draws += 1;
                        }
                    }
                    for batch in &prepared_batches {
                        if !batch.casts_shadow
                            || batch.shadow_count == 0
                            || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                        {
                            continue;
                        }
                        if let Some(slice) = batch.shadow_slice {
                            let is_mask =
                                matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                select_3way_cull_pipeline(
                                    cpipes.csm_pipeline,
                                    cpipes.csm_double_sided_pipeline,
                                    cpipes.csm_cw_pipeline,
                                    batch.material.double_sided,
                                    batch.mirrored,
                                )
                            } else {
                                select_3way_cull_pipeline(
                                    self.shadow_pipeline,
                                    self.shadow_double_sided_pipeline,
                                    self.shadow_cw_pipeline,
                                    batch.material.double_sided,
                                    batch.mirrored,
                                )
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg =
                                    self.resolve_material_bind_group(batch.material.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh = &self.meshes[batch.mesh_index];
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                slice.buffer,
                                slice.offset,
                                Some(slice.size_bytes),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                            shadow_draws += 1;
                        }
                    }
                    if let Some(ref dplan) = debris_plan
                        && cascade_idx < dplan.shadow_cascade_count
                    {
                        for bucket in &dplan.buckets[..dplan.bucket_count] {
                            if bucket.shadow_count == 0 {
                                continue;
                            }
                            let m_idx = usize::from(bucket.material_slot);
                            if m_idx >= dplan.mat_count {
                                continue;
                            }
                            let mat = dplan.mat_materials[m_idx];
                            if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                continue;
                            }
                            let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                if mat.double_sided {
                                    cpipes.csm_double_sided_pipeline
                                } else {
                                    cpipes.csm_pipeline
                                }
                            } else if mat.double_sided {
                                self.shadow_double_sided_pipeline
                            } else {
                                self.shadow_pipeline
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg = self.resolve_material_bind_group(mat.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh_idx = if bucket.lod == 0 {
                                dplan.mat_lod0_mesh[m_idx]
                            } else {
                                dplan.mat_lod1_mesh[m_idx]
                            };
                            let mesh = &self.meshes[mesh_idx];
                            let byte_off = u64::from(bucket.shadow_offset)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "debris_shadow::offset",
                                })?;
                            let byte_len = u64::from(bucket.shadow_count)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "debris_shadow::size",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                dplan.shadow_buf,
                                byte_off,
                                Some(byte_len),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                            shadow_draws += 1;
                            debris_shadow_draws += 1;
                        }
                    }
                }
                Ok(())
            })?;
        }

        // Pass A2: Perspective spotlight 2x2 shadow-atlas depth pass (runs ONLY when 1..=4 spotlights set casts_shadow=true)
        if spot_shadow_lights_active > 0 {
            let stile_u = self.spot_shadow_tile_dim;
            let stile_f = f32::from(u16::try_from(stile_u).unwrap_or(256));
            let active_slots = usize::try_from(spot_shadow_lights_active).unwrap_or(0);
            let spot_shadow_desc = RenderPassDesc {
                label: "spot_shadow_depth_3d".to_owned(),
                color_attachments: Vec::new(),
                depth_attachment: Some(DepthAttachment::clear(self.spot_shadow_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &spot_shadow_desc, |pass| {
                let mut active_pipe = self.spot_shadow_pipeline;
                let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(1, self.object_bg)?;
                for (slot_idx, &slot_bg) in self.spot_shadow_bgs[..active_slots].iter().enumerate()
                {
                    let col_u = u32::try_from(slot_idx & 1).unwrap_or(0);
                    let row_u = u32::try_from(slot_idx >> 1).unwrap_or(0);
                    let x_u = col_u.saturating_mul(stile_u);
                    let y_u = row_u.saturating_mul(stile_u);
                    let x_f = if col_u == 0 { 0.0 } else { stile_f };
                    let y_f = if row_u == 0 { 0.0 } else { stile_f };
                    pass.set_viewport(x_f, y_f, stile_f, stile_f, 0.0, 1.0);
                    pass.set_scissor_rect(x_u, y_u, stile_u, stile_u);
                    pass.set_bind_group(0, slot_bg)?;
                    if let Some(ring_slice) = instance_slice {
                        for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                            if !item.casts_shadow
                                || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            let is_mask =
                                matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                select_3way_cull_pipeline(
                                    cpipes.spot_pipeline,
                                    cpipes.spot_double_sided_pipeline,
                                    cpipes.spot_cw_pipeline,
                                    item.material.double_sided,
                                    item_mirrored[i],
                                )
                            } else {
                                select_3way_cull_pipeline(
                                    self.spot_shadow_pipeline,
                                    self.spot_shadow_double_sided_pipeline,
                                    self.spot_shadow_cw_pipeline,
                                    item.material.double_sided,
                                    item_mirrored[i],
                                )
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg =
                                    self.resolve_material_bind_group(item.material.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh = self
                                .meshes
                                .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                .ok_or_else(|| GpuError::InvalidDescriptor {
                                    field: "DrawItem3d.mesh",
                                    detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                })?;
                            let i_u32 = u32::try_from(i).unwrap_or(0);
                            let inst_off = ring_slice
                                .offset
                                .checked_add(
                                    u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                )
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "spot_shadow_pass::instance_offset",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                ring_slice.buffer,
                                inst_off,
                                Some(INSTANCE_GPU_3D_STRIDE),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                            spot_shadow_draws += 1;
                        }
                    }
                    for batch in &prepared_batches {
                        if !batch.casts_shadow
                            || batch.shadow_count == 0
                            || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                        {
                            continue;
                        }
                        if let Some(slice) = batch.shadow_slice {
                            let is_mask =
                                matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                select_3way_cull_pipeline(
                                    cpipes.spot_pipeline,
                                    cpipes.spot_double_sided_pipeline,
                                    cpipes.spot_cw_pipeline,
                                    batch.material.double_sided,
                                    batch.mirrored,
                                )
                            } else {
                                select_3way_cull_pipeline(
                                    self.spot_shadow_pipeline,
                                    self.spot_shadow_double_sided_pipeline,
                                    self.spot_shadow_cw_pipeline,
                                    batch.material.double_sided,
                                    batch.mirrored,
                                )
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg =
                                    self.resolve_material_bind_group(batch.material.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh = &self.meshes[batch.mesh_index];
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                slice.buffer,
                                slice.offset,
                                Some(slice.size_bytes),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                            spot_shadow_draws += 1;
                        }
                    }
                    if let Some(ref dplan) = debris_plan {
                        for bucket in &dplan.buckets[..dplan.bucket_count] {
                            if bucket.shadow_count == 0 {
                                continue;
                            }
                            let m_idx = usize::from(bucket.material_slot);
                            if m_idx >= dplan.mat_count {
                                continue;
                            }
                            let mat = dplan.mat_materials[m_idx];
                            if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                continue;
                            }
                            let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                            let target_pipe = if is_mask {
                                let cpipes = self
                                    .cutout_shadows
                                    .as_ref()
                                    .expect("cutout shadow pipelines initialized");
                                if mat.double_sided {
                                    cpipes.spot_double_sided_pipeline
                                } else {
                                    cpipes.spot_pipeline
                                }
                            } else if mat.double_sided {
                                self.spot_shadow_double_sided_pipeline
                            } else {
                                self.spot_shadow_pipeline
                            };
                            if target_pipe != active_pipe {
                                active_pipe = target_pipe;
                                pass.set_pipeline(target_pipe)?;
                                if !is_mask {
                                    bound_cutout_mat_bg = None;
                                }
                            }
                            if is_mask {
                                let target_bg = self.resolve_material_bind_group(mat.textures);
                                if bound_cutout_mat_bg != Some(target_bg) {
                                    pass.set_bind_group(2, target_bg)?;
                                    bound_cutout_mat_bg = Some(target_bg);
                                }
                            }
                            let mesh_idx = if bucket.lod == 0 {
                                dplan.mat_lod0_mesh[m_idx]
                            } else {
                                dplan.mat_lod1_mesh[m_idx]
                            };
                            let mesh = &self.meshes[mesh_idx];
                            let byte_off = u64::from(bucket.shadow_offset)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "debris_spot_shadow::offset",
                                })?;
                            let byte_len = u64::from(bucket.shadow_count)
                                .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                .ok_or(GpuError::ArithmeticOverflow {
                                    context: "debris_spot_shadow::size",
                                })?;
                            pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                            pass.set_vertex_buffer_slice(
                                1,
                                dplan.shadow_buf,
                                byte_off,
                                Some(byte_len),
                            )?;
                            pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                            pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                            spot_shadow_draws += 1;
                            debris_shadow_draws += 1;
                        }
                    }
                }
                Ok(())
            })?;
        }

        // Pass A3: Omnidirectional 360-degree point-light 3x4 cube-face shadow-atlas depth pass
        //          (runs ONLY when 1..=2 point lights set casts_shadow=true)
        if point_shadow_lights_active > 0 {
            let ptile_u = self.point_shadow_tile_dim;
            let ptile_f = f32::from(u16::try_from(ptile_u).unwrap_or(256));
            let active_slots = usize::try_from(point_shadow_lights_active).unwrap_or(0);
            let point_shadow_desc = RenderPassDesc {
                label: "point_shadow_depth_3d".to_owned(),
                color_attachments: Vec::new(),
                depth_attachment: Some(DepthAttachment::clear(self.point_shadow_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &point_shadow_desc, |pass| {
                let mut active_pipe = self.point_shadow_pipeline;
                let mut bound_cutout_mat_bg: Option<BindGroupHandle> = None;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(1, self.object_bg)?;
                for slot_idx in 0..active_slots {
                    for face_idx in 0..6usize {
                        let tile_idx = slot_idx * 6 + face_idx;
                        let col_u = u32::try_from(face_idx % 3).unwrap_or(0);
                        let row_u = u32::try_from(slot_idx * 2 + (face_idx / 3)).unwrap_or(0);
                        let x_u = col_u.saturating_mul(ptile_u);
                        let y_u = row_u.saturating_mul(ptile_u);
                        let x_f = f32::from(u16::try_from(col_u).unwrap_or(0)) * ptile_f;
                        let y_f = f32::from(u16::try_from(row_u).unwrap_or(0)) * ptile_f;
                        pass.set_viewport(x_f, y_f, ptile_f, ptile_f, 0.0, 1.0);
                        pass.set_scissor_rect(x_u, y_u, ptile_u, ptile_u);
                        pass.set_bind_group(0, self.point_shadow_bgs[tile_idx])?;
                        if let Some(ring_slice) = instance_slice {
                            for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                                if !item.casts_shadow
                                    || matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                                {
                                    continue;
                                }
                                let is_mask =
                                    matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.point_pipeline,
                                        cpipes.point_double_sided_pipeline,
                                        cpipes.point_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.point_shadow_pipeline,
                                        self.point_shadow_double_sided_pipeline,
                                        self.point_shadow_cw_pipeline,
                                        item.material.double_sided,
                                        item_mirrored[i],
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(item.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = self
                                    .meshes
                                    .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                                    .ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "DrawItem3d.mesh",
                                        detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                                    })?;
                                let i_u32 = u32::try_from(i).unwrap_or(0);
                                let inst_off = ring_slice
                                    .offset
                                    .checked_add(
                                        u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE),
                                    )
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "point_shadow_pass::instance_offset",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    ring_slice.buffer,
                                    inst_off,
                                    Some(INSTANCE_GPU_3D_STRIDE),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                                point_shadow_draws += 1;
                            }
                        }
                        for batch in &prepared_batches {
                            if !batch.casts_shadow
                                || batch.shadow_count == 0
                                || matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                            {
                                continue;
                            }
                            if let Some(slice) = batch.shadow_slice {
                                let is_mask =
                                    matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    select_3way_cull_pipeline(
                                        cpipes.point_pipeline,
                                        cpipes.point_double_sided_pipeline,
                                        cpipes.point_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                } else {
                                    select_3way_cull_pipeline(
                                        self.point_shadow_pipeline,
                                        self.point_shadow_double_sided_pipeline,
                                        self.point_shadow_cw_pipeline,
                                        batch.material.double_sided,
                                        batch.mirrored,
                                    )
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg =
                                        self.resolve_material_bind_group(batch.material.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh = &self.meshes[batch.mesh_index];
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.shadow_count);
                                point_shadow_draws += 1;
                            }
                        }
                        if let Some(ref dplan) = debris_plan {
                            for bucket in &dplan.buckets[..dplan.bucket_count] {
                                if bucket.shadow_count == 0 {
                                    continue;
                                }
                                let m_idx = usize::from(bucket.material_slot);
                                if m_idx >= dplan.mat_count {
                                    continue;
                                }
                                let mat = dplan.mat_materials[m_idx];
                                if matches!(mat.alpha_mode, AlphaMode3d::Blend) {
                                    continue;
                                }
                                let is_mask = matches!(mat.alpha_mode, AlphaMode3d::Mask { .. });
                                let target_pipe = if is_mask {
                                    let cpipes = self
                                        .cutout_shadows
                                        .as_ref()
                                        .expect("cutout shadow pipelines initialized");
                                    if mat.double_sided {
                                        cpipes.point_double_sided_pipeline
                                    } else {
                                        cpipes.point_pipeline
                                    }
                                } else if mat.double_sided {
                                    self.point_shadow_double_sided_pipeline
                                } else {
                                    self.point_shadow_pipeline
                                };
                                if target_pipe != active_pipe {
                                    active_pipe = target_pipe;
                                    pass.set_pipeline(target_pipe)?;
                                    if !is_mask {
                                        bound_cutout_mat_bg = None;
                                    }
                                }
                                if is_mask {
                                    let target_bg = self.resolve_material_bind_group(mat.textures);
                                    if bound_cutout_mat_bg != Some(target_bg) {
                                        pass.set_bind_group(2, target_bg)?;
                                        bound_cutout_mat_bg = Some(target_bg);
                                    }
                                }
                                let mesh_idx = if bucket.lod == 0 {
                                    dplan.mat_lod0_mesh[m_idx]
                                } else {
                                    dplan.mat_lod1_mesh[m_idx]
                                };
                                let mesh = &self.meshes[mesh_idx];
                                let byte_off = u64::from(bucket.shadow_offset)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "debris_point_shadow::offset",
                                    })?;
                                let byte_len = u64::from(bucket.shadow_count)
                                    .checked_mul(INSTANCE_GPU_3D_STRIDE)
                                    .ok_or(GpuError::ArithmeticOverflow {
                                        context: "debris_point_shadow::size",
                                    })?;
                                pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                                pass.set_vertex_buffer_slice(
                                    1,
                                    dplan.shadow_buf,
                                    byte_off,
                                    Some(byte_len),
                                )?;
                                pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.shadow_count);
                                point_shadow_draws += 1;
                                debris_shadow_draws += 1;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }

        // Pass B: Tier1+ @compute froxel cluster culling
        if let Some(compute) = &self.compute_clusters {
            enc.compute_pass(gpu, "cluster_cull_3d", |cpass| {
                cpass.set_pipeline(compute.cull_pipeline)?;
                cpass.set_bind_group(0, compute.cull_bg)?;
                cpass.dispatch(1, 1, 1)?;
                Ok(())
            })?;
        }

        // Pass B1: Tier1+ 64x64 opaque linear-depth prepass + 7-level Hi-Z max-depth pyramid
        if used_gpu_hiz_occlusion && let Some(hiz) = &self.hiz_build {
            let hiz_prepass_desc = RenderPassDesc {
                label: "hiz_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    hiz.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(hiz.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &hiz_prepass_desc, |pass| {
                let mut active_pipe = hiz.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, hiz.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        // Only fully opaque geometry acts as Hi-Z occluders so alpha-cutout foliage
                        // and transparent glass never falsely occlude objects behind them.
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let sph = cull_objects.items[i].sphere_center_radius;
                        if !frustum_planes.sphere_visible([sph[0], sph[1], sph[2]], sph[3]) {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            hiz.prepass_pipeline,
                            hiz.prepass_double_sided_pipeline,
                            hiz.prepass_cw_pipeline,
                            hiz.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "hiz_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            hiz.prepass_pipeline,
                            hiz.prepass_double_sided_pipeline,
                            hiz.prepass_cw_pipeline,
                            hiz.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            hiz.prepass_double_sided_pipeline
                        } else {
                            hiz.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "hiz_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "hiz_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            // Separate compute passes guarantee WebGPU/Vulkan storage read-after-write barriers
            // between consecutive mip levels (64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1).
            for (lvl, (&bg, &dim)) in hiz.level_bgs.iter().zip(HIZ_LEVEL_DIMS.iter()).enumerate() {
                let wg = dim.div_ceil(8);
                enc.compute_pass(gpu, &format!("hiz_build_lvl{lvl}_3d"), |cpass| {
                    cpass.set_pipeline(hiz.build_pipeline)?;
                    cpass.set_bind_group(0, bg)?;
                    cpass.dispatch(wg, wg, 1)?;
                    Ok(())
                })?;
            }
        }

        // Pass B2: Tier1+ @compute frustum + Hi-Z occlusion culling -> IndirectBatch3d
        if let Some(fcull) = &self.compute_frustum_cull {
            enc.compute_pass(gpu, "frustum_cull_3d", |cpass| {
                cpass.set_pipeline(fcull.cull_pipeline)?;
                cpass.set_bind_group(0, fcull.cull_bg)?;
                cpass.dispatch(1, 1, 1)?;
                Ok(())
            })?;
        }

        // Pass B2: Removable half-res SSAO pipeline (prepass -> 12-tap occlusion -> H/V bilateral blur)
        let ssao_enabled = is_perspective && self.ssao.is_some();
        if let Some(ssao) = &self.ssao
            && !is_perspective
        {
            let clear_ao_desc = RenderPassDesc {
                label: "ssao_neutral_clear_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssao.ping_tex,
                    ClearColor {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &clear_ao_desc, |_| Ok(()))?;
        }
        if is_perspective && let Some(ssao) = &self.ssao {
            // Clear to neutral view normal + far linear depth (1.0 -> sky skip).
            let prepass_desc = RenderPassDesc {
                label: "ssao_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssao.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(ssao.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &prepass_desc, |pass| {
                let mut active_pipe = ssao.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, ssao.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        // Only fully opaque geometry writes to the untextured SSAO depth/normal prepass
                        // so transparent glass and alpha-cutout cards never cast phantom quad AO.
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            ssao.prepass_pipeline,
                            ssao.prepass_double_sided_pipeline,
                            ssao.prepass_cw_pipeline,
                            ssao.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssao_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            ssao.prepass_pipeline,
                            ssao.prepass_double_sided_pipeline,
                            ssao.prepass_cw_pipeline,
                            ssao.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            ssao.prepass_double_sided_pipeline
                        } else {
                            ssao.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssao_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssao_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            let occ_desc = RenderPassDesc {
                label: "ssao_occlusion_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssao.ping_tex,
                    ClearColor {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &occ_desc, |pass| {
                pass.set_pipeline(ssao.occ_pipeline)?;
                pass.set_bind_group(0, ssao.occ_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;

            let blur_h_desc = RenderPassDesc {
                label: "ssao_blur_h_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssao.pong_tex,
                    ClearColor {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &blur_h_desc, |pass| {
                pass.set_pipeline(ssao.blur_pipeline)?;
                pass.set_bind_group(0, ssao.blur_h_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;

            let blur_v_desc = RenderPassDesc {
                label: "ssao_blur_v_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssao.ping_tex,
                    ClearColor {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &blur_v_desc, |pass| {
                pass.set_pipeline(ssao.blur_pipeline)?;
                pass.set_bind_group(0, ssao.blur_v_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        // Pass C: Forward+ HDR pass (procedural sky + textured PBR & Cel meshes + optional MSAA 4x resolve)
        let forward_color_attachment = if let Some(msaa_tex) = self.hdr_msaa_tex {
            ColorAttachment::clear_texture_msaa(msaa_tex, self.hdr_color_tex, ClearColor::BLACK)
        } else {
            ColorAttachment::clear_texture(self.hdr_color_tex, ClearColor::BLACK)
        };
        let forward_desc = RenderPassDesc {
            label: "forward_plus_hdr_3d".to_owned(),
            color_attachments: vec![forward_color_attachment],
            depth_attachment: Some(DepthAttachment::clear(self.scene_depth_tex, 1.0)),
        };
        enc.render_pass(gpu, None, &forward_desc, |pass| {
            // Sky background
            pass.set_pipeline(self.sky_pipeline)?;
            pass.set_bind_group(0, self.sky_bg)?;
            pass.draw(0..3, 0..1);

            // Opaque textured PBR + Cel meshes
            let mut active_pipe = self.forward_pipeline;
            pass.set_pipeline(active_pipe)?;
            pass.set_bind_group(0, self.forward_bg_scene)?;
            pass.set_bind_group(1, self.object_bg)?;
            let mut bound_mat_bg: Option<BindGroupHandle> = None;
            if self.use_binding_array_materials {
                let array_bg = self.texture_table.error_binding().bind_group;
                pass.set_bind_group(2, array_bg)?;
                bound_mat_bg = Some(array_bg);
                material_bind_group_switches = 1;
            }
            if let Some(ring_slice) = instance_slice {
                for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                    if matches!(item.material.alpha_mode, AlphaMode3d::Blend) {
                        continue;
                    }
                    if let Some(cpu_batch) = &cpu_cull_batch
                        && cpu_batch.forward[i].instance_count == 0
                    {
                        continue;
                    }
                    let target_pipe = select_4way_pipeline(
                        self.forward_pipeline,
                        self.forward_double_sided_pipeline,
                        self.forward_cw_pipeline,
                        self.forward_double_sided_cw_pipeline,
                        item.material.double_sided,
                        item_mirrored[i],
                    );
                    if target_pipe != active_pipe {
                        active_pipe = target_pipe;
                        pass.set_pipeline(target_pipe)?;
                    }
                    if !self.use_binding_array_materials {
                        let mat_set = self
                            .material_sets
                            .get(usize::try_from(item.material.textures.0).unwrap_or(0))
                            .unwrap_or(&self.material_sets[0]);
                        let target_bg = mat_set
                            .bounded_bg
                            .expect("bounded material bind group present");
                        if bound_mat_bg != Some(target_bg) {
                            pass.set_bind_group(2, target_bg)?;
                            bound_mat_bg = Some(target_bg);
                            material_bind_group_switches += 1;
                        }
                    }
                    let mesh = self
                        .meshes
                        .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                        .ok_or_else(|| GpuError::InvalidDescriptor {
                            field: "DrawItem3d.mesh",
                            detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                        })?;
                    let i_u32 = u32::try_from(i).unwrap_or(0);
                    let inst_off = ring_slice
                        .offset
                        .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "forward_pass::instance_offset",
                        })?;
                    pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                    pass.set_vertex_buffer_slice(
                        1,
                        ring_slice.buffer,
                        inst_off,
                        Some(INSTANCE_GPU_3D_STRIDE),
                    )?;
                    pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                    if let Some(fcull) = &self.compute_frustum_cull {
                        pass.draw_indexed_indirect(
                            fcull.indirect_draws_buf,
                            IndirectBatch3d::forward_offset_bytes(i_u32),
                        )?;
                    } else {
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                    forward_draws += 1;
                }
            }
            for batch in &prepared_batches {
                if matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                    || batch.visible_count == 0
                {
                    continue;
                }
                if let Some(slice) = batch.visible_slice {
                    let target_pipe = select_4way_pipeline(
                        self.forward_pipeline,
                        self.forward_double_sided_pipeline,
                        self.forward_cw_pipeline,
                        self.forward_double_sided_cw_pipeline,
                        batch.material.double_sided,
                        batch.mirrored,
                    );
                    if target_pipe != active_pipe {
                        active_pipe = target_pipe;
                        pass.set_pipeline(target_pipe)?;
                    }
                    if !self.use_binding_array_materials {
                        let mat_set = self
                            .material_sets
                            .get(usize::try_from(batch.material.textures.0).unwrap_or(0))
                            .unwrap_or(&self.material_sets[0]);
                        let target_bg = mat_set
                            .bounded_bg
                            .expect("bounded material bind group present");
                        if bound_mat_bg != Some(target_bg) {
                            pass.set_bind_group(2, target_bg)?;
                            bound_mat_bg = Some(target_bg);
                            material_bind_group_switches += 1;
                        }
                    }
                    let mesh = &self.meshes[batch.mesh_index];
                    pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                    pass.set_vertex_buffer_slice(
                        1,
                        slice.buffer,
                        slice.offset,
                        Some(slice.size_bytes),
                    )?;
                    pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                    pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    forward_draws += 1;
                    instanced_batches_drawn += 1;
                    instanced_instances_drawn =
                        instanced_instances_drawn.saturating_add(batch.visible_count);
                }
            }
            if let Some(ref dplan) = debris_plan {
                for bucket in &dplan.buckets[..dplan.bucket_count] {
                    if bucket.visible_count == 0 {
                        continue;
                    }
                    let m_idx = usize::from(bucket.material_slot);
                    if m_idx >= dplan.mat_count {
                        continue;
                    }
                    let mat = dplan.mat_materials[m_idx];
                    let target_pipe = if mat.double_sided {
                        self.forward_double_sided_pipeline
                    } else {
                        self.forward_pipeline
                    };
                    if target_pipe != active_pipe {
                        active_pipe = target_pipe;
                        pass.set_pipeline(target_pipe)?;
                    }
                    if !self.use_binding_array_materials {
                        let mat_set = self
                            .material_sets
                            .get(usize::try_from(mat.textures.0).unwrap_or(0))
                            .unwrap_or(&self.material_sets[0]);
                        let target_bg = mat_set
                            .bounded_bg
                            .expect("bounded material bind group present");
                        if bound_mat_bg != Some(target_bg) {
                            pass.set_bind_group(2, target_bg)?;
                            bound_mat_bg = Some(target_bg);
                            material_bind_group_switches += 1;
                        }
                    }
                    let mesh_idx = if bucket.lod == 0 {
                        dplan.mat_lod0_mesh[m_idx]
                    } else {
                        dplan.mat_lod1_mesh[m_idx]
                    };
                    let mesh = &self.meshes[mesh_idx];
                    let byte_off = u64::from(bucket.visible_offset)
                        .checked_mul(INSTANCE_GPU_3D_STRIDE)
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "debris_forward::offset",
                        })?;
                    let byte_len = u64::from(bucket.visible_count)
                        .checked_mul(INSTANCE_GPU_3D_STRIDE)
                        .ok_or(GpuError::ArithmeticOverflow {
                            context: "debris_forward::size",
                        })?;
                    pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                    pass.set_vertex_buffer_slice(1, dplan.visible_buf, byte_off, Some(byte_len))?;
                    pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                    pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    forward_draws += 1;
                    debris_forward_draws += 1;
                }
            }

            // Removable CelOutline3dFeature: inverted-hull CullMode::Front outlines for meshes with outline_width > 0
            let has_outline_batches = prepared_batches
                .iter()
                .any(|b| b.material.has_cel_outline() && b.visible_count > 0);
            let has_outline_debris = debris_plan.as_ref().is_some_and(|dp| {
                dp.buckets[..dp.bucket_count].iter().any(|bk| {
                    bk.visible_count > 0
                        && usize::from(bk.material_slot) < dp.mat_count
                        && dp.mat_materials[usize::from(bk.material_slot)].has_cel_outline()
                })
            });
            if cel_outlines_enabled
                && let Some(outline) = &self.cel_outline
                && (instance_slice.is_some() || has_outline_batches || has_outline_debris)
            {
                let mut active_outline_pipe = outline.pipeline;
                pass.set_pipeline(active_outline_pipe)?;
                pass.set_bind_group(0, outline.frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !item.material.has_cel_outline() {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.outline[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = if item_mirrored[i] {
                            outline.cw_pipeline
                        } else {
                            outline.pipeline
                        };
                        if target_pipe != active_outline_pipe {
                            active_outline_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "outline_pass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::outline_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                        outline_draws += 1;
                    }
                }
                for batch in &prepared_batches {
                    if !batch.material.has_cel_outline() || batch.visible_count == 0 {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = if batch.mirrored {
                            outline.cw_pipeline
                        } else {
                            outline.pipeline
                        };
                        if target_pipe != active_outline_pipe {
                            active_outline_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                        outline_draws += 1;
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !mat.has_cel_outline() {
                            continue;
                        }
                        let target_pipe = outline.pipeline;
                        if target_pipe != active_outline_pipe {
                            active_outline_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "outline_pass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "outline_pass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                        outline_draws += 1;
                    }
                }
            }

            // Hardware-instanced GPU wind-animated 3D foliage/grass meadows (MSAA-resolved, depth-writing, CSM-shadowed)
            if !foliage_ranges.is_empty()
                && let Some(fol) = &self.foliage
            {
                pass.set_pipeline(fol.pipeline)?;
                pass.set_vertex_buffer(0, fol.tuft_vtx_buf)?;
                pass.set_vertex_buffer(1, fol.inst_buf)?;
                pass.set_index_buffer(fol.tuft_idx_buf, IndexFormat::Uint32)?;
                for &(slot, start, end) in &foliage_ranges {
                    pass.set_bind_group(0, fol.field_bgs[slot])?;
                    pass.draw_indexed(0..fol.tuft_idx_count, 0, start..end);
                }
            }

            // Back-to-front sorted HDR transparent meshes (glass/crystal/FX, depth_write = false)
            let has_transparent_batches = prepared_batches.iter().any(|b| {
                matches!(b.material.alpha_mode, AlphaMode3d::Blend) && b.visible_count > 0
            });
            if (!transparent_order.is_empty() && instance_slice.is_some())
                || has_transparent_batches
            {
                let mut active_trans_pipe = self.forward_transparent_pipeline;
                pass.set_pipeline(active_trans_pipe)?;
                pass.set_bind_group(0, self.forward_bg_scene)?;
                pass.set_bind_group(1, self.object_bg)?;
                let mut t_bound_mat_bg: Option<BindGroupHandle> = None;
                if self.use_binding_array_materials {
                    let array_bg = self.texture_table.error_binding().bind_group;
                    pass.set_bind_group(2, array_bg)?;
                    t_bound_mat_bg = Some(array_bg);
                }
                if let Some(ring_slice) = instance_slice {
                    for &(i, _) in &transparent_order {
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let item = &scene.items[i];
                        let target_pipe = select_4way_pipeline(
                            self.forward_transparent_pipeline,
                            self.forward_transparent_double_sided_pipeline,
                            self.forward_transparent_cw_pipeline,
                            self.forward_transparent_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_trans_pipe {
                            active_trans_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if !self.use_binding_array_materials {
                            let mat_set = self
                                .material_sets
                                .get(usize::try_from(item.material.textures.0).unwrap_or(0))
                                .unwrap_or(&self.material_sets[0]);
                            let target_bg = mat_set
                                .bounded_bg
                                .expect("bounded material bind group present");
                            if t_bound_mat_bg != Some(target_bg) {
                                pass.set_bind_group(2, target_bg)?;
                                t_bound_mat_bg = Some(target_bg);
                                material_bind_group_switches += 1;
                            }
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "transparent_pass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                        transparent_draws += 1;
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Blend)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            self.forward_transparent_pipeline,
                            self.forward_transparent_double_sided_pipeline,
                            self.forward_transparent_cw_pipeline,
                            self.forward_transparent_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_trans_pipe {
                            active_trans_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if !self.use_binding_array_materials {
                            let mat_set = self
                                .material_sets
                                .get(usize::try_from(batch.material.textures.0).unwrap_or(0))
                                .unwrap_or(&self.material_sets[0]);
                            let target_bg = mat_set
                                .bounded_bg
                                .expect("bounded material bind group present");
                            if t_bound_mat_bg != Some(target_bg) {
                                pass.set_bind_group(2, target_bg)?;
                                t_bound_mat_bg = Some(target_bg);
                                material_bind_group_switches += 1;
                            }
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                        transparent_draws += 1;
                        instanced_batches_drawn += 1;
                        instanced_instances_drawn =
                            instanced_instances_drawn.saturating_add(batch.visible_count);
                    }
                }
            }

            // Camera-relative f64 3D billboards, particles & ribbon trails (depth-tested HDR MSAA)
            if !scene.debug_view.is_diagnostic() {
                if let Some((slice, vert_count)) = bb_alpha_slice {
                    pass.set_pipeline(self.billboard_alpha_pipeline)?;
                    pass.set_bind_group(0, self.debug_line_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        slice.buffer,
                        slice.offset,
                        Some(slice.size_bytes),
                    )?;
                    pass.draw(0..vert_count, 0..1);
                }
                if let Some((slice, vert_count)) = bb_add_slice {
                    pass.set_pipeline(self.billboard_additive_pipeline)?;
                    pass.set_bind_group(0, self.debug_line_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        slice.buffer,
                        slice.offset,
                        Some(slice.size_bytes),
                    )?;
                    pass.draw(0..vert_count, 0..1);
                }
            }

            // Camera-relative f64 3D debug lines, wireframes, skeletons & X-ray gizmo overlays
            if let Some((slice, vert_count)) = debug_depth_slice {
                pass.set_pipeline(self.debug_line_depth_pipeline)?;
                pass.set_bind_group(0, self.debug_line_bg)?;
                pass.set_vertex_buffer_slice(
                    0,
                    slice.buffer,
                    slice.offset,
                    Some(slice.size_bytes),
                )?;
                pass.draw(0..vert_count, 0..1);
            }
            if let Some((slice, vert_count)) = debug_overlay_slice {
                pass.set_pipeline(self.debug_line_overlay_pipeline)?;
                pass.set_bind_group(0, self.debug_line_bg)?;
                pass.set_vertex_buffer_slice(
                    0,
                    slice.buffer,
                    slice.offset,
                    Some(slice.size_bytes),
                )?;
                pass.draw(0..vert_count, 0..1);
            }
            Ok(())
        })?;

        // Pass C1a: Full-res camera-relative projected 3D box decals (Alpha + Additive onto resolved HDR)
        if !prepared_decals.is_empty()
            && let Some(dres) = &self.decals
        {
            let decal_prepass_desc = RenderPassDesc {
                label: "decal_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    dres.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(dres.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &decal_prepass_desc, |pass| {
                let mut active_pipe = dres.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, dres.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            dres.prepass_pipeline,
                            dres.prepass_double_sided_pipeline,
                            dres.prepass_cw_pipeline,
                            dres.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "decal_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            dres.prepass_pipeline,
                            dres.prepass_double_sided_pipeline,
                            dres.prepass_cw_pipeline,
                            dres.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            dres.prepass_double_sided_pipeline
                        } else {
                            dres.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "decal_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "decal_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            let decal_proj_desc = RenderPassDesc {
                label: "decal_project_3d".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(self.hdr_color_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &decal_proj_desc, |pass| {
                let mut active_blend: Option<DecalBlend3d> = None;
                let mut active_bg: Option<BindGroupHandle> = None;
                pass.set_bind_group(0, dres.pass_bg)?;
                pass.set_vertex_buffer(0, dres.cube_vtx_buf)?;
                pass.set_vertex_buffer(1, dres.decal_idx_buf)?;
                pass.set_index_buffer(dres.cube_idx_buf, IndexFormat::Uint32)?;
                for (slot, &(blend, mat_slot)) in prepared_decals.iter().enumerate() {
                    if active_blend != Some(blend) {
                        active_blend = Some(blend);
                        pass.set_pipeline(match blend {
                            DecalBlend3d::Alpha => dres.alpha_pipeline,
                            DecalBlend3d::Additive => dres.additive_pipeline,
                        })?;
                    }
                    let target_bg = if mat_slot == 0 {
                        dres.default_albedo_bg
                    } else {
                        dres.material_albedo_bgs
                            .iter()
                            .find_map(|(k, bg)| (*k == mat_slot).then_some(*bg))
                            .unwrap_or(dres.default_albedo_bg)
                    };
                    if active_bg != Some(target_bg) {
                        active_bg = Some(target_bg);
                        pass.set_bind_group(1, target_bg)?;
                    }
                    let slot_u32 = u32::try_from(slot).unwrap_or(0);
                    pass.draw_indexed(0..36, 0, slot_u32..(slot_u32 + 1));
                }
                Ok(())
            })?;
        }

        // Pass C1a-water: 3D animated Gerstner water planes with depth-based absorption & shoreline foam
        if water_planes_drawn > 0
            && let Some(w3d) = &self.water3d
        {
            let water_prepass_desc = RenderPassDesc {
                label: "water3d_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    w3d.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(w3d.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &water_prepass_desc, |pass| {
                let mut active_pipe = w3d.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, w3d.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            w3d.prepass_pipeline,
                            w3d.prepass_double_sided_pipeline,
                            w3d.prepass_cw_pipeline,
                            w3d.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "water3d_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            w3d.prepass_pipeline,
                            w3d.prepass_double_sided_pipeline,
                            w3d.prepass_cw_pipeline,
                            w3d.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            w3d.prepass_double_sided_pipeline
                        } else {
                            w3d.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "water3d_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "water3d_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            let water_desc = RenderPassDesc {
                label: "water3d_surface_3d".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(self.hdr_color_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &water_desc, |pass| {
                pass.set_pipeline(w3d.water_pipeline)?;
                pass.set_vertex_buffer(0, w3d.grid_vtx_buf)?;
                pass.set_index_buffer(w3d.grid_idx_buf, IndexFormat::Uint32)?;
                let count = usize::try_from(water_planes_drawn).unwrap_or(0);
                for &bg in &w3d.plane_bgs[..count] {
                    pass.set_bind_group(0, bg)?;
                    pass.draw_indexed(0..w3d.grid_idx_count, 0, 0..1);
                }
                Ok(())
            })?;
        }

        // Pass C1a-volumetric: Half-res CSM raymarched volumetric sun god-rays + bilateral HDR additive composite
        if volumetric_light_enabled && let Some(vol) = &self.volumetric {
            let vol_prepass_desc = RenderPassDesc {
                label: "volumetric_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    vol.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(vol.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &vol_prepass_desc, |pass| {
                let mut active_pipe = vol.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, vol.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            vol.prepass_pipeline,
                            vol.prepass_double_sided_pipeline,
                            vol.prepass_cw_pipeline,
                            vol.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "volumetric_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            vol.prepass_pipeline,
                            vol.prepass_double_sided_pipeline,
                            vol.prepass_cw_pipeline,
                            vol.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            vol.prepass_double_sided_pipeline
                        } else {
                            vol.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "volumetric_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "volumetric_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            let vol_ray_desc = RenderPassDesc {
                label: "volumetric_raymarch_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    vol.vol_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &vol_ray_desc, |pass| {
                pass.set_pipeline(vol.raymarch_pipeline)?;
                pass.set_bind_group(0, vol.raymarch_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;

            let vol_comp_desc = RenderPassDesc {
                label: "volumetric_composite_3d".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(self.hdr_color_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &vol_comp_desc, |pass| {
                pass.set_pipeline(vol.composite_pipeline)?;
                pass.set_bind_group(0, vol.composite_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        // Pass C1b (Removable Ssr3dFeature): half-res MRT Normal+Depth + Roughness/Metallic prepass -> view-space raymarch
        if ssr_enabled && let Some(ssr) = &self.ssr {
            let ssr_prepass_desc = RenderPassDesc {
                label: "ssr_prepass_3d".to_owned(),
                color_attachments: vec![
                    ColorAttachment::clear_texture(
                        ssr.gbuf_nd_tex,
                        ClearColor {
                            r: 0.5,
                            g: 0.5,
                            b: 1.0,
                            a: 1.0,
                        },
                    ),
                    ColorAttachment::clear_texture(
                        ssr.gbuf_mat_tex,
                        ClearColor {
                            r: 1.0,
                            g: 0.0,
                            b: 1.0,
                            a: 1.0,
                        },
                    ),
                ],
                depth_attachment: Some(DepthAttachment::clear(ssr.gbuf_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &ssr_prepass_desc, |pass| {
                let mut active_pipe = ssr.prepass_pipeline;
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, ssr.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !matches!(item.material.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            ssr.prepass_pipeline,
                            ssr.prepass_double_sided_pipeline,
                            ssr.prepass_cw_pipeline,
                            ssr.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssr_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(batch.material.alpha_mode, AlphaMode3d::Opaque)
                        || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            ssr.prepass_pipeline,
                            ssr.prepass_double_sided_pipeline,
                            ssr.prepass_cw_pipeline,
                            ssr.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(mat.alpha_mode, AlphaMode3d::Opaque) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            ssr.prepass_double_sided_pipeline
                        } else {
                            ssr.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssr_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "ssr_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            let ssr_trace_desc = RenderPassDesc {
                label: "ssr_trace_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    ssr.color_tex,
                    ClearColor {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    },
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &ssr_trace_desc, |pass| {
                pass.set_pipeline(ssr.trace_pipeline)?;
                pass.set_bind_group(0, ssr.trace_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        // Pass C1c (Lazy Cinema Bokeh Depth-of-Field): full-res linear-depth prepass + 16-tap Vogel bokeh onto HDR before Bloom/Tonemap
        if dof_enabled && let Some(dof) = &self.dof {
            let dof_prepass_desc = RenderPassDesc {
                label: "dof_prepass_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    dof.prepass_tex,
                    ClearColor {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    },
                )],
                depth_attachment: Some(DepthAttachment::clear(dof.prepass_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &dof_prepass_desc, |pass| {
                let mut active_pipe = dof.prepass_pipeline;
                let mut bound_mat_bg =
                    self.resolve_material_bind_group(MaterialTexturesHandle3d::default());
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, dof.prepass_frame_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                pass.set_bind_group(2, bound_mat_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if !matches!(
                            item.material.alpha_mode,
                            AlphaMode3d::Opaque | AlphaMode3d::Mask { .. }
                        ) {
                            continue;
                        }
                        if let Some(cpu_batch) = &cpu_cull_batch
                            && cpu_batch.forward[i].instance_count == 0
                        {
                            continue;
                        }
                        let target_pipe = select_4way_pipeline(
                            dof.prepass_pipeline,
                            dof.prepass_double_sided_pipeline,
                            dof.prepass_cw_pipeline,
                            dof.prepass_double_sided_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg =
                                self.resolve_material_bind_group(item.material.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let i_u32 = u32::try_from(i).unwrap_or(0);
                        let inst_off = ring_slice
                            .offset
                            .checked_add(u64::from(i_u32).saturating_mul(INSTANCE_GPU_3D_STRIDE))
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "dof_prepass::instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        if let Some(fcull) = &self.compute_frustum_cull {
                            pass.draw_indexed_indirect(
                                fcull.indirect_draws_buf,
                                IndirectBatch3d::forward_offset_bytes(i_u32),
                            )?;
                        } else {
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }
                for batch in &prepared_batches {
                    if !matches!(
                        batch.material.alpha_mode,
                        AlphaMode3d::Opaque | AlphaMode3d::Mask { .. }
                    ) || batch.visible_count == 0
                    {
                        continue;
                    }
                    if let Some(slice) = batch.visible_slice {
                        let target_pipe = select_4way_pipeline(
                            dof.prepass_pipeline,
                            dof.prepass_double_sided_pipeline,
                            dof.prepass_cw_pipeline,
                            dof.prepass_double_sided_cw_pipeline,
                            batch.material.double_sided,
                            batch.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(batch.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg =
                                self.resolve_material_bind_group(batch.material.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh = &self.meshes[batch.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            slice.buffer,
                            slice.offset,
                            Some(slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.visible_count);
                    }
                }
                if let Some(ref dplan) = debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if !matches!(
                            mat.alpha_mode,
                            AlphaMode3d::Opaque | AlphaMode3d::Mask { .. }
                        ) {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            dof.prepass_double_sided_pipeline
                        } else {
                            dof.prepass_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(mat.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg = self.resolve_material_bind_group(mat.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "dof_prepass::debris_offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "dof_prepass::debris_size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            enc.copy_texture_to_texture_mip(
                gpu,
                self.hdr_color_tex,
                0,
                dof.hdr_snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let dof_desc = RenderPassDesc {
                label: "dof_bokeh_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.hdr_color_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &dof_desc, |pass| {
                pass.set_pipeline(dof.dof_pipeline)?;
                pass.set_bind_group(0, dof.dof_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        // Pass C2 (Removable HdrBloom3dFeature): bright extract -> blur H -> blur V
        if bloom_enabled && let Some(bloom) = &self.bloom {
            let extract_desc = RenderPassDesc {
                label: "bloom_extract_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    bloom.ping_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &extract_desc, |pass| {
                pass.set_pipeline(bloom.extract_pipeline)?;
                pass.set_bind_group(0, bloom.extract_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;

            let blur_h_desc = RenderPassDesc {
                label: "bloom_blur_h_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    bloom.pong_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &blur_h_desc, |pass| {
                pass.set_pipeline(bloom.blur_pipeline)?;
                pass.set_bind_group(0, bloom.blur_h_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;

            let blur_v_desc = RenderPassDesc {
                label: "bloom_blur_v_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    bloom.ping_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &blur_v_desc, |pass| {
                pass.set_pipeline(bloom.blur_pipeline)?;
                pass.set_bind_group(0, bloom.blur_v_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        let ext_attachment = |ext: ExternalTarget3d| ColorAttachment {
            target: ColorTarget::Texture(ext.texture),
            resolve_target: None,
            load: match ext.load_op {
                TargetLoadOp3d::Clear(c) => LoadOp::Clear(c),
                TargetLoadOp3d::Load => LoadOp::Load,
            },
            store: StoreOp::Store,
        };

        // Pass D: Declared TonemapPass -> always populate offscreen LDR (`self.ldr_color_tex`),
        // plus external target when Tonemap is terminal.
        {
            let tonemap_desc = RenderPassDesc {
                label: "tonemap_ldr_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.ldr_color_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &tonemap_desc, |pass| {
                pass.set_pipeline(self.tonemap_ldr_pipeline)?;
                pass.set_bind_group(0, self.tonemap_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }
        if let (true, Some(ext), Some(ext_pipe)) =
            (ext_tonemap_terminal, external_target, ext_terminal_pipe)
        {
            let [vp_x, vp_y, vp_w, vp_h] = ext.viewport_rect_px;
            let tonemap_desc = RenderPassDesc {
                label: "tonemap_ext_3d".to_owned(),
                color_attachments: vec![ext_attachment(ext)],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &tonemap_desc, |pass| {
                pass.set_viewport(
                    coord_u32_to_f32_3d(vp_x),
                    coord_u32_to_f32_3d(vp_y),
                    dim_u32_to_f32_3d(vp_w),
                    dim_u32_to_f32_3d(vp_h),
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(vp_x, vp_y, vp_w, vp_h);
                pass.set_pipeline(ext_pipe)?;
                pass.set_bind_group(0, self.tonemap_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
        }

        // Optional FXAA 3.11 pass on tonemapped LDR (always keeps `self.ldr_color_tex` current, plus external target when FXAA is terminal)
        if fxaa_enabled && let Some(fxaa) = &self.fxaa {
            enc.copy_texture_to_texture_mip(
                gpu,
                self.ldr_color_tex,
                0,
                fxaa.ldr_snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let fxaa_ldr_desc = RenderPassDesc {
                label: "fxaa_ldr_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.ldr_color_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &fxaa_ldr_desc, |pass| {
                pass.set_pipeline(fxaa.fxaa_ldr_pipeline)?;
                pass.set_bind_group(0, fxaa.fxaa_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
            if let (true, Some(ext), Some(ext_pipe)) =
                (ext_fxaa_terminal, external_target, ext_terminal_pipe)
            {
                let [vp_x, vp_y, vp_w, vp_h] = ext.viewport_rect_px;
                let fxaa_desc = RenderPassDesc {
                    label: "fxaa_ext_3d".to_owned(),
                    color_attachments: vec![ext_attachment(ext)],
                    depth_attachment: None,
                };
                enc.render_pass(gpu, None, &fxaa_desc, |pass| {
                    pass.set_viewport(
                        coord_u32_to_f32_3d(vp_x),
                        coord_u32_to_f32_3d(vp_y),
                        dim_u32_to_f32_3d(vp_w),
                        dim_u32_to_f32_3d(vp_h),
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(vp_x, vp_y, vp_w, vp_h);
                    pass.set_pipeline(ext_pipe)?;
                    pass.set_bind_group(0, fxaa.fxaa_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                })?;
            }
        }

        // Optional GPU Object/Instance-ID + Screen-Space 3D Entity Selection Silhouette Outline Pass
        if selection_outline_enabled && let Some(sel) = &self.selection_id {
            let id_desc = RenderPassDesc {
                label: "object_id_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    sel.object_id_tex,
                    ClearColor::TRANSPARENT,
                )],
                depth_attachment: Some(DepthAttachment::clear(sel.object_id_depth_tex, 1.0)),
            };
            enc.render_pass(gpu, None, &id_desc, |pass| {
                let mut active_pipe = sel.id_pipeline;
                let mut bound_mat_bg =
                    self.resolve_material_bind_group(MaterialTexturesHandle3d::default());
                pass.set_pipeline(active_pipe)?;
                pass.set_bind_group(0, sel.id_pass_bg)?;
                pass.set_bind_group(1, self.object_bg)?;
                pass.set_bind_group(2, bound_mat_bg)?;
                if let Some(ring_slice) = instance_slice {
                    for (i, item) in scene.items[..active_item_count].iter().enumerate() {
                        if matches!(item.material.alpha_mode, AlphaMode3d::Blend)
                            && item.material.opacity <= 0.001
                        {
                            continue;
                        }
                        let target_pipe = select_3way_cull_pipeline(
                            sel.id_pipeline,
                            sel.id_double_sided_pipeline,
                            sel.id_cw_pipeline,
                            item.material.double_sided,
                            item_mirrored[i],
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(item.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg =
                                self.resolve_material_bind_group(item.material.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh = self
                            .meshes
                            .get(usize::try_from(item.mesh.0).unwrap_or(usize::MAX))
                            .ok_or_else(|| GpuError::InvalidDescriptor {
                                field: "DrawItem3d.mesh",
                                detail: format!("unknown MeshHandle3d({})", item.mesh.0),
                            })?;
                        let inst_off = ring_slice
                            .offset
                            .checked_add(
                                u64::try_from(i)
                                    .unwrap_or(0)
                                    .saturating_mul(INSTANCE_GPU_3D_STRIDE),
                            )
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "selection_object_id::item_instance_offset",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            ring_slice.buffer,
                            inst_off,
                            Some(INSTANCE_GPU_3D_STRIDE),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
                for pb in &prepared_batches {
                    if matches!(pb.material.alpha_mode, AlphaMode3d::Blend)
                        && pb.material.opacity <= 0.001
                    {
                        continue;
                    }
                    if let Some(vis_slice) = pb.visible_slice {
                        let target_pipe = select_3way_cull_pipeline(
                            sel.id_pipeline,
                            sel.id_double_sided_pipeline,
                            sel.id_cw_pipeline,
                            pb.material.double_sided,
                            pb.mirrored,
                        );
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(pb.material.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg = self.resolve_material_bind_group(pb.material.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh = &self.meshes[pb.mesh_index];
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            vis_slice.buffer,
                            vis_slice.offset,
                            Some(vis_slice.size_bytes),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..pb.visible_count);
                    }
                }
                if let Some(dplan) = &debris_plan {
                    for bucket in &dplan.buckets[..dplan.bucket_count] {
                        if bucket.visible_count == 0 {
                            continue;
                        }
                        let m_idx = usize::from(bucket.material_slot);
                        if m_idx >= dplan.mat_count {
                            continue;
                        }
                        let mat = dplan.mat_materials[m_idx];
                        if matches!(mat.alpha_mode, AlphaMode3d::Blend) && mat.opacity <= 0.001 {
                            continue;
                        }
                        let target_pipe = if mat.double_sided {
                            sel.id_double_sided_pipeline
                        } else {
                            sel.id_pipeline
                        };
                        if target_pipe != active_pipe {
                            active_pipe = target_pipe;
                            pass.set_pipeline(target_pipe)?;
                        }
                        if matches!(mat.alpha_mode, AlphaMode3d::Mask { .. }) {
                            let target_bg = self.resolve_material_bind_group(mat.textures);
                            if target_bg != bound_mat_bg {
                                pass.set_bind_group(2, target_bg)?;
                                bound_mat_bg = target_bg;
                            }
                        }
                        let mesh_idx = if bucket.lod == 0 {
                            dplan.mat_lod0_mesh[m_idx]
                        } else {
                            dplan.mat_lod1_mesh[m_idx]
                        };
                        let mesh = &self.meshes[mesh_idx];
                        let byte_off = u64::from(bucket.visible_offset)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "selection_object_id_debris::offset",
                            })?;
                        let byte_len = u64::from(bucket.visible_count)
                            .checked_mul(INSTANCE_GPU_3D_STRIDE)
                            .ok_or(GpuError::ArithmeticOverflow {
                                context: "selection_object_id_debris::size",
                            })?;
                        pass.set_vertex_buffer(0, mesh.vertex_buf)?;
                        pass.set_vertex_buffer_slice(
                            1,
                            dplan.visible_buf,
                            byte_off,
                            Some(byte_len),
                        )?;
                        pass.set_index_buffer(mesh.index_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.visible_count);
                    }
                }
                Ok(())
            })?;

            enc.copy_texture_to_texture_mip(
                gpu,
                self.ldr_color_tex,
                0,
                sel.ldr_snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let sel_ldr_desc = RenderPassDesc {
                label: "selection_outline_ldr_3d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.ldr_color_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            };
            enc.render_pass(gpu, None, &sel_ldr_desc, |pass| {
                pass.set_pipeline(sel.outline_ldr_pipeline)?;
                pass.set_bind_group(0, sel.outline_bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            })?;
            if let (true, Some(ext), Some(ext_pipe)) =
                (ext_sel_terminal, external_target, ext_terminal_pipe)
            {
                let [vp_x, vp_y, vp_w, vp_h] = ext.viewport_rect_px;
                let sel_desc = RenderPassDesc {
                    label: "selection_outline_ext_3d".to_owned(),
                    color_attachments: vec![ext_attachment(ext)],
                    depth_attachment: None,
                };
                enc.render_pass(gpu, None, &sel_desc, |pass| {
                    pass.set_viewport(
                        coord_u32_to_f32_3d(vp_x),
                        coord_u32_to_f32_3d(vp_y),
                        dim_u32_to_f32_3d(vp_w),
                        dim_u32_to_f32_3d(vp_h),
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(vp_x, vp_y, vp_w, vp_h);
                    pass.set_pipeline(ext_pipe)?;
                    pass.set_bind_group(0, sel.outline_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                })?;
            }
        }

        // Present the final post-LDR stage (Selection Outline > FXAA > Tonemap) to swapchain surface once.
        if let Some(frame) = surface {
            if selection_outline_enabled
                && let Some(sel) = &self.selection_id
                && let Some(present_pipe) = sel.outline_present_pipeline
            {
                let present_desc = RenderPassDesc {
                    label: "selection_outline_present_3d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_surface(ClearColor::BLACK)],
                    depth_attachment: None,
                };
                enc.render_pass(gpu, Some(frame), &present_desc, |pass| {
                    pass.set_pipeline(present_pipe)?;
                    pass.set_bind_group(0, sel.outline_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                })?;
            } else if fxaa_enabled
                && let Some(fxaa) = &self.fxaa
                && let Some(present_pipe) = fxaa.fxaa_present_pipeline
            {
                let present_desc = RenderPassDesc {
                    label: "fxaa_present_3d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_surface(ClearColor::BLACK)],
                    depth_attachment: None,
                };
                enc.render_pass(gpu, Some(frame), &present_desc, |pass| {
                    pass.set_pipeline(present_pipe)?;
                    pass.set_bind_group(0, fxaa.fxaa_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                })?;
            } else if let Some(present_pipe) = self.tonemap_present_pipeline {
                let present_desc = RenderPassDesc {
                    label: "tonemap_present_3d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_surface(ClearColor::BLACK)],
                    depth_attachment: None,
                };
                enc.render_pass(gpu, Some(frame), &present_desc, |pass| {
                    pass.set_pipeline(present_pipe)?;
                    pass.set_bind_group(0, self.tonemap_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                })?;
            }
        }

        let active_features = self
            .compiled_plan
            .feature_statuses
            .iter()
            .filter_map(|(name, status)| {
                matches!(status, FeatureStatus::Active).then_some(name.clone())
            })
            .collect();

        Ok(Frame3dStats {
            tier: gpu.capabilities().tier,
            resource_table_mode: self.texture_table.mode(),
            msaa_samples: self.active_msaa_samples,
            used_compute_clusters: self.use_compute_clusters,
            used_gpu_frustum_culling: self.compute_frustum_cull.is_some(),
            used_gpu_hiz_occlusion,
            cpu_culled_items,
            shadows_enabled,
            ssao_enabled,
            ssr_enabled,
            cel_outlines_enabled,
            bloom_enabled,
            used_hdr_float: self.used_hdr_float,
            cluster_count: CLUSTER_COUNT,
            active_point_lights,
            shadow_draws,
            spot_shadow_lights_active,
            spot_shadow_draws,
            point_shadow_lights_active,
            point_shadow_draws,
            forward_draws,
            transparent_draws,
            outline_draws,
            instanced_batches_drawn,
            instanced_instances_drawn,
            instanced_instances_culled,
            debug_line_segments_drawn,
            billboard_quads_drawn,
            decals_drawn,
            water_planes_drawn,
            volumetric_light_enabled,
            dof_enabled,
            fxaa_enabled,
            selection_outline_enabled,
            color_lut_active: !scene.debug_view.is_diagnostic() && pfx.lut_intensity > 0.0001,
            foliage_instances_drawn,
            foliage_instances_culled,
            debris_structural_drawn: debris_report.structural_drawn,
            debris_rubble_drawn: debris_report.rubble_drawn,
            debris_cosmetic_drawn: debris_report.cosmetic_drawn,
            debris_cosmetic_dropped: debris_report.cosmetic_dropped,
            debris_frustum_culled: debris_report.frustum_culled,
            debris_forward_draws,
            debris_shadow_draws,
            debris_lod0_drawn: debris_report.lod0_drawn,
            debris_lod1_drawn: debris_report.lod1_drawn,
            material_bind_group_switches,
            active_features,
        })
    }

    /// Destroys all GPU handles owned by this renderer cleanly.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for m in self.meshes.drain(..) {
            gpu.destroy_buffer(m.vertex_buf)?;
            gpu.destroy_buffer(m.index_buf)?;
        }
        match self.probe_capture.prefilter {
            ProbePrefilterBackend::Compute {
                staging_buf,
                bgl,
                mip_bgs,
                shader,
                pipeline,
            } => {
                gpu.destroy_compute_pipeline(pipeline)?;
                gpu.destroy_shader(shader)?;
                for bg in mip_bgs {
                    gpu.destroy_bind_group(bg)?;
                }
                gpu.destroy_bind_group_layout(bgl)?;
                gpu.destroy_buffer(staging_buf)?;
            }
            ProbePrefilterBackend::Fragment {
                scratch_tex,
                bgl,
                mip_bgs,
                shader,
                pipeline,
            } => {
                gpu.destroy_render_pipeline(pipeline)?;
                gpu.destroy_shader(shader)?;
                for bg in mip_bgs {
                    gpu.destroy_bind_group(bg)?;
                }
                gpu.destroy_bind_group_layout(bgl)?;
                gpu.destroy_texture(scratch_tex)?;
            }
        }
        for ubo in self.probe_capture.mip_ubos {
            gpu.destroy_buffer(ubo)?;
        }
        gpu.destroy_render_pipeline(self.probe_capture.stitch_pipeline)?;
        gpu.destroy_shader(self.probe_capture.stitch_shader)?;
        gpu.destroy_bind_group(self.probe_capture.stitch_bg)?;
        gpu.destroy_bind_group_layout(self.probe_capture.stitch_bgl)?;
        gpu.destroy_buffer(self.probe_capture.stitch_ubo)?;
        gpu.destroy_texture(self.probe_capture.oct_capture_tex)?;
        for set in self.shared_depth_ldr.drain(..) {
            gpu.destroy_render_pipeline(set.trans_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(set.trans_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(set.trans_cw_pipeline)?;
            gpu.destroy_render_pipeline(set.trans_pipeline)?;
            gpu.destroy_render_pipeline(set.opaque_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(set.opaque_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(set.opaque_cw_pipeline)?;
            gpu.destroy_render_pipeline(set.opaque_pipeline)?;
        }
        if let Some(deb) = self.debris3d.take() {
            gpu.destroy_buffer(deb.shadow_instance_buf)?;
            gpu.destroy_buffer(deb.visible_instance_buf)?;
        }
        if let Some(fol) = self.foliage.take() {
            gpu.destroy_render_pipeline(fol.pipeline)?;
            gpu.destroy_shader(fol.shader)?;
            for bg in fol.field_bgs {
                gpu.destroy_bind_group(bg)?;
            }
            gpu.destroy_bind_group_layout(fol.bgl)?;
            for ubo in fol.field_ubos {
                gpu.destroy_buffer(ubo)?;
            }
            gpu.destroy_buffer(fol.inst_buf)?;
            gpu.destroy_buffer(fol.tuft_idx_buf)?;
            gpu.destroy_buffer(fol.tuft_vtx_buf)?;
        }
        if let Some(dp) = self.depth_pin.take() {
            gpu.destroy_render_pipeline(dp.pin_cw_pipeline)?;
            gpu.destroy_render_pipeline(dp.pin_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(dp.pin_pipeline)?;
            gpu.destroy_texture(dp.depth_rgba8_tex)?;
        }
        if let Some(sel) = self.selection_id.take() {
            for (_, p) in sel.outline_ext_pipelines {
                gpu.destroy_render_pipeline(p)?;
            }
            if let Some(p) = sel.outline_present_pipeline {
                gpu.destroy_render_pipeline(p)?;
            }
            gpu.destroy_render_pipeline(sel.outline_ldr_pipeline)?;
            gpu.destroy_shader(sel.outline_shader)?;
            gpu.destroy_bind_group(sel.outline_bg)?;
            gpu.destroy_bind_group_layout(sel.outline_bgl)?;
            gpu.destroy_render_pipeline(sel.id_cw_pipeline)?;
            gpu.destroy_render_pipeline(sel.id_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(sel.id_pipeline)?;
            gpu.destroy_shader(sel.id_shader)?;
            gpu.destroy_bind_group(sel.id_pass_bg)?;
            gpu.destroy_bind_group_layout(sel.id_pass_bgl)?;
            gpu.destroy_buffer(sel.outline_ubo)?;
            gpu.destroy_buffer(sel.id_pass_ubo)?;
            gpu.destroy_sampler(sel.nearest_sampler)?;
            gpu.destroy_texture(sel.ldr_snapshot_tex)?;
            gpu.destroy_texture(sel.object_id_depth_tex)?;
            gpu.destroy_texture(sel.object_id_tex)?;
        }
        if let Some(fxaa) = self.fxaa.take() {
            for (_, p) in fxaa.fxaa_ext_pipelines {
                gpu.destroy_render_pipeline(p)?;
            }
            if let Some(p) = fxaa.fxaa_present_pipeline {
                gpu.destroy_render_pipeline(p)?;
            }
            gpu.destroy_render_pipeline(fxaa.fxaa_ldr_pipeline)?;
            gpu.destroy_shader(fxaa.fxaa_shader)?;
            gpu.destroy_bind_group(fxaa.fxaa_bg)?;
            gpu.destroy_bind_group_layout(fxaa.fxaa_bgl)?;
            gpu.destroy_buffer(fxaa.fxaa_ubo)?;
            gpu.destroy_texture(fxaa.ldr_snapshot_tex)?;
        }
        if let Some(dof) = self.dof.take() {
            gpu.destroy_render_pipeline(dof.dof_pipeline)?;
            gpu.destroy_shader(dof.dof_shader)?;
            gpu.destroy_bind_group(dof.dof_bg)?;
            gpu.destroy_bind_group_layout(dof.dof_bgl)?;
            gpu.destroy_buffer(dof.dof_ubo)?;
            gpu.destroy_sampler(dof.nearest_sampler)?;
            gpu.destroy_render_pipeline(dof.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(dof.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(dof.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(dof.prepass_pipeline)?;
            gpu.destroy_shader(dof.prepass_shader)?;
            gpu.destroy_bind_group(dof.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(dof.prepass_frame_bgl)?;
            gpu.destroy_texture(dof.hdr_snapshot_tex)?;
            gpu.destroy_texture(dof.prepass_depth_tex)?;
            gpu.destroy_texture(dof.prepass_tex)?;
        }
        if let Some(v) = self.volumetric.take() {
            gpu.destroy_render_pipeline(v.composite_pipeline)?;
            gpu.destroy_shader(v.composite_shader)?;
            gpu.destroy_bind_group(v.composite_bg)?;
            gpu.destroy_bind_group_layout(v.composite_bgl)?;
            gpu.destroy_buffer(v.composite_ubo)?;
            gpu.destroy_render_pipeline(v.raymarch_pipeline)?;
            gpu.destroy_shader(v.raymarch_shader)?;
            gpu.destroy_bind_group(v.raymarch_bg)?;
            gpu.destroy_bind_group_layout(v.raymarch_bgl)?;
            gpu.destroy_buffer(v.raymarch_ubo)?;
            gpu.destroy_sampler(v.nearest_sampler)?;
            gpu.destroy_render_pipeline(v.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(v.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(v.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(v.prepass_pipeline)?;
            gpu.destroy_shader(v.prepass_shader)?;
            gpu.destroy_bind_group(v.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(v.prepass_frame_bgl)?;
            gpu.destroy_texture(v.vol_tex)?;
            gpu.destroy_texture(v.prepass_depth_tex)?;
            gpu.destroy_texture(v.prepass_tex)?;
        }
        if let Some(w) = self.water3d.take() {
            gpu.destroy_render_pipeline(w.water_pipeline)?;
            gpu.destroy_shader(w.water_shader)?;
            for bg in w.plane_bgs {
                gpu.destroy_bind_group(bg)?;
            }
            gpu.destroy_bind_group_layout(w.water_bgl)?;
            for ubo in w.plane_ubos {
                gpu.destroy_buffer(ubo)?;
            }
            gpu.destroy_buffer(w.grid_idx_buf)?;
            gpu.destroy_buffer(w.grid_vtx_buf)?;
            gpu.destroy_sampler(w.nearest_sampler)?;
            gpu.destroy_render_pipeline(w.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(w.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(w.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(w.prepass_pipeline)?;
            gpu.destroy_shader(w.prepass_shader)?;
            gpu.destroy_bind_group(w.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(w.prepass_frame_bgl)?;
            gpu.destroy_texture(w.prepass_depth_tex)?;
            gpu.destroy_texture(w.prepass_tex)?;
        }
        if let Some(d) = self.decals.take() {
            gpu.destroy_render_pipeline(d.additive_pipeline)?;
            gpu.destroy_render_pipeline(d.alpha_pipeline)?;
            gpu.destroy_shader(d.decal_shader)?;
            for (_, bg) in d.material_albedo_bgs {
                gpu.destroy_bind_group(bg)?;
            }
            gpu.destroy_bind_group(d.default_albedo_bg)?;
            gpu.destroy_bind_group_layout(d.albedo_bgl)?;
            gpu.destroy_bind_group(d.pass_bg)?;
            gpu.destroy_bind_group_layout(d.pass_bgl)?;
            gpu.destroy_buffer(d.table_ubo)?;
            gpu.destroy_buffer(d.pass_ubo)?;
            gpu.destroy_buffer(d.decal_idx_buf)?;
            gpu.destroy_buffer(d.cube_idx_buf)?;
            gpu.destroy_buffer(d.cube_vtx_buf)?;
            gpu.destroy_sampler(d.nearest_sampler)?;
            gpu.destroy_render_pipeline(d.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(d.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(d.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(d.prepass_pipeline)?;
            gpu.destroy_shader(d.prepass_shader)?;
            gpu.destroy_bind_group(d.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(d.prepass_frame_bgl)?;
            gpu.destroy_texture(d.prepass_depth_tex)?;
            gpu.destroy_texture(d.prepass_tex)?;
        }
        if let Some(hiz) = self.hiz_build.take() {
            gpu.destroy_compute_pipeline(hiz.build_pipeline)?;
            gpu.destroy_shader(hiz.build_shader)?;
            for bg in hiz.level_bgs {
                gpu.destroy_bind_group(bg)?;
            }
            gpu.destroy_bind_group_layout(hiz.build_bgl)?;
            for ubo in hiz.level_ubos {
                gpu.destroy_buffer(ubo)?;
            }
            gpu.destroy_render_pipeline(hiz.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(hiz.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(hiz.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(hiz.prepass_pipeline)?;
            gpu.destroy_shader(hiz.prepass_shader)?;
            gpu.destroy_bind_group(hiz.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(hiz.prepass_frame_bgl)?;
            gpu.destroy_texture(hiz.prepass_depth_tex)?;
            gpu.destroy_texture(hiz.prepass_tex)?;
        }
        if let Some(fc) = self.compute_frustum_cull.take() {
            gpu.destroy_compute_pipeline(fc.cull_pipeline)?;
            gpu.destroy_shader(fc.cull_shader)?;
            gpu.destroy_bind_group(fc.cull_bg)?;
            gpu.destroy_bind_group_layout(fc.cull_bgl)?;
            gpu.destroy_buffer(fc.hiz_pyramid_buf)?;
            gpu.destroy_buffer(fc.indirect_draws_buf)?;
            gpu.destroy_buffer(fc.cull_objects_buf)?;
            gpu.destroy_buffer(fc.cull_uniform_buf)?;
        }
        if let Some(c) = self.compute_clusters.take() {
            gpu.destroy_compute_pipeline(c.cull_pipeline)?;
            gpu.destroy_shader(c.cull_shader)?;
            gpu.destroy_bind_group(c.cull_bg)?;
            gpu.destroy_bind_group_layout(c.cull_bgl)?;
            gpu.destroy_buffer(c.cull_uniform_buf)?;
        }
        if let Some(b) = self.bloom.take() {
            gpu.destroy_render_pipeline(b.blur_pipeline)?;
            gpu.destroy_shader(b.blur_shader)?;
            gpu.destroy_render_pipeline(b.extract_pipeline)?;
            gpu.destroy_shader(b.extract_shader)?;
            gpu.destroy_bind_group(b.blur_v_bg)?;
            gpu.destroy_bind_group(b.blur_h_bg)?;
            gpu.destroy_bind_group(b.extract_bg)?;
            gpu.destroy_bind_group_layout(b.pass_bgl)?;
            gpu.destroy_buffer(b.blur_v_uniform_buf)?;
            gpu.destroy_buffer(b.blur_h_uniform_buf)?;
            gpu.destroy_buffer(b.extract_uniform_buf)?;
            gpu.destroy_texture(b.pong_tex)?;
            gpu.destroy_texture(b.ping_tex)?;
        }
        if let Some(r) = self.ssr.take() {
            gpu.destroy_render_pipeline(r.trace_pipeline)?;
            gpu.destroy_shader(r.trace_shader)?;
            gpu.destroy_bind_group(r.trace_bg)?;
            gpu.destroy_bind_group_layout(r.trace_bgl)?;
            gpu.destroy_render_pipeline(r.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(r.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(r.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(r.prepass_pipeline)?;
            gpu.destroy_shader(r.prepass_shader)?;
            gpu.destroy_bind_group(r.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(r.prepass_frame_bgl)?;
            gpu.destroy_buffer(r.ssr_uniform_buf)?;
            gpu.destroy_texture(r.color_tex)?;
            gpu.destroy_texture(r.gbuf_depth_tex)?;
            gpu.destroy_texture(r.gbuf_mat_tex)?;
            gpu.destroy_texture(r.gbuf_nd_tex)?;
            gpu.destroy_sampler(r.nearest_sampler)?;
        }
        if let Some(o) = self.cel_outline.take() {
            gpu.destroy_render_pipeline(o.cw_pipeline)?;
            gpu.destroy_render_pipeline(o.pipeline)?;
            gpu.destroy_shader(o.shader)?;
            gpu.destroy_bind_group(o.frame_bg)?;
            gpu.destroy_bind_group_layout(o.frame_bgl)?;
        }
        if let Some(s) = self.ssao.take() {
            gpu.destroy_render_pipeline(s.blur_pipeline)?;
            gpu.destroy_shader(s.blur_shader)?;
            gpu.destroy_render_pipeline(s.occ_pipeline)?;
            gpu.destroy_shader(s.occ_shader)?;
            gpu.destroy_bind_group(s.blur_v_bg)?;
            gpu.destroy_bind_group(s.blur_h_bg)?;
            gpu.destroy_bind_group(s.occ_bg)?;
            gpu.destroy_bind_group_layout(s.quad_bgl)?;
            gpu.destroy_render_pipeline(s.prepass_double_sided_cw_pipeline)?;
            gpu.destroy_render_pipeline(s.prepass_cw_pipeline)?;
            gpu.destroy_render_pipeline(s.prepass_double_sided_pipeline)?;
            gpu.destroy_render_pipeline(s.prepass_pipeline)?;
            gpu.destroy_shader(s.prepass_shader)?;
            gpu.destroy_bind_group(s.prepass_frame_bg)?;
            gpu.destroy_bind_group_layout(s.prepass_frame_bgl)?;
            gpu.destroy_buffer(s.blur_v_uniform_buf)?;
            gpu.destroy_buffer(s.blur_h_uniform_buf)?;
            gpu.destroy_buffer(s.ssao_uniform_buf)?;
            gpu.destroy_texture(s.pong_tex)?;
            gpu.destroy_texture(s.ping_tex)?;
            gpu.destroy_texture(s.prepass_depth_tex)?;
            gpu.destroy_texture(s.prepass_tex)?;
            gpu.destroy_sampler(s.nearest_sampler)?;
        }
        gpu.destroy_render_pipeline(self.billboard_additive_pipeline)?;
        gpu.destroy_render_pipeline(self.billboard_alpha_pipeline)?;
        gpu.destroy_shader(self.billboard_shader)?;
        gpu.destroy_render_pipeline(self.debug_line_overlay_pipeline)?;
        gpu.destroy_render_pipeline(self.debug_line_depth_pipeline)?;
        gpu.destroy_shader(self.debug_line_shader)?;
        gpu.destroy_bind_group(self.debug_line_bg)?;
        gpu.destroy_bind_group_layout(self.debug_line_bgl)?;

        for (_, p) in self.tonemap_ext_pipelines.drain(..) {
            gpu.destroy_render_pipeline(p)?;
        }
        if let Some(p) = self.tonemap_present_pipeline.take() {
            gpu.destroy_render_pipeline(p)?;
        }
        gpu.destroy_render_pipeline(self.tonemap_ldr_pipeline)?;
        gpu.destroy_shader(self.tonemap_shader)?;
        gpu.destroy_bind_group(self.tonemap_bg)?;
        gpu.destroy_bind_group_layout(self.tonemap_bgl)?;

        gpu.destroy_render_pipeline(self.forward_transparent_double_sided_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_transparent_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_transparent_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_transparent_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_double_sided_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.forward_pipeline)?;
        gpu.destroy_shader(self.forward_shader)?;
        gpu.destroy_bind_group(self.forward_bg_scene)?;
        gpu.destroy_bind_group_layout(self.forward_bgl_scene)?;

        gpu.destroy_render_pipeline(self.sky_pipeline)?;
        gpu.destroy_shader(self.sky_shader)?;
        gpu.destroy_bind_group(self.sky_bg)?;
        gpu.destroy_bind_group_layout(self.sky_bgl)?;

        if let Some(c) = self.cutout_shadows.take() {
            c.destroy(gpu)?;
        }
        gpu.destroy_render_pipeline(self.point_shadow_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.point_shadow_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.point_shadow_pipeline)?;
        gpu.destroy_shader(self.point_shadow_shader)?;
        for bg in self.point_shadow_bgs.into_iter().rev() {
            gpu.destroy_bind_group(bg)?;
        }
        gpu.destroy_bind_group_layout(self.point_shadow_bgl)?;

        gpu.destroy_render_pipeline(self.spot_shadow_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.spot_shadow_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.spot_shadow_pipeline)?;
        gpu.destroy_shader(self.spot_shadow_shader)?;
        for bg in self.spot_shadow_bgs.into_iter().rev() {
            gpu.destroy_bind_group(bg)?;
        }
        gpu.destroy_render_pipeline(self.shadow_cw_pipeline)?;
        gpu.destroy_render_pipeline(self.shadow_double_sided_pipeline)?;
        gpu.destroy_render_pipeline(self.shadow_pipeline)?;
        gpu.destroy_shader(self.shadow_shader)?;
        for bg in self.shadow_bgs.into_iter().rev() {
            gpu.destroy_bind_group(bg)?;
        }
        gpu.destroy_bind_group_layout(self.shadow_bgl_frame)?;

        gpu.destroy_bind_group(self.object_bg)?;
        gpu.destroy_bind_group_layout(self.object_bgl)?;

        self.billboard_ring.destroy(gpu)?;
        self.debug_line_ring.destroy(gpu)?;
        self.instance_ring.destroy(gpu)?;
        gpu.destroy_buffer(self.tonemap_uniform_buf)?;
        gpu.destroy_buffer(self.sky_uniform_buf)?;
        gpu.destroy_buffer(self.skin_palette_buf)?;
        gpu.destroy_buffer(self.object_table_buf)?;
        gpu.destroy_buffer(self.cluster_masks_buf)?;
        gpu.destroy_buffer(self.light_table_buf)?;
        for buf in self.point_shadow_face_bufs.into_iter().rev() {
            gpu.destroy_buffer(buf)?;
        }
        gpu.destroy_buffer(self.point_shadow_table_buf)?;
        for buf in self.spot_shadow_slot_bufs.into_iter().rev() {
            gpu.destroy_buffer(buf)?;
        }
        gpu.destroy_buffer(self.spot_shadow_table_buf)?;
        for buf in self.shadow_cascade_bufs.into_iter().rev() {
            gpu.destroy_buffer(buf)?;
        }
        gpu.destroy_buffer(self.frame_uniform_buf)?;

        for entry in self.material_sets.drain(..) {
            if let Some(bg) = entry.bounded_bg {
                gpu.destroy_bind_group(bg)?;
            }
        }
        if let Some(bgl) = self.material_bounded_bgl.take() {
            gpu.destroy_bind_group_layout(bgl)?;
        }
        self.texture_table.destroy(gpu)?;
        for tex in self.owned_textures.drain(..) {
            gpu.destroy_texture(tex)?;
        }

        gpu.destroy_sampler(self.ibl_sampler)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_sampler(self.shadow_sampler)?;

        gpu.destroy_texture(self.brdf_lut_tex)?;
        gpu.destroy_texture(self.env_prefilter_tex)?;
        gpu.destroy_texture(self.color_lut_tex)?;
        gpu.destroy_texture(self.white_fallback_tex)?;
        gpu.destroy_texture(self.black_fallback_tex)?;
        gpu.destroy_texture(self.ldr_color_tex)?;
        gpu.destroy_texture(self.scene_depth_tex)?;
        gpu.destroy_texture(self.hdr_color_tex)?;
        if let Some(msaa_tex) = self.hdr_msaa_tex.take() {
            gpu.destroy_texture(msaa_tex)?;
        }
        gpu.destroy_texture(self.point_shadow_depth_tex)?;
        gpu.destroy_texture(self.spot_shadow_depth_tex)?;
        gpu.destroy_texture(self.shadow_depth_tex)?;
        Ok(())
    }
}

#[cfg(all(test, feature = "naga-validate"))]
mod shader_contract_tests {
    use std::mem::offset_of;

    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    use super::*;

    #[test]
    fn all_3d_wgsl_shaders_and_uniform_layouts_validate_with_naga() {
        let frame_fields: &[(&str, usize)] = &[
            ("view_proj", offset_of!(FrameUniform3d, view_proj)),
            ("view", offset_of!(FrameUniform3d, view)),
            (
                "light_view_projs",
                offset_of!(FrameUniform3d, light_view_projs),
            ),
            (
                "sun_dir_intensity",
                offset_of!(FrameUniform3d, sun_dir_intensity),
            ),
            (
                "sun_color_shadow",
                offset_of!(FrameUniform3d, sun_color_shadow),
            ),
            (
                "sky_horizon_near",
                offset_of!(FrameUniform3d, sky_horizon_near),
            ),
            ("sky_zenith_far", offset_of!(FrameUniform3d, sky_zenith_far)),
            (
                "ground_ambient_hdr_scale",
                offset_of!(FrameUniform3d, ground_ambient_hdr_scale),
            ),
            (
                "viewport_cluster",
                offset_of!(FrameUniform3d, viewport_cluster),
            ),
            ("counts", offset_of!(FrameUniform3d, counts)),
            ("debug_params", offset_of!(FrameUniform3d, debug_params)),
            ("csm_params", offset_of!(FrameUniform3d, csm_params)),
            ("sh_irradiance", offset_of!(FrameUniform3d, sh_irradiance)),
            (
                "fog_color_density",
                offset_of!(FrameUniform3d, fog_color_density),
            ),
            ("fog_params", offset_of!(FrameUniform3d, fog_params)),
            (
                "fog_sun_scatter",
                offset_of!(FrameUniform3d, fog_sun_scatter),
            ),
        ];
        let shadow_cascade_fields: &[(&str, usize)] = &[
            (
                "cascade_index",
                offset_of!(ShadowCascadeUniform3d, cascade_index),
            ),
            ("_pad0", offset_of!(ShadowCascadeUniform3d, _pad0)),
            ("_pad1", offset_of!(ShadowCascadeUniform3d, _pad1)),
            ("_pad2", offset_of!(ShadowCascadeUniform3d, _pad2)),
        ];
        let obj_fields: &[(&str, usize)] = &[
            ("model", offset_of!(ObjectUniform3d, model)),
            (
                "normal_c0_metallic",
                offset_of!(ObjectUniform3d, normal_c0_metallic),
            ),
            (
                "normal_c1_roughness",
                offset_of!(ObjectUniform3d, normal_c1_roughness),
            ),
            (
                "normal_c2_checker",
                offset_of!(ObjectUniform3d, normal_c2_checker),
            ),
            (
                "base_color_tonemap",
                offset_of!(ObjectUniform3d, base_color_tonemap),
            ),
            (
                "emissive_style",
                offset_of!(ObjectUniform3d, emissive_style),
            ),
            ("cel_params", offset_of!(ObjectUniform3d, cel_params)),
            (
                "outline_color_pad",
                offset_of!(ObjectUniform3d, outline_color_pad),
            ),
            ("texture_slots", offset_of!(ObjectUniform3d, texture_slots)),
            (
                "uv_normal_params",
                offset_of!(ObjectUniform3d, uv_normal_params),
            ),
            ("pbr_ext", offset_of!(ObjectUniform3d, pbr_ext)),
            (
                "triplanar_phase_sharp",
                offset_of!(ObjectUniform3d, triplanar_phase_sharp),
            ),
        ];
        let obj_table_fields: &[(&str, usize)] = &[("items", offset_of!(ObjectTable3d, items))];
        let light_fields: &[(&str, usize)] = &[
            (
                "rel_pos_radius",
                offset_of!(PointLightGpu3d, rel_pos_radius),
            ),
            (
                "color_intensity",
                offset_of!(PointLightGpu3d, color_intensity),
            ),
            (
                "spot_dir_cos_outer",
                offset_of!(PointLightGpu3d, spot_dir_cos_outer),
            ),
            ("spot_params", offset_of!(PointLightGpu3d, spot_params)),
        ];
        let light_table_fields: &[(&str, usize)] =
            &[("items", offset_of!(PointLightTable3d, items))];
        let cluster_fields: &[(&str, usize)] = &[("packed", offset_of!(ClusterMasks3d, packed))];

        // 1. Tier0 WebGL2-compatible shaders (must compile cleanly to GLSL ES 3.00!)
        let shadow_val = validate_contract(&ShaderContract {
            name: "shadow_depth_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SHADOW_DEPTH_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_shadow"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_shadow"),
            ],
            ..ShaderContract::default()
        })
        .expect("shadow_depth_3d must validate for GLSL ES 3.00");
        shadow_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        shadow_val
            .assert_struct_layout::<ShadowCascadeUniform3d>(
                "ShadowCascadeUniform3d",
                shadow_cascade_fields,
            )
            .unwrap();
        shadow_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();
        shadow_val
            .assert_struct_layout::<ObjectTable3d>("ObjectTable3d", obj_table_fields)
            .unwrap();
        shadow_val
            .assert_struct_layout::<SkinPalette3d>(
                "SkinPalette3d",
                &[("joints", offset_of!(SkinPalette3d, joints))],
            )
            .unwrap();

        let _shadow_cutout_val = validate_contract(&ShaderContract {
            name: "shadow_cutout_bounded_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SHADOW_CUTOUT_BOUNDED_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_shadow_cutout"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_shadow_cutout"),
            ],
            ..ShaderContract::default()
        })
        .expect("shadow_cutout_bounded_3d must validate for GLSL ES 3.00");

        let _spot_cutout_val = validate_contract(&ShaderContract {
            name: "spot_shadow_cutout_bounded_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SPOT_SHADOW_CUTOUT_BOUNDED_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_spot_shadow_cutout"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_spot_shadow_cutout"),
            ],
            ..ShaderContract::default()
        })
        .expect("spot_shadow_cutout_bounded_3d must validate for GLSL ES 3.00");

        let _point_cutout_val = validate_contract(&ShaderContract {
            name: "point_shadow_cutout_bounded_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: POINT_SHADOW_CUTOUT_BOUNDED_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_point_shadow_cutout"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_point_shadow_cutout"),
            ],
            ..ShaderContract::default()
        })
        .expect("point_shadow_cutout_bounded_3d must validate for GLSL ES 3.00");

        let sky_val = validate_contract(&ShaderContract {
            name: "sky_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SKY_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_sky"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_sky"),
            ],
            ..ShaderContract::default()
        })
        .expect("sky_3d must validate for GLSL ES 3.00");
        sky_val
            .assert_struct_layout::<SkyUniform3d>(
                "SkyUniform3d",
                &[
                    ("cam_right_tan_x", offset_of!(SkyUniform3d, cam_right_tan_x)),
                    ("cam_up_tan_y", offset_of!(SkyUniform3d, cam_up_tan_y)),
                    (
                        "cam_forward_hdr_scale",
                        offset_of!(SkyUniform3d, cam_forward_hdr_scale),
                    ),
                    (
                        "sun_dir_intensity",
                        offset_of!(SkyUniform3d, sun_dir_intensity),
                    ),
                    ("sky_horizon", offset_of!(SkyUniform3d, sky_horizon)),
                    ("sky_zenith", offset_of!(SkyUniform3d, sky_zenith)),
                    ("ground_color", offset_of!(SkyUniform3d, ground_color)),
                    ("atmo_params", offset_of!(SkyUniform3d, atmo_params)),
                    ("sun_disk_params", offset_of!(SkyUniform3d, sun_disk_params)),
                    ("cloud_params", offset_of!(SkyUniform3d, cloud_params)),
                    (
                        "star_wind_params",
                        offset_of!(SkyUniform3d, star_wind_params),
                    ),
                    ("sunset_tint", offset_of!(SkyUniform3d, sunset_tint)),
                    ("cloud_tint", offset_of!(SkyUniform3d, cloud_tint)),
                    ("atmo_sun_dir", offset_of!(SkyUniform3d, atmo_sun_dir)),
                ],
            )
            .unwrap();

        let fwd_uniform_val = validate_contract(&ShaderContract {
            name: "forward_plus_uniform_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: FORWARD_PLUS_UNIFORM_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr_mrt"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr_mrt"),
            ],
            ..ShaderContract::default()
        })
        .expect("forward_plus_uniform_3d must validate for GLSL ES 3.00");
        fwd_uniform_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<PointLightGpu3d>("PointLightGpu3d", light_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<PointLightTable3d>("PointLightTable3d", light_table_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<ClusterMasks3d>("ClusterMasks3d", cluster_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<ObjectTable3d>("ObjectTable3d", obj_table_fields)
            .unwrap();
        fwd_uniform_val
            .assert_struct_layout::<PointShadowTable3d>(
                "PointShadowTable3d",
                &[
                    ("pos_range", offset_of!(PointShadowTable3d, pos_range)),
                    ("params", offset_of!(PointShadowTable3d, params)),
                ],
            )
            .unwrap();

        let tonemap_val = validate_contract(&ShaderContract {
            name: "tonemap_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: TONEMAP_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_tonemap"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_tonemap"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_tonemap_srgb_target"),
            ],
            ..ShaderContract::default()
        })
        .expect("tonemap_3d must validate for GLSL ES 3.00");
        tonemap_val
            .assert_struct_layout::<TonemapUniform3d>(
                "TonemapUniform3d",
                &[
                    ("exposure", offset_of!(TonemapUniform3d, exposure)),
                    (
                        "hdr_decode_scale",
                        offset_of!(TonemapUniform3d, hdr_decode_scale),
                    ),
                    ("mode", offset_of!(TonemapUniform3d, mode)),
                    (
                        "bloom_intensity",
                        offset_of!(TonemapUniform3d, bloom_intensity),
                    ),
                    ("debug_bypass", offset_of!(TonemapUniform3d, debug_bypass)),
                    ("ssr_scale", offset_of!(TonemapUniform3d, ssr_scale)),
                    ("ssr_debug", offset_of!(TonemapUniform3d, ssr_debug)),
                    ("lut_intensity", offset_of!(TonemapUniform3d, lut_intensity)),
                    (
                        "color_filter_sat",
                        offset_of!(TonemapUniform3d, color_filter_sat),
                    ),
                    ("grade_params", offset_of!(TonemapUniform3d, grade_params)),
                    ("lens_params", offset_of!(TonemapUniform3d, lens_params)),
                ],
            )
            .unwrap();

        let prefilter_val = validate_contract(&ShaderContract {
            name: "ibl_prefilter_compute_3d".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: PREFILTER_ENV_COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(
                ShaderStage::Compute,
                "cs_prefilter_env",
            )],
            fallback_shader: Some("ibl_prefilter_frag_3d".to_owned()),
            ..ShaderContract::default()
        })
        .expect("ibl_prefilter_compute_3d must validate for WebGpuCore");
        prefilter_val
            .assert_struct_layout::<PrefilterIblUniform3d>(
                "PrefilterIblUniform3d",
                &[
                    ("dst_dim", offset_of!(PrefilterIblUniform3d, dst_dim)),
                    (
                        "row_stride_texels",
                        offset_of!(PrefilterIblUniform3d, row_stride_texels),
                    ),
                    (
                        "sample_count",
                        offset_of!(PrefilterIblUniform3d, sample_count),
                    ),
                    ("mip_level", offset_of!(PrefilterIblUniform3d, mip_level)),
                    ("roughness", offset_of!(PrefilterIblUniform3d, roughness)),
                    ("_pad0", offset_of!(PrefilterIblUniform3d, _pad0)),
                    ("_pad1", offset_of!(PrefilterIblUniform3d, _pad1)),
                    ("_pad2", offset_of!(PrefilterIblUniform3d, _pad2)),
                ],
            )
            .unwrap();

        let prefilter_frag_val = validate_contract(&ShaderContract {
            name: "ibl_prefilter_frag_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: PREFILTER_ENV_FRAG_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_prefilter"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_prefilter"),
            ],
            ..ShaderContract::default()
        })
        .expect("ibl_prefilter_frag_3d must validate for GLSL ES 3.00");
        prefilter_frag_val
            .assert_struct_layout::<PrefilterIblUniform3d>(
                "PrefilterIblUniform3d",
                &[
                    ("dst_dim", offset_of!(PrefilterIblUniform3d, dst_dim)),
                    (
                        "row_stride_texels",
                        offset_of!(PrefilterIblUniform3d, row_stride_texels),
                    ),
                    (
                        "sample_count",
                        offset_of!(PrefilterIblUniform3d, sample_count),
                    ),
                    ("mip_level", offset_of!(PrefilterIblUniform3d, mip_level)),
                    ("roughness", offset_of!(PrefilterIblUniform3d, roughness)),
                    ("_pad0", offset_of!(PrefilterIblUniform3d, _pad0)),
                    ("_pad1", offset_of!(PrefilterIblUniform3d, _pad1)),
                    ("_pad2", offset_of!(PrefilterIblUniform3d, _pad2)),
                ],
            )
            .unwrap();

        let stitch_val = validate_contract(&ShaderContract {
            name: "ibl_probe_stitch_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: PROBE_FACE_TO_OCT_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_stitch"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_stitch"),
            ],
            ..ShaderContract::default()
        })
        .expect("ibl_probe_stitch_3d must validate for GLSL ES 3.00");
        stitch_val
            .assert_struct_layout::<ProbeStitchUniform3d>(
                "ProbeStitchUniform3d",
                &[
                    ("right_face", offset_of!(ProbeStitchUniform3d, right_face)),
                    ("up_pad", offset_of!(ProbeStitchUniform3d, up_pad)),
                    ("forward_pad", offset_of!(ProbeStitchUniform3d, forward_pad)),
                    (
                        "uv_scale_decode",
                        offset_of!(ProbeStitchUniform3d, uv_scale_decode),
                    ),
                ],
            )
            .unwrap();

        let debug_line_val = validate_contract(&ShaderContract {
            name: "debug_lines_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: DEBUG_LINES_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_debug_line"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_debug_line"),
            ],
            ..ShaderContract::default()
        })
        .expect("debug_lines_3d must validate for GLSL ES 3.00");
        debug_line_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();

        let billboard_val = validate_contract(&ShaderContract {
            name: "billboards_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: BILLBOARD_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_billboard_3d"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_billboard_3d"),
            ],
            ..ShaderContract::default()
        })
        .expect("billboards_3d must validate for GLSL ES 3.00");
        billboard_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();

        let outline_val = validate_contract(&ShaderContract {
            name: "cel_outline_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: CEL_OUTLINE_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_outline"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_outline"),
            ],
            ..ShaderContract::default()
        })
        .expect("cel_outline_3d must validate for GLSL ES 3.00");
        outline_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        outline_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();

        let bloom_fields: &[(&str, usize)] = &[
            ("param0", offset_of!(BloomUniform3d, param0)),
            ("param1", offset_of!(BloomUniform3d, param1)),
            ("param2", offset_of!(BloomUniform3d, param2)),
            ("param3", offset_of!(BloomUniform3d, param3)),
        ];
        let bloom_ext_val = validate_contract(&ShaderContract {
            name: "bloom_extract_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: BLOOM_EXTRACT_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_bloom"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_extract"),
            ],
            ..ShaderContract::default()
        })
        .expect("bloom_extract_3d must validate for GLSL ES 3.00");
        bloom_ext_val
            .assert_struct_layout::<BloomUniform3d>("BloomUniform3d", bloom_fields)
            .unwrap();

        let bloom_blur_val = validate_contract(&ShaderContract {
            name: "bloom_blur_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: BLOOM_BLUR_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_blur"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_blur"),
            ],
            ..ShaderContract::default()
        })
        .expect("bloom_blur_3d must validate for GLSL ES 3.00");
        bloom_blur_val
            .assert_struct_layout::<BloomUniform3d>("BloomUniform3d", bloom_fields)
            .unwrap();

        let ssao_prepass_val = validate_contract(&ShaderContract {
            name: "ssao_prepass_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SSAO_PREPASS_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_ssao_prepass"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_ssao_prepass"),
            ],
            ..ShaderContract::default()
        })
        .expect("ssao_prepass_3d must validate for GLSL ES 3.00");
        ssao_prepass_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        ssao_prepass_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();

        let ssao_occ_val = validate_contract(&ShaderContract {
            name: "ssao_occlusion_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SSAO_OCCLUSION_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_ssao_quad"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_ssao_occlusion"),
            ],
            ..ShaderContract::default()
        })
        .expect("ssao_occlusion_3d must validate for GLSL ES 3.00");
        ssao_occ_val
            .assert_struct_layout::<SsaoUniform3d>(
                "SsaoUniform3d",
                &[
                    ("params0", offset_of!(SsaoUniform3d, params0)),
                    ("params1", offset_of!(SsaoUniform3d, params1)),
                ],
            )
            .unwrap();

        let ssao_blur_val = validate_contract(&ShaderContract {
            name: "ssao_blur_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SSAO_BLUR_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_ssao_blur"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_ssao_blur"),
            ],
            ..ShaderContract::default()
        })
        .expect("ssao_blur_3d must validate for GLSL ES 3.00");
        ssao_blur_val
            .assert_struct_layout::<SsaoBlurUniform3d>(
                "SsaoBlurUniform3d",
                &[("dir_thresh", offset_of!(SsaoBlurUniform3d, dir_thresh))],
            )
            .unwrap();

        let ssr_prepass_val = validate_contract(&ShaderContract {
            name: "ssr_prepass_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SSR_PREPASS_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_ssr_prepass"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_ssr_prepass"),
            ],
            ..ShaderContract::default()
        })
        .expect("ssr_prepass_3d must validate for GLSL ES 3.00");
        ssr_prepass_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        ssr_prepass_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();

        let ssr_trace_val = validate_contract(&ShaderContract {
            name: "ssr_trace_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SSR_TRACE_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_ssr_quad"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_ssr_trace"),
            ],
            ..ShaderContract::default()
        })
        .expect("ssr_trace_3d must validate for GLSL ES 3.00");
        ssr_trace_val
            .assert_struct_layout::<SsrUniform3d>(
                "SsrUniform3d",
                &[
                    ("params0", offset_of!(SsrUniform3d, params0)),
                    ("params1", offset_of!(SsrUniform3d, params1)),
                ],
            )
            .unwrap();

        let decal_val = validate_contract(&ShaderContract {
            name: "decal_project_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: DECAL_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_decal"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_decal_alpha"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_decal_additive"),
            ],
            ..ShaderContract::default()
        })
        .expect("decal_project_3d must validate for GLSL ES 3.00");
        decal_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        decal_val
            .assert_struct_layout::<DecalPassUniform3d>(
                "DecalPassUniform3d",
                &[
                    (
                        "inv_wh_far_scale",
                        offset_of!(DecalPassUniform3d, inv_wh_far_scale),
                    ),
                    (
                        "tan_xy_amb_rg",
                        offset_of!(DecalPassUniform3d, tan_xy_amb_rg),
                    ),
                ],
            )
            .unwrap();
        decal_val
            .assert_struct_layout::<crate::decals::DecalGpu3d>(
                "DecalGpu3d",
                &[
                    ("model", offset_of!(crate::decals::DecalGpu3d, model)),
                    ("inv_mv", offset_of!(crate::decals::DecalGpu3d, inv_mv)),
                    (
                        "color_alpha",
                        offset_of!(crate::decals::DecalGpu3d, color_alpha),
                    ),
                    (
                        "emissive_shape",
                        offset_of!(crate::decals::DecalGpu3d, emissive_shape),
                    ),
                    (
                        "axis_view_fade",
                        offset_of!(crate::decals::DecalGpu3d, axis_view_fade),
                    ),
                    ("params", offset_of!(crate::decals::DecalGpu3d, params)),
                ],
            )
            .unwrap();
        decal_val
            .assert_struct_layout::<DecalTable3d>(
                "DecalTable3d",
                &[("items", offset_of!(DecalTable3d, items))],
            )
            .unwrap();

        let water_val = validate_contract(&ShaderContract {
            name: "water3d_surface_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: WATER_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_water"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_water"),
            ],
            ..ShaderContract::default()
        })
        .expect("water3d_surface_3d must validate for GLSL ES 3.00");
        water_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        water_val
            .assert_struct_layout::<Water3dUniform>(
                "Water3dUniform",
                &[
                    ("origin_hx", offset_of!(Water3dUniform, origin_hx)),
                    (
                        "size_time_scale",
                        offset_of!(Water3dUniform, size_time_scale),
                    ),
                    (
                        "screen_far_foam",
                        offset_of!(Water3dUniform, screen_far_foam),
                    ),
                    ("shallow_rgba", offset_of!(Water3dUniform, shallow_rgba)),
                    ("deep_rgba", offset_of!(Water3dUniform, deep_rgba)),
                    ("foam_absorb", offset_of!(Water3dUniform, foam_absorb)),
                    ("optical_params", offset_of!(Water3dUniform, optical_params)),
                    ("wave_geom", offset_of!(Water3dUniform, wave_geom)),
                    ("wave_kin", offset_of!(Water3dUniform, wave_kin)),
                ],
            )
            .unwrap();

        let vol_ray_val = validate_contract(&ShaderContract {
            name: "volumetric_raymarch_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: VOLUMETRIC_RAYMARCH_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_vol_raymarch"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_vol_raymarch"),
            ],
            ..ShaderContract::default()
        })
        .expect("volumetric_raymarch_3d must validate for GLSL ES 3.00");
        vol_ray_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        vol_ray_val
            .assert_struct_layout::<VolumetricRaymarchUniform3d>(
                "VolumetricRaymarchUniform3d",
                &[
                    (
                        "cam_right_tan_x",
                        offset_of!(VolumetricRaymarchUniform3d, cam_right_tan_x),
                    ),
                    (
                        "cam_up_tan_y",
                        offset_of!(VolumetricRaymarchUniform3d, cam_up_tan_y),
                    ),
                    (
                        "cam_forward_near",
                        offset_of!(VolumetricRaymarchUniform3d, cam_forward_near),
                    ),
                    (
                        "far_maxdist_camy_falloff",
                        offset_of!(VolumetricRaymarchUniform3d, far_maxdist_camy_falloff),
                    ),
                    (
                        "density_int_g_amb",
                        offset_of!(VolumetricRaymarchUniform3d, density_int_g_amb),
                    ),
                    (
                        "tint_hdr_scale",
                        offset_of!(VolumetricRaymarchUniform3d, tint_hdr_scale),
                    ),
                    (
                        "half_res_steps_shadows",
                        offset_of!(VolumetricRaymarchUniform3d, half_res_steps_shadows),
                    ),
                    (
                        "inv_full_wh_pad",
                        offset_of!(VolumetricRaymarchUniform3d, inv_full_wh_pad),
                    ),
                    (
                        "shadow_bias_pad",
                        offset_of!(VolumetricRaymarchUniform3d, shadow_bias_pad),
                    ),
                ],
            )
            .unwrap();

        let vol_comp_val = validate_contract(&ShaderContract {
            name: "volumetric_composite_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: VOLUMETRIC_COMPOSITE_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_vol_composite"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_vol_composite"),
            ],
            ..ShaderContract::default()
        })
        .expect("volumetric_composite_3d must validate for GLSL ES 3.00");
        vol_comp_val
            .assert_struct_layout::<VolumetricCompositeUniform3d>(
                "VolumetricCompositeUniform3d",
                &[
                    (
                        "inv_half_wh_far_sigma",
                        offset_of!(VolumetricCompositeUniform3d, inv_half_wh_far_sigma),
                    ),
                    (
                        "params_pad",
                        offset_of!(VolumetricCompositeUniform3d, params_pad),
                    ),
                ],
            )
            .unwrap();

        let dof_prepass_val = validate_contract(&ShaderContract {
            name: "dof_prepass_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: DOF_PREPASS_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_dof_prepass"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_dof_prepass"),
            ],
            ..ShaderContract::default()
        })
        .expect("dof_prepass_3d must validate for GLSL ES 3.00");
        validate_contract(&ShaderContract {
            name: "dof_prepass_binding_array_3d".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: DOF_PREPASS_BINDING_ARRAY_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_dof_prepass"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_dof_prepass"),
            ],
            fallback_shader: Some("dof_prepass_3d".to_owned()),
            ..ShaderContract::default()
        })
        .expect("dof_prepass_binding_array_3d must validate for NativeModern");
        dof_prepass_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        dof_prepass_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();

        let dof_val = validate_contract(&ShaderContract {
            name: "dof_bokeh_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: DOF_BOKEH_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_dof"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_dof"),
            ],
            ..ShaderContract::default()
        })
        .expect("dof_bokeh_3d must validate for GLSL ES 3.00");
        dof_val
            .assert_struct_layout::<DofUniform3d>(
                "DofUniform3d",
                &[
                    (
                        "inv_wh_far_focus",
                        offset_of!(DofUniform3d, inv_wh_far_focus),
                    ),
                    (
                        "range_blur_near_far",
                        offset_of!(DofUniform3d, range_blur_near_far),
                    ),
                    ("bokeh_hdr_pad", offset_of!(DofUniform3d, bokeh_hdr_pad)),
                ],
            )
            .unwrap();

        let fxaa_val = validate_contract(&ShaderContract {
            name: "fxaa_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: FXAA_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fxaa"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_fxaa"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_fxaa_srgb_target"),
            ],
            ..ShaderContract::default()
        })
        .expect("fxaa_3d must validate for GLSL ES 3.00");
        fxaa_val
            .assert_struct_layout::<FxaaUniform3d>(
                "FxaaUniform3d",
                &[
                    (
                        "inv_wh_thresh_min",
                        offset_of!(FxaaUniform3d, inv_wh_thresh_min),
                    ),
                    ("subpix_pad", offset_of!(FxaaUniform3d, subpix_pad)),
                ],
            )
            .unwrap();

        let foliage_val = validate_contract(&ShaderContract {
            name: "foliage_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: FOLIAGE_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_foliage"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_foliage"),
            ],
            ..ShaderContract::default()
        })
        .expect("foliage_3d must validate for GLSL ES 3.00");
        foliage_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        foliage_val
            .assert_struct_layout::<FoliageUniform3d>(
                "FoliageUniform3d",
                &[
                    (
                        "wind_dir_strength_time",
                        offset_of!(FoliageUniform3d, wind_dir_strength_time),
                    ),
                    (
                        "wind_freq_gust_cel_sub",
                        offset_of!(FoliageUniform3d, wind_freq_gust_cel_sub),
                    ),
                    (
                        "trample_rel_radius",
                        offset_of!(FoliageUniform3d, trample_rel_radius),
                    ),
                    (
                        "trample_hdr_shadow_fog",
                        offset_of!(FoliageUniform3d, trample_hdr_shadow_fog),
                    ),
                    ("root_color_ao", offset_of!(FoliageUniform3d, root_color_ao)),
                    ("tip_color_pad", offset_of!(FoliageUniform3d, tip_color_pad)),
                    ("dist_fade_pad", offset_of!(FoliageUniform3d, dist_fade_pad)),
                ],
            )
            .unwrap();

        let spot_shadow_val = validate_contract(&ShaderContract {
            name: "spot_shadow_depth_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SPOT_SHADOW_DEPTH_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_spot_shadow"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_spot_shadow"),
            ],
            ..ShaderContract::default()
        })
        .expect("spot_shadow_depth_3d must validate for GLSL ES 3.00");
        spot_shadow_val
            .assert_struct_layout::<SpotShadowTable3d>(
                "SpotShadowTable3d",
                &[
                    ("view_projs", offset_of!(SpotShadowTable3d, view_projs)),
                    ("params", offset_of!(SpotShadowTable3d, params)),
                ],
            )
            .unwrap();
        spot_shadow_val
            .assert_struct_layout::<SpotShadowSlotUniform3d>(
                "SpotShadowSlotUniform3d",
                &[(
                    "slot_index",
                    offset_of!(SpotShadowSlotUniform3d, slot_index),
                )],
            )
            .unwrap();

        let point_shadow_val = validate_contract(&ShaderContract {
            name: "point_shadow_depth_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: POINT_SHADOW_DEPTH_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_point_shadow"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_point_shadow"),
            ],
            ..ShaderContract::default()
        })
        .expect("point_shadow_depth_3d must validate for GLSL ES 3.00");
        point_shadow_val
            .assert_struct_layout::<PointShadowFaceUniform3d>(
                "PointShadowFaceUniform3d",
                &[("view_proj", offset_of!(PointShadowFaceUniform3d, view_proj))],
            )
            .unwrap();

        let object_id_val = validate_contract(&ShaderContract {
            name: "object_id_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: OBJECT_ID_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_object_id"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_object_id"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_object_id_and_depth"),
            ],
            ..ShaderContract::default()
        })
        .expect("object_id_3d must validate for GLSL ES 3.00");
        validate_contract(&ShaderContract {
            name: "object_id_binding_array_3d".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: OBJECT_ID_BINDING_ARRAY_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_object_id"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_object_id"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_object_id_and_depth"),
            ],
            fallback_shader: Some("object_id_3d".to_owned()),
            ..ShaderContract::default()
        })
        .expect("object_id_binding_array_3d must validate for NativeModern");
        object_id_val
            .assert_struct_layout::<FrameUniform3d>("FrameUniform3d", frame_fields)
            .unwrap();
        object_id_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();
        object_id_val
            .assert_struct_layout::<ObjectIdPassUniform3d>(
                "ObjectIdPassUniform3d",
                &[
                    (
                        "selected_item_lo",
                        offset_of!(ObjectIdPassUniform3d, selected_item_lo),
                    ),
                    (
                        "selected_item_hi",
                        offset_of!(ObjectIdPassUniform3d, selected_item_hi),
                    ),
                    (
                        "selected_batch_lo",
                        offset_of!(ObjectIdPassUniform3d, selected_batch_lo),
                    ),
                    (
                        "selected_batch_hi",
                        offset_of!(ObjectIdPassUniform3d, selected_batch_hi),
                    ),
                ],
            )
            .unwrap();

        let sel_outline_val = validate_contract(&ShaderContract {
            name: "selection_outline_3d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SELECTION_OUTLINE_3D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_selection_outline"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_selection_outline"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_selection_outline_srgb_target"),
            ],
            ..ShaderContract::default()
        })
        .expect("selection_outline_3d must validate for GLSL ES 3.00");
        sel_outline_val
            .assert_struct_layout::<SelectionOutlineUniform3d>(
                "SelectionOutlineUniform3d",
                &[
                    (
                        "inv_wh_width_pad",
                        offset_of!(SelectionOutlineUniform3d, inv_wh_width_pad),
                    ),
                    (
                        "outline_color",
                        offset_of!(SelectionOutlineUniform3d, outline_color),
                    ),
                    (
                        "fill_tint",
                        offset_of!(SelectionOutlineUniform3d, fill_tint),
                    ),
                ],
            )
            .unwrap();

        // 2. Tier1+ modern compute & storage shaders (must declare fallback_shader!)
        let cull_val = validate_contract(&ShaderContract {
            name: "cluster_cull_compute_3d".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: CLUSTER_CULL_COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Compute, "cs_cluster_cull")],
            fallback_shader: Some("assign_clusters_cpu".to_owned()),
            ..ShaderContract::default()
        })
        .expect("cluster_cull_compute_3d must validate for Tier1+");
        cull_val
            .assert_struct_layout::<ClusterCullUniform3d>(
                "ClusterCullUniform3d",
                &[
                    ("view", offset_of!(ClusterCullUniform3d, view)),
                    ("frustum", offset_of!(ClusterCullUniform3d, frustum)),
                    ("counts", offset_of!(ClusterCullUniform3d, counts)),
                ],
            )
            .unwrap();
        cull_val
            .assert_struct_layout::<PointLightTable3d>("PointLightTable3d", light_table_fields)
            .unwrap();
        cull_val
            .assert_struct_layout::<ClusterMasks3d>("ClusterMasks3d", cluster_fields)
            .unwrap();

        let hiz_build_val = validate_contract(&ShaderContract {
            name: "hiz_build_compute_3d".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: HIZ_BUILD_COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Compute, "cs_hiz_build")],
            fallback_shader: Some("HiZPyramid3d::build_from_packed_depth_64x64".to_owned()),
            ..ShaderContract::default()
        })
        .expect("hiz_build_compute_3d must validate for Tier1+");
        hiz_build_val
            .assert_struct_layout::<HiZBuildUniform3d>(
                "HiZBuildUniform3d",
                &[
                    ("src_dim", offset_of!(HiZBuildUniform3d, src_dim)),
                    ("dst_dim", offset_of!(HiZBuildUniform3d, dst_dim)),
                    ("src_offset", offset_of!(HiZBuildUniform3d, src_offset)),
                    ("dst_offset", offset_of!(HiZBuildUniform3d, dst_offset)),
                    (
                        "is_base_level",
                        offset_of!(HiZBuildUniform3d, is_base_level),
                    ),
                    ("_pad0", offset_of!(HiZBuildUniform3d, _pad0)),
                    ("_pad1", offset_of!(HiZBuildUniform3d, _pad1)),
                    ("_pad2", offset_of!(HiZBuildUniform3d, _pad2)),
                ],
            )
            .unwrap();

        let frustum_cull_val = validate_contract(&ShaderContract {
            name: "frustum_cull_compute_3d".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: FRUSTUM_CULL_COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Compute, "cs_frustum_cull")],
            fallback_shader: Some("cull_objects_cpu".to_owned()),
            ..ShaderContract::default()
        })
        .expect("frustum_cull_compute_3d must validate for Tier1+");
        frustum_cull_val
            .assert_struct_layout::<FrustumCullUniform3d>(
                "FrustumCullUniform3d",
                &[
                    ("planes", offset_of!(FrustumCullUniform3d, planes)),
                    ("view", offset_of!(FrustumCullUniform3d, view)),
                    ("proj_params", offset_of!(FrustumCullUniform3d, proj_params)),
                    ("item_count", offset_of!(FrustumCullUniform3d, item_count)),
                    ("hiz_enabled", offset_of!(FrustumCullUniform3d, hiz_enabled)),
                    ("hiz_bias", offset_of!(FrustumCullUniform3d, hiz_bias)),
                    ("_pad0", offset_of!(FrustumCullUniform3d, _pad0)),
                ],
            )
            .unwrap();
        frustum_cull_val
            .assert_struct_layout::<CullObjectGpu3d>(
                "CullObjectGpu3d",
                &[
                    (
                        "sphere_center_radius",
                        offset_of!(CullObjectGpu3d, sphere_center_radius),
                    ),
                    ("index_count", offset_of!(CullObjectGpu3d, index_count)),
                    ("has_outline", offset_of!(CullObjectGpu3d, has_outline)),
                    ("_pad0", offset_of!(CullObjectGpu3d, _pad0)),
                    ("_pad1", offset_of!(CullObjectGpu3d, _pad1)),
                ],
            )
            .unwrap();
        frustum_cull_val
            .assert_struct_layout::<CullObjectTable3d>(
                "CullObjectTable3d",
                &[("items", offset_of!(CullObjectTable3d, items))],
            )
            .unwrap();
        frustum_cull_val
            .assert_struct_layout::<engine_gpu::DrawIndexedIndirectArgs>(
                "DrawIndexedIndirectArgsGpu",
                &[
                    (
                        "index_count",
                        offset_of!(engine_gpu::DrawIndexedIndirectArgs, index_count),
                    ),
                    (
                        "instance_count",
                        offset_of!(engine_gpu::DrawIndexedIndirectArgs, instance_count),
                    ),
                    (
                        "first_index",
                        offset_of!(engine_gpu::DrawIndexedIndirectArgs, first_index),
                    ),
                    (
                        "base_vertex",
                        offset_of!(engine_gpu::DrawIndexedIndirectArgs, base_vertex),
                    ),
                    (
                        "first_instance",
                        offset_of!(engine_gpu::DrawIndexedIndirectArgs, first_instance),
                    ),
                ],
            )
            .unwrap();
        frustum_cull_val
            .assert_struct_layout::<IndirectBatch3d>(
                "IndirectBatch3d",
                &[
                    ("forward", offset_of!(IndirectBatch3d, forward)),
                    ("outline", offset_of!(IndirectBatch3d, outline)),
                ],
            )
            .unwrap();

        let fwd_storage_val = validate_contract(&ShaderContract {
            name: "forward_plus_storage_3d".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: FORWARD_PLUS_STORAGE_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr_mrt"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr_mrt"),
            ],
            fallback_shader: Some("forward_plus_uniform_3d".to_owned()),
            ..ShaderContract::default()
        })
        .expect("forward_plus_storage_3d must validate for Tier1+");
        fwd_storage_val
            .assert_struct_layout::<ClusterMasks3d>("ClusterMasks3d", cluster_fields)
            .unwrap();

        let fwd_array_val = validate_contract(&ShaderContract {
            name: "forward_plus_binding_array_3d".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: FORWARD_PLUS_BINDING_ARRAY_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_ldr_mrt"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_forward_transparent_ldr_mrt"),
            ],
            fallback_shader: Some("forward_plus_storage_3d".to_owned()),
            ..ShaderContract::default()
        })
        .expect("forward_plus_binding_array_3d must validate for Tier3NativeModern");
        fwd_array_val
            .assert_struct_layout::<ObjectUniform3d>("ObjectUniform3d", obj_fields)
            .unwrap();
    }
}

/// Pinned 64-bit FNV-1a digest of the serialized 3D feature plan and CPU cluster masks,
/// proven identical on both 64-bit native (`usize::BITS == 64`) and 32-bit Wasm (`usize::BITS == 32`).
pub const EXPECTED_CROSS_WIDTH_DIGEST: u64 = 0xb816_b9fc_a04c_2ebb;

/// Computes the deterministic cross-width golden digest over the compiled 7-feature 3D plan
/// JSON bytes and little-endian `ClusterMasks3d` words (pointer-width clean).
///
/// # Panics
/// Only if internal static feature registration fails (impossible by construction).
#[must_use]
pub fn cross_width_golden_digest() -> u64 {
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    let caps_t3 = synthetic_golden_caps(GpuTier::Tier3NativeModern);
    let mut full_reg = RenderFeatureRegistry::new();
    full_reg
        .register(Box::new(DirectionalShadow3dFeature))
        .expect("shadow feature");
    full_reg
        .register(Box::new(Ssao3dFeature))
        .expect("ssao feature");
    full_reg
        .register(Box::new(CoreForwardPlus3dFeature))
        .expect("core feature");
    full_reg
        .register(Box::new(CelOutline3dFeature))
        .expect("outline feature");
    full_reg
        .register(Box::new(Ssr3dFeature))
        .expect("ssr feature");
    full_reg
        .register(Box::new(HdrBloom3dFeature))
        .expect("bloom feature");
    full_reg
        .register(Box::new(Tonemap3dFeature))
        .expect("tonemap feature");

    let plan_json = serde_json::to_vec(&full_reg.compile_plan(&caps_t3).expect("plan"))
        .expect("serialize plan");
    let cam = Camera3d::default();
    let view = cam.view_matrix_camera_relative();
    let (near, far) = cam.safe_clip_planes();
    let (tan_x, tan_y) = cam.frustum_tangents(16.0 / 9.0);
    let lights = [
        PointLightGpu3d::point([-2.0, 1.0, -5.0], 2.5, [1.0, 0.5, 0.2], 4.0),
        PointLightGpu3d::point([2.0, 1.0, -5.0], 2.5, [0.2, 0.8, 1.0], 4.0),
    ];
    let masks = assign_clusters_cpu(view, near, far, tan_x, tan_y, &lights);
    let mut payload = Vec::with_capacity(plan_json.len() + 1024);
    payload.extend_from_slice(&plan_json);
    for word in &masks.packed {
        for &lane in word {
            payload.extend_from_slice(&lane.to_le_bytes());
        }
    }
    fnv1a_64(&payload)
}

fn synthetic_golden_caps(tier: GpuTier) -> engine_gpu::GpuCapabilities {
    let modern = !matches!(tier, GpuTier::Tier0WebGl2Compat);
    engine_gpu::GpuCapabilities {
        tier,
        backend: if modern {
            engine_gpu::BackendKind::Vulkan
        } else {
            engine_gpu::BackendKind::Gl
        },
        device_kind: engine_gpu::DeviceKind::DiscreteGpu,
        adapter_name: "synthetic-golden".to_owned(),
        has_compute: modern,
        has_storage_buffers: modern,
        has_indirect_draw: modern,
        has_timestamps: modern,
        has_hdr_render_targets: modern,
        has_texture_binding_arrays: matches!(tier, GpuTier::Tier3NativeModern),
        has_subgroups: false,
        resource_table_mode: if matches!(tier, GpuTier::Tier3NativeModern) {
            engine_gpu::ResourceTableMode::NativeBindingArray
        } else if modern {
            engine_gpu::ResourceTableMode::WebGpuBounded
        } else {
            engine_gpu::ResourceTableMode::CompatBatched
        },
        max_texture_dimension_2d: if modern { 8192 } else { 2048 },
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_sampled_textures_per_stage: 16,
        max_storage_buffers_per_stage: if modern { 8 } else { 0 },
        max_binding_array_elements: if matches!(tier, GpuTier::Tier3NativeModern) {
            256
        } else {
            0
        },
        max_uniform_buffer_binding_bytes: 65_536,
        max_storage_buffer_binding_bytes: if modern { 128 * 1024 * 1024 } else { 0 },
        max_buffer_size_bytes: 256 * 1024 * 1024,
        max_compute_workgroups_per_dim: if modern { 65_535 } else { 0 },
        max_compute_invocations_per_workgroup: if modern { 256 } else { 0 },
        max_msaa_samples_rgba8: 4,
        max_msaa_samples_hdr: if modern { 4 } else { 1 },
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        fallback_reason: None,
    }
}

#[cfg(test)]
mod cross_width_and_feature_tests {
    use super::*;

    #[test]
    fn feature_registry_validates_all_optional_subsets_and_matches_golden_digest_across_widths() {
        let caps_t0 = synthetic_golden_caps(GpuTier::Tier0WebGl2Compat);
        let caps_t3 = synthetic_golden_caps(GpuTier::Tier3NativeModern);

        // Verify all 32 combinations of the 5 removable features compile cleanly on BOTH tiers!
        for mask in 0u8..32u8 {
            let mut reg = RenderFeatureRegistry::new();
            if (mask & 1) != 0 {
                reg.register(Box::new(DirectionalShadow3dFeature)).unwrap();
            }
            if (mask & 8) != 0 {
                reg.register(Box::new(Ssao3dFeature)).unwrap();
            }
            reg.register(Box::new(CoreForwardPlus3dFeature)).unwrap();
            if (mask & 2) != 0 {
                reg.register(Box::new(CelOutline3dFeature)).unwrap();
            }
            if (mask & 16) != 0 {
                reg.register(Box::new(Ssr3dFeature)).unwrap();
            }
            if (mask & 4) != 0 {
                reg.register(Box::new(HdrBloom3dFeature)).unwrap();
            }
            reg.register(Box::new(Tonemap3dFeature)).unwrap();

            let p0 = reg.compile_plan(&caps_t0).unwrap();
            let p3 = reg.compile_plan(&caps_t3).unwrap();
            assert!(
                p0.pass_plan
                    .active_passes
                    .contains(&"cluster_cull_cpu_3d".to_owned())
            );
            assert!(
                p0.pass_plan
                    .active_passes
                    .contains(&"frustum_cull_cpu_3d".to_owned())
            );
            assert!(
                p3.pass_plan
                    .active_passes
                    .contains(&"cluster_cull_compute_3d".to_owned())
            );
            assert!(
                p3.pass_plan
                    .active_passes
                    .contains(&"frustum_cull_compute_3d".to_owned())
            );
            assert_eq!(
                p0.pass_plan.active_passes.last().map(String::as_str),
                Some("tonemap_ldr_3d")
            );
            assert_eq!(
                p3.pass_plan.active_passes.last().map(String::as_str),
                Some("tonemap_ldr_3d")
            );
        }

        let digest = cross_width_golden_digest();
        assert_eq!(
            digest,
            EXPECTED_CROSS_WIDTH_DIGEST,
            "cross-width golden digest mismatch on {}-bit target",
            usize::BITS
        );
        assert_eq!(std::mem::size_of::<FrameUniform3d>(), 720);
        assert_eq!(std::mem::size_of::<ShadowCascadeUniform3d>(), 16);
        assert_eq!(std::mem::size_of::<ObjectUniform3d>(), 240);
        assert_eq!(std::mem::size_of::<ClusterMasks3d>(), 1024);
    }
}
