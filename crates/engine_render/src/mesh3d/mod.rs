//! Phase 2 3D GPU rendering pipeline (`ADR-0010` Milestones `M2`–`M5`, `Route A2`),
//! compiled behind `engine_render`'s optional `mesh3d` Cargo feature.
//!
//! - [`extract_mesh3d`] extracts active [`engine_mesh::Camera3d`] entities, visible
//!   [`engine_mesh::Mesh3d`] hierarchies (using `Mesh3d`-scoped root-first `PreviousTransform`
//!   interpolation while leaving 2D `extract_sprites` untouched), and the unified 3D light rig
//!   ([`crate::DirectionalLight`], [`crate::SkyLight`], [`crate::LightReference`],
//!   [`crate::PointLight2d`] + [`crate::LightHeight`], and [`crate::SpotLight`] +
//!   [`crate::LightHeight`]), returning immediately with zero heap allocations when no active
//!   `Camera3d` is present.
//! - [`yup_meters_to_ground_light`] losslessly converts right-handed Y-up metre coordinates into
//!   `(Transform, LightHeight::ground)` across power-of-two [`engine_core::world_space::PixelsPerMeter`].
//! - [`spawn_gltf_scene`] instantiates multi-node [`engine_mesh::GltfSceneAsset`] hierarchies into
//!   `World` iteratively on the heap (`Parent`, `Children`, `PreviousTransform`, `Mesh3d`).
//! - [`Mesh3dState`] and [`build_cpu_mipmap_chain`] manage lazy GPU buffers, stabilized
//!   `Depth24Plus` + `sampler_comparison` directional shadows, frustum-sphere-culled local lights
//!   (`<= MAX_LOCAL_LIGHTS_3D`), CPU-mipmapped `Rgba8UnormSrgb` / linear `Rgba8Unorm` material
//!   textures, and WebGL2-safe `FrontFace::Ccw` / `FrontFace::Cw` render pipelines (`0` storage
//!   buffers, `0` non-zero `base_instance` or `base_vertex` draws).

mod extract;
mod gpu_cache;
mod pass;
mod resources;

pub use resources::apply_authored_render_resources_3d;

pub use engine_mesh::{
    HeightFogEvalParams3d, HeightFogSample3d, HeightFogSettings3d, SkyDomeSettings3d,
    compute_base_fog_inscatter_linear, evaluate_exponential_height_fog_cpu,
};
pub use extract::{
    Camera3dOverride, CameraRef3d, DirectionalShadowSettings3d, ExtractedAtmosphere3d,
    ExtractedCamera3d, ExtractedDirLight3d, ExtractedLightRig3d, ExtractedLocalLight3d,
    ExtractedLocalLightKind3d, ExtractedMeshItem3d, ExtractedScene3d, ExtractionReport3d,
    MAX_DIR_LIGHTS_3D, MAX_HIERARCHY_DEPTH_3D, MAX_LOCAL_LIGHTS_3D, ShadowCaster3d,
    SpawnedGltfScene, extract_mesh3d, sanitize_spot_cone_cosines, spawn_gltf_scene,
    yup_meters_to_ground_light,
};
pub use gpu_cache::{CpuMipLevel, Mesh3dGpuCache, build_cpu_mipmap_chain};
pub use pass::{
    MESH3D_WGSL, Mesh3dFrameStats, Mesh3dInputError, Mesh3dLimitError, Mesh3dState,
    NativeTargetError, RenderStats3d, SHADOW3D_WGSL, SKY3D_WGSL, Tonemap3d,
};
pub(crate) use pass::{NATIVE_DEPTH_FORMAT, NativePlan};
