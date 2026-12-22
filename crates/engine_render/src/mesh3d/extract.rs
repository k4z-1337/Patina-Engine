//! 3D scene and unified light-rig extraction (`ADR-0010` §4.0, §4.1.2 & §5.1).

mod authored;
pub use authored::{Camera3dOverride, CameraRef3d, ExtractionReport3d};
use engine_core::RenderOrderKey3d;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use engine_assets::Handle;
use engine_core::{
    Entity, Environment, GlobalTransform, InheritedVisibility, PreviousTransform, Resources, Time,
    Transform, Visibility, World, WorldClock, world_space,
};
use engine_ecs::{Children, Name, Parent};
use engine_mesh::{
    Camera3d, DirectionalShadowConfig3d, GltfSceneAsset, HeightFogSettings3d,
    MAX_GLTF_HIERARCHY_DEPTH, Mesh3d, MeshAsset, MeshInstanceGpu, ShadowCascadeCount3d,
    SkyDomeSettings3d, SkyMode3d, StandardMaterial3d, is_mirrored_winding,
};
use glam::{Mat4, Quat, Vec2, Vec3};

use super::pass::Tonemap3d;
use crate::components::PointLight2d;
use crate::extract::interpolated_world_matrix;
use crate::lighting::cpu::UP;
use crate::lighting::cpu::shade::{CpuDirectional, CpuReference, CpuSky, e_ref};
use crate::lighting::{
    DirectionalLight, LightHeight, LightReference, LightingSettings, SkyLight, SpotLight,
};
use crate::look::LookSettings;

/// Maximum directional lights packed into `LightRig3dUniform` (`mesh3d.wgsl`).
pub const MAX_DIR_LIGHTS_3D: usize = 4;

/// Maximum local (`PointLight2d` + `SpotLight`) lights packed into `LightRig3dUniform` (`mesh3d.wgsl`).
pub const MAX_LOCAL_LIGHTS_3D: usize = 32;

/// Maximum parent-to-child ancestor chain depth evaluated during `Mesh3d`-scoped root-first
/// `PreviousTransform` hierarchy interpolation (`ADR-0010` §1 & `M3`).
///
/// Includes `+ 16` headroom above [`MAX_GLTF_HIERARCHY_DEPTH`] (`256 + 16 = 272`) so a maximum-depth
/// `256`-node `.glb` chain spawned under [`spawn_gltf_scene`]'s `scene_root` (plus outer game
/// container entities) preserves its full ancestor chain cleanly.
pub const MAX_HIERARCHY_DEPTH_3D: usize = MAX_GLTF_HIERARCHY_DEPTH + 16;

static WARNED_HIERARCHY_OVERFLOW_OR_CYCLE_3D: AtomicBool = AtomicBool::new(false);

/// Optional `Resources` configuration activating Milestone `M4` stabilized directional cascaded
/// shadows (`Depth24Plus` + `sampler_comparison` `3×3` PCF) when `enabled == true` (`ADR-0010` `M4`).
///
/// When absent from `Resources` or when `enabled == false`, zero directional shadow passes execute
/// and a `1×1` unoccluded fallback depth texture is bound (`v_k = 1.0`), preserving `M2`/`M3`
/// scenes bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalShadowSettings3d {
    /// Master enable switch (`true` by default when inserted into `Resources`).
    pub enabled: bool,
    /// Stabilized cascade & bias parameters (`Two` `1024²` cascades + `3×3` PCF by default).
    pub config: DirectionalShadowConfig3d,
}

impl Default for DirectionalShadowSettings3d {
    fn default() -> Self {
        Self {
            enabled: true,
            config: DirectionalShadowConfig3d::default(),
        }
    }
}

impl DirectionalShadowSettings3d {
    /// Two stabilized texel-snapped square cascades (`2*S × S` atlas) with `3×3` PCF (`Default`).
    #[inline]
    pub fn two_cascades() -> Self {
        Self::default()
    }

    /// Single stabilized square cascade (`S × S` atlas) with `3×3` PCF.
    #[inline]
    pub fn one_cascade() -> Self {
        Self {
            enabled: true,
            config: DirectionalShadowConfig3d {
                cascades: ShadowCascadeCount3d::One,
                ..DirectionalShadowConfig3d::default()
            },
        }
    }

    /// Explicitly disabled shadow resource (`v_k = 1.0`, zero shadow prepasses).
    #[inline]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            config: DirectionalShadowConfig3d::default(),
        }
    }

    /// Overrides per-cascade square resolution `S` (`256..=2048`).
    #[inline]
    pub fn with_resolution(mut self, cascade_resolution: u32) -> Self {
        self.config.cascade_resolution = cascade_resolution;
        self
    }

    /// Overrides maximum shadow distance in metres (`> near`).
    #[inline]
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.config.max_distance = max_distance;
        self
    }

    /// Enables or disables `3×3` 9-tap PCF filtering (`false` = 1-tap hard shadow comparison).
    #[inline]
    pub fn with_pcf_3x3(mut self, pcf_3x3: bool) -> Self {
        self.config.pcf_3x3 = pcf_3x3;
        self
    }

    /// Overrides upstream caster depth padding in metres (`4.0..=2048.0`, default `40.0`).
    #[inline]
    pub fn with_depth_padding(mut self, depth_padding: f32) -> Self {
        self.config.depth_padding = depth_padding;
        self
    }

    /// Overrides physical receiver depth bias in world metres (`0.0..=1.0`, default `0.015`).
    #[inline]
    pub fn with_receiver_depth_bias_m(mut self, meters: f32) -> Self {
        self.config.receiver_depth_bias_m = meters;
        self
    }

    /// Overrides receiver world-space normal-offset bias in shadow texels (`0.0..=8.0`, default `0.85`).
    #[inline]
    pub fn with_normal_bias_texels(mut self, texels: f32) -> Self {
        self.config.normal_bias_texels = texels;
        self
    }

    /// Overrides hardware rasterizer constant and slope-scale depth biases.
    #[inline]
    pub fn with_hardware_depth_bias(mut self, constant: i32, slope_scale: f32) -> Self {
        self.config.constant_depth_bias = constant;
        self.config.slope_depth_bias = slope_scale;
        self
    }
}

/// Optional per-entity shadow-caster override component (`ADR-0010` `M4`).
///
/// Precedence and interaction with [`Mesh3d::cast_shadows`] and [`engine_mesh::AlphaMode3d`]:
/// - If `Mesh3d::cast_shadows == false`, the entity never casts directional shadows regardless of
///   `ShadowCaster3d`.
/// - Without `ShadowCaster3d` (and `Mesh3d::cast_shadows == true`), `AlphaMode3d::Opaque` and
///   `AlphaMode3d::Mask` submeshes cast directional shadows while `AlphaMode3d::Blend` submeshes do
///   not write opaque shadow depth.
/// - Attaching `ShadowCaster3d(false)` suppresses directional shadow casting for all submeshes on
///   the entity without mutating [`Mesh3d`].
/// - Attaching `ShadowCaster3d(true)` (when `Mesh3d::cast_shadows == true`) explicitly opts
///   `AlphaMode3d::Blend` submeshes on the entity into opaque directional shadow casting alongside
///   `Opaque` and `Mask` submeshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowCaster3d(pub bool);

/// Extracted active 3D camera for the current frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedCamera3d {
    /// Portable camera identity or the editor/legacy view discriminator.
    pub camera_ref: CameraRef3d,
    /// Root scene ID for authored views, zero for editor, local bits for legacy.
    pub entity_bits: u64,
    /// Camera component snapshot.
    pub camera: Camera3d,
    /// Interpolated world-space camera transform in right-handed Y-up metres.
    pub transform: Transform,
}

/// Extracted directional light converted into right-handed Y-up coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedDirLight3d {
    /// Complete source order, including glTF indices where present.
    pub order_key: RenderOrderKey3d,
    /// Root scene ID for authored draws or legacy entity bits.
    pub stable_id: u64,
    /// Unit vector **toward** the light in right-handed Y-up space (`xyh_to_yup(direction)`).
    pub direction_yup: Vec3,
    /// Linear RGB colour multiplied by `intensity`.
    pub color_times_intensity: Vec3,
    /// Raw intensity scalar (`> 0`).
    pub intensity: f32,
    /// Shadow-casting eligibility (`M4`).
    pub shadows: bool,
}

/// Emission profile for an [`ExtractedLocalLight3d`] (`ADR-0010` Milestone `M5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExtractedLocalLightKind3d {
    /// Omnidirectional local light (`PointLight2d + Option<&LightHeight>`).
    Point,
    /// Cone-attenuated local light (`SpotLight + Option<&LightHeight>`).
    Spot {
        /// Unit vector the cone points **along** (from light source outward) in Y-up space.
        direction_yup: Vec3,
        /// Cosine of the sanitized inner full-intensity half-angle (`cos_inner >= cos_outer`).
        cos_inner: f32,
        /// Cosine of the sanitized outer zero-intensity half-angle (`cos_outer in [-1, 1]`).
        cos_outer: f32,
    },
}

/// Extracted local (`PointLight2d` or `SpotLight`) light converted into right-handed Y-up metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedLocalLight3d {
    /// Complete source order, including glTF indices where present.
    pub order_key: RenderOrderKey3d,
    /// Root scene ID for authored draws or legacy entity bits.
    pub stable_id: u64,
    /// Light centre in right-handed Y-up metres (`ppm.xyh_to_yup_meters(center_xyh_px)`).
    pub position_yup: Vec3,
    /// Linear RGB colour multiplied by `intensity` (sRGB `Color` decoded via `srgb_channel_to_linear`).
    pub color_times_intensity: Vec3,
    /// Reach radius in Y-up metres (`radius_px * ppm.meters_per_pixel()`, `> 0`).
    pub radius_m: f32,
    /// Authored Light3d uses 0 for continuous falloff. Legacy point/spot
    /// lights keep positive ceiling-quantization counts (ADR-0007).
    pub bands: u32,
    /// Omnidirectional point vs cone-attenuated spot profile.
    pub kind: ExtractedLocalLightKind3d,
}

/// Losslessly places a 3D right-handed Y-up metre position `(x_east, y_up, z_south)` into the
/// shared `(Transform, LightHeight)` contract (`LightAnchor::Ground`) across power-of-two
/// [`world_space::PixelsPerMeter`] (`ADR-0010` §2.2 & `M5`).
///
/// Because `PixelsPerMeter` is restricted to powers of two, `ppm.xyh_to_yup_meters(lh.center(plane))`
/// shifts only IEEE-754 binary exponents and round-trips normal finite coordinates bit-for-bit.
#[inline]
pub fn yup_meters_to_ground_light(
    pos_yup_m: Vec3,
    ppm: world_space::PixelsPerMeter,
) -> (Transform, LightHeight) {
    let xyh_px = ppm.yup_meters_to_xyh(pos_yup_m);
    (
        Transform::from_xyz(xyh_px.x, xyh_px.y, 0.0),
        LightHeight::ground(xyh_px.z),
    )
}

pub use engine_mesh::sanitize_spot_cone_cosines;

#[inline]
fn decode_srgb_light_color_checked(c: engine_core::Color) -> Option<Vec3> {
    if !(c.r.is_finite() && c.g.is_finite() && c.b.is_finite()) {
        return None;
    }
    Some(Vec3::new(
        engine_mesh::srgb_channel_to_linear(c.r),
        engine_mesh::srgb_channel_to_linear(c.g),
        engine_mesh::srgb_channel_to_linear(c.b),
    ))
}

/// Extracted unified 3D light rig (`DirectionalLight`s + local `PointLight2d`/`SpotLight`s +
/// `SkyLight` + `ADR-0007` `E_ref(+Y)`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedLightRig3d {
    /// Visible directional lights sorted by full source key in authored worlds, by entity ID otherwise.
    pub directionals: Vec<ExtractedDirLight3d>,
    /// Visible local point and spot lights converted to Y-up metres, sorted by full source key in authored worlds, by entity ID otherwise.
    pub locals: Vec<ExtractedLocalLight3d>,
    /// Hemispherical sky light resource.
    pub sky: SkyLight,
    /// Global lamp scale `g` (`LookSettings::lights.intensity`).
    pub lamp_scale: f32,
    /// Precomputed `ADR-0007` `E_ref(+Y)` linear RGB (`Vec3::ONE` when no `LightReference` exists).
    pub stylized_e_ref_up: Vec3,
    /// `LightingSettings::exposure` (`1.0` without `LightReference` / `LookSettings`).
    pub rig_exposure: f32,
    /// `LightingSettings::max_gain` (`4.0` default).
    pub max_gain: f32,
    /// Whether an explicit `LightReference` resource was present.
    pub has_reference: bool,
    /// Reference ground wrap (`LightingSettings::wrap`).
    pub ref_wrap: f32,
    /// Reference sun band count (`LightingSettings::sun_bands`).
    pub ref_sun_bands: u32,
}

impl Default for ExtractedLightRig3d {
    fn default() -> Self {
        let defaults = LightingSettings::default();
        Self {
            directionals: Vec::new(),
            locals: Vec::new(),
            sky: SkyLight::default(),
            lamp_scale: 1.0,
            stylized_e_ref_up: Vec3::ONE,
            rig_exposure: 1.0,
            max_gain: defaults.max_gain,
            has_reference: false,
            ref_wrap: defaults.wrap,
            ref_sun_bands: defaults.sun_bands,
        }
    }
}

/// One extracted visible `Mesh3d` entity ready for frustum culling and GPU batching.
#[derive(Debug, Clone)]
pub struct ExtractedMeshItem3d {
    /// Complete source order, including glTF indices where present.
    pub order_key: RenderOrderKey3d,
    /// Root scene ID for authored draws or legacy entity bits.
    pub entity_bits: u64,
    /// Geometry handle.
    pub mesh: Handle<MeshAsset>,
    /// Per-submesh material handles.
    pub materials: Vec<Handle<StandardMaterial3d>>,
    /// World model matrix in right-handed Y-up metres.
    pub world_matrix: Mat4,
    /// Packed 128-byte WebGL2 per-instance attribute record.
    pub instance: MeshInstanceGpu,
    /// `true` when `det(M_3x3) < 0` (`FrontFace::Cw` pipeline variant).
    pub mirrored: bool,
    /// `true` when this entity participates in the directional shadow depth prepass.
    pub cast_shadows: bool,
    /// `true` when an explicit `ShadowCaster3d(true)` opted `Blend` submeshes into shadow casting.
    pub blend_shadow_opted_in: bool,
}

/// Extracted Milestone `M6` procedural sky-dome, 3D height-fog, and `Environment` snapshot
/// (`WorldClock` phase + `WeatherState::{fog_density, cloud_cover}`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExtractedAtmosphere3d {
    /// Opt-in procedural sky-dome resource (`None` when absent from `Resources`).
    pub sky_dome: Option<SkyDomeSettings3d>,
    /// Opt-in analytical 3D exponential height-fog resource (`None` when absent from `Resources`).
    pub height_fog: Option<HeightFogSettings3d>,
    /// `Environment::weather().fog_density` (`None` when `Environment` is absent).
    pub env_fog_density: Option<f32>,
    /// `Environment::weather().cloud_cover` (`None` when `Environment` is absent).
    pub env_cloud_cover: Option<f32>,
    /// Diurnal `[0, 2π)` phase derived from `Environment::clock().day_fraction` (or `WorldClock`).
    pub clock_phase_radians: f32,
}

/// Render-world 3D frame payload written by [`extract_mesh3d`].
///
/// Absent (`None` in `RenderWorld`) whenever no active visible [`Camera3d`] exists, guaranteeing
/// the zero-allocation, byte-identical 2D off-pin (`ADR-0010` §4.0 & §6).
#[derive(Debug, Clone)]
pub struct ExtractedScene3d {
    /// Counts and key audit for this exact snapshot.
    pub report: ExtractionReport3d,
    /// Active 3D camera owning the 3D route.
    pub camera: ExtractedCamera3d,
    /// Unified 3D light rig.
    pub lights: ExtractedLightRig3d,
    /// Optional stabilized directional shadow configuration extracted from `Resources`.
    pub shadow_settings: Option<DirectionalShadowSettings3d>,
    /// Optional Milestone `M6` procedural sky-dome & analytical 3D height-fog snapshot.
    pub atmosphere: ExtractedAtmosphere3d,
    /// Tone-mapping curve applied to `ShadingModel3d::Pbr` and `SkyDomeSettings3d` linear radiance
    /// (`Tonemap3d::PbrNeutral` when absent from `Resources`).
    pub tonemap: Tonemap3d,
    /// Visible `Mesh3d` entities sorted by `order_key`.
    pub meshes: Vec<ExtractedMeshItem3d>,
    /// Per-frame matrix, orientation and depth cache reused across frames to avoid
    /// per-frame `HashMap` reallocations while keeping `MAX_HIERARCHY_DEPTH_3D` order-independent.
    interp_cache: HashMap<u64, WorldFrame3d>,
    /// Scratch ancestor walk buffer reused across frames.
    pub(crate) scratch_chain: Vec<Entity>,
}

impl ExtractedScene3d {
    /// Computes the sRGB clear colour for `Opaque3d` on `SceneTarget`, honouring [`SkyMode3d`].
    pub fn resolve_clear_color(&self, viewport_clear: engine_core::Color) -> engine_core::Color {
        match self.camera.camera.sky_mode {
            SkyMode3d::SolidColor(c) => c,
            SkyMode3d::Transparent => engine_core::Color::rgba(0.0, 0.0, 0.0, 0.0),
            SkyMode3d::ProceduralAtmosphere => {
                // Until M6's procedural Rayleigh/Mie sky-dome pass lands, derive a smooth
                // horizon-zenith backdrop from `SkyLight` (falling back to `viewport_clear` when
                // no `SkyLight` is active).
                let sky_lin = self.lights.sky.sky * self.lights.sky.intensity;
                let bounce_lin = self.lights.sky.ground_bounce * self.lights.sky.intensity;
                if sky_lin.length_squared() <= 1e-8 && bounce_lin.length_squared() <= 1e-8 {
                    viewport_clear
                } else {
                    let horizon = bounce_lin.lerp(sky_lin, 0.72);
                    let exp = self.camera.camera.exposure.max(1e-4);
                    engine_core::Color::rgba(
                        engine_mesh::linear_channel_to_srgb(horizon.x * exp),
                        engine_mesh::linear_channel_to_srgb(horizon.y * exp),
                        engine_mesh::linear_channel_to_srgb(horizon.z * exp),
                        1.0,
                    )
                }
            }
        }
    }
}

#[inline]
fn hidden(vis: Option<&Visibility>, inherited: Option<&InheritedVisibility>) -> bool {
    vis.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0)
}

/// ECS entities spawned by [`spawn_gltf_scene`] (`ADR-0010` `M3`).
#[derive(Debug, Clone)]
pub struct SpawnedGltfScene {
    /// Umbrella root entity holding `root_transform` (and `PreviousTransform(root_transform)`).
    /// Animating or moving `scene_root` moves and interpolates the entire `.glb` hierarchy.
    pub scene_root: Entity,
    /// Spawned entity per index in [`GltfSceneAsset::nodes`] (`Some(entity)` for every node
    /// reachable from [`GltfSceneAsset::scene_roots`]).
    pub node_entities: Vec<Option<Entity>>,
    /// Subset of spawned entities carrying a [`Mesh3d`] component, in deterministic DFS order.
    pub mesh_entities: Vec<Entity>,
}

/// Instantiates a multi-node [`GltfSceneAsset`] hierarchy into `world` under a single umbrella
/// `scene_root` entity at `root_transform`, wiring `Parent`, `Children`, `Name`, `Transform`,
/// `PreviousTransform`, `GlobalTransform`, `Visibility`, `InheritedVisibility`, and `Mesh3d`
/// iteratively on the heap (`O(1)` OS call-stack usage regardless of hierarchy depth).
pub fn spawn_gltf_scene(
    world: &mut World,
    scene: &GltfSceneAsset,
    root_transform: Transform,
) -> SpawnedGltfScene {
    let root_mat = root_transform.compute_matrix();
    let scene_root = world.spawn((
        Name::new("GltfSceneRoot"),
        root_transform,
        PreviousTransform(root_transform),
        GlobalTransform(root_mat),
        Visibility::VISIBLE,
        InheritedVisibility(true),
    ));

    let mut node_entities: Vec<Option<Entity>> = vec![None; scene.nodes.len()];
    let mut mesh_entities: Vec<Entity> = Vec::new();
    let mut root_children: Vec<Entity> = Vec::new();
    let mut stack: Vec<(usize, Entity, bool)> = Vec::new();

    for &root_idx in scene.scene_roots.iter().rev() {
        stack.push((root_idx, scene_root, true));
    }

    let mut pending_children_links: Vec<(Entity, Vec<usize>)> = Vec::new();

    while let Some((node_idx, parent_entity, is_direct_root_child)) = stack.pop() {
        let Some(node) = scene.nodes.get(node_idx) else {
            continue;
        };
        if node_entities[node_idx].is_some() {
            continue;
        }
        let local_tf = node.local_transform;
        let world_mat = root_mat * node.world_matrix;
        let label = node
            .name
            .clone()
            .unwrap_or_else(|| format!("GltfNode{node_idx}"));

        let entity = if let Some(mi) = node.mesh_index
            && let Some(mesh_handle) = scene.meshes.get(mi)
        {
            let mats = scene.mesh_materials.get(mi).cloned().unwrap_or_default();
            let e = world.spawn((
                Name::new(label),
                Parent(parent_entity),
                local_tf,
                PreviousTransform(local_tf),
                GlobalTransform(world_mat),
                Visibility::VISIBLE,
                InheritedVisibility(true),
                Mesh3d {
                    mesh: mesh_handle.clone(),
                    materials: mats,
                    tint: engine_core::Color::WHITE,
                    cast_shadows: true,
                    receive_shadows: true,
                },
            ));
            mesh_entities.push(e);
            e
        } else {
            world.spawn((
                Name::new(label),
                Parent(parent_entity),
                local_tf,
                PreviousTransform(local_tf),
                GlobalTransform(world_mat),
                Visibility::VISIBLE,
                InheritedVisibility(true),
            ))
        };

        node_entities[node_idx] = Some(entity);
        if is_direct_root_child {
            root_children.push(entity);
        }
        if !node.children.is_empty() {
            pending_children_links.push((entity, node.children.clone()));
            for &child_idx in node.children.iter().rev() {
                stack.push((child_idx, entity, false));
            }
        }
    }

    if !root_children.is_empty() {
        let _ = world.insert_one(scene_root, Children(root_children));
    }
    for (parent_e, child_indices) in pending_children_links {
        let child_ents: Vec<Entity> = child_indices
            .into_iter()
            .filter_map(|ci| node_entities.get(ci).and_then(|opt| *opt))
            .collect();
        if !child_ents.is_empty() {
            let _ = world.insert_one(parent_e, Children(child_ents));
        }
    }

    SpawnedGltfScene {
        scene_root,
        node_entities,
        mesh_entities,
    }
}

// A rotated child of a nonuniformly scaled parent can have a sheared
// world matrix. Use the full matrix for positions and vertices, but
// compose rotations independently for camera and light directions.
#[derive(Debug, Clone, Copy)]
struct WorldFrame3d {
    matrix: Mat4,
    rotation: Quat,
    depth: usize,
}

#[inline]
fn local_frame_3d(
    entity: Entity,
    world: &World,
    alpha: f32,
    is_root: bool,
    authored: bool,
) -> Option<(Mat4, Quat)> {
    let tr = world.get::<&Transform>(entity).ok();
    let prev = world.get::<&PreviousTransform>(entity).ok();
    let Some(t) = tr.as_deref() else {
        if is_root && let Ok(g) = world.get::<&GlobalTransform>(entity) {
            let det = g.0.determinant();
            if g.0.is_finite() && det.is_finite() && det != 0.0 {
                return Some((g.0, g.0.to_scale_rotation_translation().1));
            }
            return (!authored).then_some((g.0, Quat::IDENTITY));
        }
        return Some((Mat4::IDENTITY, Quat::IDENTITY));
    };
    if authored
        && (!authored::unit(t.rotation)
            || prev
                .as_deref()
                .is_some_and(|p| !authored::unit(p.0.rotation)))
    {
        return None;
    }
    let local = prev
        .as_deref()
        .map_or(*t, |p| Transform::interpolate(&p.0, t, alpha));
    Some((local.compute_matrix(), local.rotation))
}

/// Evaluates `Mesh3d` / `Camera3d` world matrices **root-first** along `Parent` chains at
/// fixed-step interpolation factor `alpha` (`ADR-0010` §1 & `M3`), leaving 2D `extract_sprites`
/// (`crates/engine_render/src/extract.rs:274-296`) completely untouched.
///
/// - Memoizes resolved ancestor matrices in `cache` so multi-node `.glb` hierarchies share parent
///   products in `O(nodes)` matrix multiplications per frame.
/// - Iterative (`O(1)` OS stack) with cycle and `MAX_HIERARCHY_DEPTH_3D` guards.
fn resolve_interpolated_world_matrix_3d(
    entity: Entity,
    world: &World,
    alpha: f32,
    authored: bool,
    cache: &mut HashMap<u64, WorldFrame3d>,
    scratch_chain: &mut Vec<Entity>,
) -> Option<WorldFrame3d> {
    let leaf_bits = entity.to_bits().get();
    if let Some(&cached) = cache.get(&leaf_bits) {
        return Some(cached);
    }

    scratch_chain.clear();
    let mut cur = entity;
    let mut frame = WorldFrame3d {
        matrix: Mat4::IDENTITY,
        rotation: Quat::IDENTITY,
        depth: 0,
    };

    loop {
        let cur_bits = cur.to_bits().get();
        if let Some(&cached) = cache.get(&cur_bits) {
            let total_depth = cached.depth.saturating_add(scratch_chain.len());
            if total_depth > MAX_HIERARCHY_DEPTH_3D {
                if !WARNED_HIERARCHY_OVERFLOW_OR_CYCLE_3D.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        concat!(
                            "engine_render::mesh3d: Parent hierarchy depth exceeds MAX_HIERARCHY_DEPTH_3D ({}) ",
                            "via cached ancestor (depth={}) at entity bits {}; skipping overflowed 3D entity ",
                            "without caching partial matrices"
                        ),
                        MAX_HIERARCHY_DEPTH_3D,
                        total_depth,
                        leaf_bits
                    );
                }
                return None;
            }
            frame = cached;
            break;
        }
        if scratch_chain.contains(&cur) {
            if !WARNED_HIERARCHY_OVERFLOW_OR_CYCLE_3D.swap(true, Ordering::Relaxed) {
                log::warn!(
                    concat!(
                        "engine_render::mesh3d: Parent hierarchy cycle detected at entity bits {}; ",
                        "skipping cyclic 3D entity without caching partial matrices"
                    ),
                    leaf_bits
                );
            }
            return None;
        }
        if scratch_chain.len() >= MAX_HIERARCHY_DEPTH_3D {
            if !WARNED_HIERARCHY_OVERFLOW_OR_CYCLE_3D.swap(true, Ordering::Relaxed) {
                log::warn!(
                    concat!(
                        "engine_render::mesh3d: Parent hierarchy depth exceeds MAX_HIERARCHY_DEPTH_3D ({}) ",
                        "at entity bits {}; skipping overflowed 3D entity without caching partial matrices"
                    ),
                    MAX_HIERARCHY_DEPTH_3D,
                    leaf_bits
                );
            }
            return None;
        }
        scratch_chain.push(cur);
        match world.get::<&Parent>(cur) {
            Ok(p) if world.contains(p.0) => cur = p.0,
            Ok(_) if authored => return None,
            _ => break,
        }
    }

    for &node in scratch_chain.iter().rev() {
        let (matrix, rotation) = local_frame_3d(node, world, alpha, frame.depth == 0, authored)?;
        frame.matrix *= matrix;
        if authored {
            frame.rotation = (frame.rotation * rotation).normalize();
        }
        frame.depth += 1;
        debug_assert!(frame.depth <= MAX_HIERARCHY_DEPTH_3D);
        cache.insert(node.to_bits().get(), frame);
    }
    Some(frame)
}

fn unparented_or_fallback_transform_3d(entity: Entity, world: &World, alpha: f32) -> Transform {
    let tr = world.get::<&Transform>(entity).ok();
    let prev = world.get::<&PreviousTransform>(entity).ok();
    let glob = world.get::<&GlobalTransform>(entity).ok();
    match (tr.as_deref(), prev.as_deref(), glob.as_deref()) {
        (_, _, Some(g)) if world.get::<&Parent>(entity).is_ok() => {
            let (scale, rotation, position) = g.0.to_scale_rotation_translation();
            Transform {
                position,
                rotation: rotation.normalize(),
                scale,
            }
        }
        (Some(t), Some(p), _) => Transform::interpolate(&p.0, t, alpha),
        (Some(t), None, _) => *t,
        (None, _, Some(g)) => {
            let (scale, rotation, position) = g.0.to_scale_rotation_translation();
            Transform {
                position,
                rotation: rotation.normalize(),
                scale,
            }
        }
        _ => Transform::IDENTITY,
    }
}

fn interpolate_camera_transform_3d(
    entity: Entity,
    world: &World,
    alpha: f32,
    authored: bool,
    cache: &mut HashMap<u64, WorldFrame3d>,
    scratch_chain: &mut Vec<Entity>,
) -> Option<Transform> {
    if world.get::<&Parent>(entity).is_err() {
        return Some(unparented_or_fallback_transform_3d(entity, world, alpha));
    }
    let Some(frame) =
        resolve_interpolated_world_matrix_3d(entity, world, alpha, authored, cache, scratch_chain)
    else {
        return (!authored).then(|| unparented_or_fallback_transform_3d(entity, world, alpha));
    };
    if authored {
        let m = frame.matrix;
        let det = m.determinant();
        if !m.is_finite() || !det.is_finite() || det <= 0.0 {
            return None;
        }
        return Some(Transform {
            position: m.w_axis.truncate(),
            rotation: frame.rotation,
            scale: Vec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length()),
        });
    }
    let (scale, rotation, position) = frame.matrix.to_scale_rotation_translation();
    Some(Transform {
        position,
        rotation: rotation.normalize(),
        scale,
    })
}

/// Extracts the active [`Camera3d`], visible [`Mesh3d`] entities, and unified 3D light rig into
/// `render_world` as [`ExtractedScene3d`].
///
/// ### Zero-Regression 2D Guarantee (`ADR-0010` §4.0 & §6)
/// In an unmarked world without an override or active visible camera, remove any stale
/// `ExtractedScene3d` and return **immediately** without querying lights or meshes or allocating
/// heap memory.
pub fn extract_mesh3d(world: &World, res: &Resources, render_world: &mut Resources) {
    let mut order = match authored::Order::inspect(world, res) {
        Ok(order) => order,
        Err(error) => {
            render_world.remove::<ExtractedScene3d>();
            render_world.insert(ExtractionReport3d {
                authored: true,
                first_error: Some(error),
                ..Default::default()
            });
            return;
        }
    };
    if !order.report.authored {
        render_world.remove::<ExtractionReport3d>();
    }
    let Some(authored::CameraChoice {
        reference,
        source,
        camera,
    }) = order.camera(world, res)
    else {
        render_world.remove::<ExtractedScene3d>();
        if order.report.authored {
            render_world.insert(order.report);
        }
        return;
    };
    let cam_bits = match reference {
        CameraRef3d::Authored(key) => key.scene_entity,
        CameraRef3d::Editor => 0,
        CameraRef3d::Unkeyed(bits) => bits,
    };

    // Reuse previous frame's vectors & interpolation memoization allocations when already active.
    let mut scene = render_world
        .remove::<ExtractedScene3d>()
        .unwrap_or_else(|| ExtractedScene3d {
            report: order.report,
            camera: ExtractedCamera3d {
                camera_ref: reference,
                entity_bits: cam_bits,
                camera: camera.clone(),
                transform: Transform::IDENTITY,
            },
            lights: ExtractedLightRig3d::default(),
            shadow_settings: None,
            atmosphere: ExtractedAtmosphere3d::default(),
            tonemap: Tonemap3d::default(),
            meshes: Vec::new(),
            interp_cache: HashMap::new(),
            scratch_chain: Vec::with_capacity(16),
        });
    scene.interp_cache.clear();
    scene.scratch_chain.clear();

    let alpha = res.get::<Time>().map_or(1.0, Time::fixed_alpha);
    let cam_transform = match source {
        authored::CameraSource::World(cam_entity) => interpolate_camera_transform_3d(
            cam_entity,
            world,
            alpha,
            order.report.authored,
            &mut scene.interp_cache,
            &mut scene.scratch_chain,
        ),
        authored::CameraSource::Override(transform) => Some(transform),
    };
    // Do not fall through to another lens or leave a stale scene available
    // when the selected view cannot supply a finite, rigid camera basis.
    let Some(cam_transform) =
        cam_transform.filter(|t| !order.report.authored || authored::valid_pose(*t))
    else {
        order.report.invalid_transforms += 1;
        render_world.insert(order.report);
        return;
    };
    scene.camera = ExtractedCamera3d {
        camera_ref: reference,
        entity_bits: cam_bits,
        camera,
        transform: cam_transform,
    };
    scene.lights.directionals.clear();
    scene.lights.locals.clear();
    scene.shadow_settings = res.get::<DirectionalShadowSettings3d>().copied();
    let env_res = res.get::<Environment>();
    let raw_day_frac = env_res
        .map(|e| e.clock().day_fraction)
        .or_else(|| res.get::<WorldClock>().map(|c| c.snapshot().day_fraction))
        .unwrap_or(0.0);
    let clock_phase_radians = if raw_day_frac.is_finite() {
        (raw_day_frac.rem_euclid(1.0) * std::f64::consts::TAU) as f32
    } else {
        0.0
    };
    scene.atmosphere = ExtractedAtmosphere3d {
        sky_dome: res.get::<SkyDomeSettings3d>().copied(),
        height_fog: res.get::<HeightFogSettings3d>().copied(),
        env_fog_density: env_res.map(|e| e.weather().fog_density),
        env_cloud_cover: env_res.map(|e| e.weather().cloud_cover),
        clock_phase_radians,
    };
    scene.tonemap = res.get::<Tonemap3d>().copied().unwrap_or_default();
    scene.meshes.clear();
    order.lights(world, alpha, &mut scene);

    // Extract 3D light rig independently of 2D `LookSettings::lighting.enabled` (`ADR-0010` §5.1).
    {
        let mut q = world.query::<(
            Entity,
            &DirectionalLight,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, light, vis, inh) in q.iter() {
            order.report.directionals += 1;
            if hidden(vis, inh) || light.intensity <= 0.0 {
                continue;
            }
            let Some(key) = order.key(entity) else {
                continue;
            };
            if !light.intensity.is_finite()
                || !light.direction.is_finite()
                || !light.color.is_finite()
            {
                order.report.invalid_lights += 1;
                continue;
            }
            let dir_yup = world_space::xyh_to_yup(light.direction)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            order.report.eligible_directionals += 1;
            scene.lights.directionals.push(ExtractedDirLight3d {
                order_key: key,
                stable_id: key.scene_entity,
                direction_yup: dir_yup,
                color_times_intensity: light.color * light.intensity,
                intensity: light.intensity,
                shadows: light.shadows,
            });
        }
    }
    scene
        .lights
        .directionals
        .sort_unstable_by_key(|d| d.order_key);

    let look = res.get::<LookSettings>();
    let lighting_settings = look.map_or_else(LightingSettings::default, |l| l.lighting);
    let ppm = res
        .get::<world_space::PixelsPerMeter>()
        .copied()
        .unwrap_or_default();
    let meters_per_px = ppm.meters_per_pixel();
    let default_point_height =
        LightHeight::screen(if lighting_settings.default_point_height.is_finite() {
            lighting_settings.default_point_height
        } else {
            16.0
        });

    // Extract visible `PointLight2d + Option<&LightHeight>` and `SpotLight + Option<&LightHeight>`
    // independently of 2D `LightingSettings::enabled`, matching `lighting/extract.rs:218-288`
    // (`interpolated_world_matrix` across `Transform` / `PreviousTransform` / `GlobalTransform` /
    // `Parent`, `ADR-0010` §3.3, §5.1 & Milestone `M5`).
    {
        let mut q = world.query::<(
            Entity,
            &PointLight2d,
            Option<&LightHeight>,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, light, height, transform, previous, global, parent, vis, inh) in q.iter() {
            order.report.locals += 1;
            if hidden(vis, inh) || light.intensity <= 0.0 {
                continue;
            }
            let Some(key) = order.key(entity) else {
                continue;
            };
            if !(light.radius.is_finite() && light.radius > 0.0)
                || !(light.intensity.is_finite() && light.intensity > 0.0)
            {
                order.report.invalid_lights += 1;
                continue;
            }
            let Some(linear_rgb) = decode_srgb_light_color_checked(light.color) else {
                order.report.invalid_lights += 1;
                continue;
            };
            let lh = height.copied().unwrap_or(default_point_height);
            if !lh.height.is_finite() {
                order.report.invalid_lights += 1;
                continue;
            }
            let world_matrix =
                interpolated_world_matrix(transform, previous, global, parent, alpha);
            if !world_matrix.is_finite() {
                order.report.invalid_transforms += 1;
                continue;
            }
            let plane = Vec2::new(world_matrix.w_axis.x, world_matrix.w_axis.y);
            let center_xyh = lh.center(plane);
            let position_yup = ppm.xyh_to_yup_meters(center_xyh);
            let radius_m = light.radius * meters_per_px;
            let color_times_intensity = linear_rgb * light.intensity;
            if !(position_yup.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && color_times_intensity.is_finite())
            {
                order.report.invalid_lights += 1;
                continue;
            }
            order.report.eligible_locals += 1;
            scene.lights.locals.push(ExtractedLocalLight3d {
                order_key: key,
                stable_id: key.scene_entity,
                position_yup,
                color_times_intensity,
                radius_m,
                bands: light.bands.max(1),
                kind: ExtractedLocalLightKind3d::Point,
            });
        }
    }
    {
        let mut q = world.query::<(
            Entity,
            &SpotLight,
            Option<&LightHeight>,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, spot, height, transform, previous, global, parent, vis, inh) in q.iter() {
            order.report.locals += 1;
            if hidden(vis, inh) || spot.intensity <= 0.0 {
                continue;
            }
            let Some(key) = order.key(entity) else {
                continue;
            };
            if !(spot.radius.is_finite() && spot.radius > 0.0)
                || !(spot.intensity.is_finite() && spot.intensity > 0.0)
                || !spot.direction.is_finite()
            {
                order.report.invalid_lights += 1;
                continue;
            }
            let Some(linear_rgb) = decode_srgb_light_color_checked(spot.color) else {
                order.report.invalid_lights += 1;
                continue;
            };
            let Some(direction_yup) = world_space::xyh_to_yup(spot.direction).try_normalize()
            else {
                order.report.invalid_lights += 1;
                continue;
            };
            let Some((cos_inner, cos_outer)) =
                sanitize_spot_cone_cosines(spot.inner_deg, spot.outer_deg)
            else {
                order.report.invalid_lights += 1;
                continue;
            };
            let lh = height
                .copied()
                .unwrap_or_else(|| LightHeight::screen(spot.height));
            if !lh.height.is_finite() {
                order.report.invalid_lights += 1;
                continue;
            }
            let world_matrix =
                interpolated_world_matrix(transform, previous, global, parent, alpha);
            if !world_matrix.is_finite() {
                order.report.invalid_transforms += 1;
                continue;
            }
            let plane = Vec2::new(world_matrix.w_axis.x, world_matrix.w_axis.y);
            let center_xyh = lh.center(plane);
            let position_yup = ppm.xyh_to_yup_meters(center_xyh);
            let radius_m = spot.radius * meters_per_px;
            let color_times_intensity = linear_rgb * spot.intensity;
            if !(position_yup.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && color_times_intensity.is_finite())
            {
                order.report.invalid_lights += 1;
                continue;
            }
            order.report.eligible_locals += 1;
            scene.lights.locals.push(ExtractedLocalLight3d {
                order_key: key,
                stable_id: key.scene_entity,
                position_yup,
                color_times_intensity,
                radius_m,
                bands: spot.bands.max(1),
                kind: ExtractedLocalLightKind3d::Spot {
                    direction_yup,
                    cos_inner,
                    cos_outer,
                },
            });
        }
    }
    scene.lights.locals.sort_by_key(|l| {
        (
            l.order_key,
            matches!(l.kind, ExtractedLocalLightKind3d::Spot { .. }),
        )
    });

    let raw_lamp_scale = look.map_or(1.0, |l| l.lights.intensity);
    scene.lights.lamp_scale = if raw_lamp_scale.is_finite() {
        raw_lamp_scale.max(0.0)
    } else {
        0.0
    };
    let raw_sky = res.get::<SkyLight>().copied().unwrap_or_default();
    scene.lights.sky = SkyLight {
        sky: if raw_sky.sky.is_finite() {
            raw_sky.sky.max(Vec3::ZERO)
        } else {
            Vec3::ZERO
        },
        ground_bounce: if raw_sky.ground_bounce.is_finite() {
            raw_sky.ground_bounce.max(Vec3::ZERO)
        } else {
            Vec3::ZERO
        },
        intensity: if raw_sky.intensity.is_finite() && raw_sky.intensity > 0.0 {
            raw_sky.intensity
        } else {
            0.0
        },
    };
    scene.lights.max_gain = if lighting_settings.max_gain.is_finite() {
        lighting_settings.max_gain.max(1.0)
    } else {
        4.0
    };
    scene.lights.ref_wrap = if lighting_settings.wrap.is_finite() {
        lighting_settings.wrap.clamp(0.0, 1.0)
    } else {
        0.0
    };
    scene.lights.ref_sun_bands = lighting_settings.sun_bands.max(1);

    if let Some(reference) = res.get::<LightReference>().copied() {
        let ref_dir_xyh = reference.sun_direction.try_normalize().unwrap_or(Vec3::Z);
        let cpu_ref = CpuReference {
            lights: vec![CpuDirectional {
                l: ref_dir_xyh.to_array(),
                d: [0.0, 0.0],
                ci: (reference.sun_color * reference.sun_intensity).to_array(),
            }],
            sky: CpuSky {
                sky: (reference.sky.sky * reference.sky.intensity).to_array(),
                bounce: (reference.sky.ground_bounce * reference.sky.intensity).to_array(),
            },
        };
        let e_up = Vec3::from_array(e_ref(
            &cpu_ref,
            UP,
            scene.lights.ref_wrap,
            scene.lights.ref_sun_bands,
        ));
        scene.lights.stylized_e_ref_up = e_up.max(Vec3::splat(1e-4));
        scene.lights.rig_exposure = lighting_settings.exposure.max(1e-4);
        scene.lights.has_reference = true;
    } else {
        scene.lights.stylized_e_ref_up = Vec3::ONE;
        scene.lights.rig_exposure = 1.0;
        scene.lights.has_reference = false;
    }

    // Extract visible `Mesh3d` entities using `Mesh3d`-scoped root-first `PreviousTransform`
    // hierarchy interpolation (`ADR-0010` §1 & `M3`).
    {
        let mut q = world.query::<(
            Entity,
            &Mesh3d,
            Option<&ShadowCaster3d>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, mesh3d, shadow_override, vis, inh) in q.iter() {
            order.report.meshes += 1;
            let Some(key) = order.key(entity) else {
                continue;
            };
            if hidden(vis, inh) {
                continue;
            }
            let Some(WorldFrame3d {
                matrix: world_matrix,
                ..
            }) = resolve_interpolated_world_matrix_3d(
                entity,
                world,
                alpha,
                order.report.authored,
                &mut scene.interp_cache,
                &mut scene.scratch_chain,
            )
            else {
                order.report.invalid_transforms += 1;
                continue;
            };
            if !world_matrix.is_finite()
                || (order.report.authored
                    && (!world_matrix.determinant().is_finite()
                        || world_matrix.determinant() == 0.0))
            {
                order.report.invalid_transforms += 1;
                continue;
            }
            let mut instance = MeshInstanceGpu::from_world_matrix(world_matrix, mesh3d.tint);
            if !mesh3d.receive_shadows {
                instance.normal_col1[3] = 1.0;
            }
            let mirrored = is_mirrored_winding(world_matrix);
            let cast_shadows = mesh3d.cast_shadows && shadow_override.is_none_or(|ov| ov.0);
            let blend_shadow_opted_in =
                mesh3d.cast_shadows && shadow_override.is_some_and(|ov| ov.0);
            order.report.eligible_meshes += 1;
            scene.meshes.push(ExtractedMeshItem3d {
                order_key: key,
                entity_bits: key.scene_entity,
                mesh: mesh3d.mesh.clone(),
                materials: mesh3d.materials.clone(),
                world_matrix,
                instance,
                mirrored,
                cast_shadows,
                blend_shadow_opted_in,
            });
        }
    }
    scene.meshes.sort_unstable_by_key(|m| m.order_key);
    scene.report = order.report;
    if scene.report.authored {
        render_world.insert(scene.report);
    }

    render_world.insert(scene);
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_assets::AssetServer;
    use engine_mesh::box_mesh;

    #[test]
    fn hierarchy_depth_cap_is_order_independent_for_ancestor_first_and_leaf_first() {
        let mut assets = AssetServer::default();
        let mesh_h = assets.insert(box_mesh(Vec3::ONE));
        let mat_h = assets.insert(StandardMaterial3d::default());

        let run_with_order = |ancestor_first: bool| -> (bool, bool, Vec<u64>) {
            let mut world = World::new();
            let res = Resources::new();
            let mut rw = Resources::new();

            let _cam = world.spawn((
                Camera3d::default(),
                Transform::from_xyz(0.0, 2.0, 6.0),
                Visibility::VISIBLE,
            ));

            // Spawn 273 entities (`depth 1` root .. `depth 272` valid .. `depth 273` overflow!).
            // Spawn order controls `Entity::to_bits()` iteration order so we exercise BOTH:
            // - `ancestor_first = true`: `d=1`..`d=273` spawned root->leaf (`d=272` cached BEFORE `d=273`!),
            // - `ancestor_first = false`: `d=273`..`d=1` spawned leaf->root (`d=273` evaluated BEFORE `d=272`!).
            let total = MAX_HIERARCHY_DEPTH_3D + 1; // 273
            let mut chain = Vec::with_capacity(total);
            for _ in 0..total {
                chain.push(world.spawn((
                    Transform::from_xyz(1.0, 0.0, 0.0),
                    PreviousTransform(Transform::from_xyz(1.0, 0.0, 0.0)),
                    Visibility::VISIBLE,
                    InheritedVisibility(true),
                )));
            }
            if !ancestor_first {
                chain.reverse(); // Now `chain[272]` (leaf at depth 273) has the LOWEST entity bits!
            }
            for depth_idx in 1..total {
                let parent_e = chain[depth_idx - 1];
                let child_e = chain[depth_idx];
                world.insert_one(child_e, Parent(parent_e)).unwrap();
            }

            let e_mid = chain[100]; // depth 101
            let e_272 = chain[MAX_HIERARCHY_DEPTH_3D - 1]; // depth 272 (must succeed)
            let e_273 = chain[MAX_HIERARCHY_DEPTH_3D]; // depth 273 (must be rejected)
            for &e in &[e_mid, e_272, e_273] {
                world
                    .insert_one(
                        e,
                        Mesh3d {
                            mesh: mesh_h.clone(),
                            materials: vec![mat_h.clone()],
                            tint: engine_core::Color::WHITE,
                            cast_shadows: true,
                            receive_shadows: true,
                        },
                    )
                    .unwrap();
            }

            extract_mesh3d(&world, &res, &mut rw);
            let extracted = rw.get::<ExtractedScene3d>().expect("ExtractedScene3d");
            let bits: Vec<u64> = extracted.meshes.iter().map(|m| m.entity_bits).collect();
            let has_272 = bits.contains(&e_272.to_bits().get());
            let has_273 = bits.contains(&e_273.to_bits().get());
            if let Some(item_272) = extracted
                .meshes
                .iter()
                .find(|m| m.entity_bits == e_272.to_bits().get())
            {
                let x = item_272.world_matrix.w_axis.x;
                assert!(
                    (x - 272.0).abs() < 1e-3,
                    "depth-272 entity world X should accumulate 272.0m, got {x}"
                );
            }
            (has_272, has_273, bits)
        };

        let (anc_has_272, anc_has_273, anc_bits) = run_with_order(true);
        let (leaf_has_272, leaf_has_273, leaf_bits) = run_with_order(false);

        assert!(anc_has_272, "ancestor-first must accept depth 272");
        assert!(
            !anc_has_273,
            "ancestor-first must reject depth 273 even when depth 272 is cached"
        );
        assert!(leaf_has_272, "leaf-first must accept depth 272");
        assert!(!leaf_has_273, "leaf-first must reject depth 273");
        assert_eq!(anc_bits.len(), 2);
        assert_eq!(leaf_bits.len(), 2);
    }

    #[test]
    fn yup_meters_to_ground_light_round_trips_bit_for_bit_across_power_of_two_ppm() {
        for &px_per_m in &[1u32, 8, 16, 32, 64, 128] {
            let ppm = world_space::PixelsPerMeter::new(px_per_m).unwrap();
            for pos in [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(-2.55, 0.45, 1.55),
                Vec3::new(1.45, 2.25, -1.55),
                Vec3::new(17.375, 0.125, -42.625),
            ] {
                let (tf, lh) = yup_meters_to_ground_light(pos, ppm);
                let center_xyh = lh.center(Vec2::new(tf.position.x, tf.position.y));
                let back_yup = ppm.xyh_to_yup_meters(center_xyh);
                assert_eq!(
                    back_yup.to_array().map(f32::to_bits),
                    pos.to_array().map(f32::to_bits),
                    "lossless IEEE-754 exponent round-trip failed for ppm={px_per_m} pos={pos:?}"
                );
            }
        }
    }

    #[test]
    fn sanitize_spot_cone_cosines_handles_hostile_and_inverted_angles_without_panicking() {
        let hostile = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -90.0,
            -0.0,
            0.0,
            15.0,
            30.0,
            90.0,
            180.0,
            360.0,
        ];
        for &inner in &hostile {
            for &outer in &hostile {
                let res = sanitize_spot_cone_cosines(inner, outer);
                if !(inner.is_finite() && outer.is_finite() && outer > 0.0) {
                    assert!(
                        res.is_none(),
                        "expected None for ({inner}, {outer}), got {res:?}"
                    );
                } else {
                    let (ci, co) = res.expect("valid positive finite outer_deg");
                    assert!(ci.is_finite() && co.is_finite());
                    assert!(
                        (-1.0..=1.0).contains(&co) && (-1.0..=1.0).contains(&ci) && ci >= co,
                        "expected 1 >= cos_inner ({ci}) >= cos_outer ({co}) >= -1 for ({inner}, {outer})"
                    );
                }
            }
        }
        // Inverted `inner_deg > outer_deg` collapses cleanly to `cos_inner == cos_outer`.
        let (ci_inv, co_inv) = sanitize_spot_cone_cosines(45.0, 20.0).unwrap();
        assert_eq!(ci_inv.to_bits(), co_inv.to_bits());
        assert!((co_inv - 20.0f32.to_radians().cos()).abs() < 1e-6);
    }

    #[test]
    fn extract_local_lights_covers_hidden_spot_height_override_screen_vs_ground_z_offset_and_parented_matrix()
     {
        let mut world = World::new();
        let mut res = Resources::new();
        res.insert(world_space::PixelsPerMeter::new(16).unwrap());
        let mut rw = Resources::new();

        world.spawn((
            Camera3d::default(),
            Transform::from_xyz(0.0, 4.0, 8.0),
            Visibility::VISIBLE,
        ));

        // 1) Hidden `SpotLight`s (`Visibility::HIDDEN` and `InheritedVisibility(false)`) must drop:
        let mut hid_spot = SpotLight::new(engine_core::Color::WHITE, 64.0, Vec3::NEG_Z);
        hid_spot.intensity = 2.0;
        world.spawn((Transform::IDENTITY, Visibility::HIDDEN, hid_spot));
        world.spawn((Transform::IDENTITY, InheritedVisibility(false), hid_spot));

        // 2) `SpotLight` without `LightHeight` falls back to `LightHeight::screen(spot.height)`:
        //    At `plane = (16, 32)` and `spot.height = 48` (`ppm = 16`):
        //    `from_plane((16, 32), 48) = (16, 32 + 48, 48) = (16, 80, 48)` -> `(1.0, 3.0, 5.0)` m!
        let mut fallback_spot = SpotLight::new(engine_core::Color::WHITE, 64.0, Vec3::NEG_Z);
        fallback_spot.height = 48.0;
        let e_spot_fb = world.spawn((Transform::from_xyz(16.0, 32.0, 0.0), fallback_spot));

        // 3) `SpotLight` with explicit `LightHeight::ground(24.0)` overrides `spot.height = 48.0`:
        //    At `plane = (16, 32)` -> `(16, 32, 24)` -> `(1.0, 1.5, 2.0)` m!
        let e_spot_ov = world.spawn((
            Transform::from_xyz(16.0, 32.0, 0.0),
            LightHeight::ground(24.0),
            fallback_spot,
        ));

        // 4) Distinct `LightHeight::screen(32)` vs `LightHeight::ground(32)` Z-offset at same `plane = (-32, 64)`:
        //    - `ground(32)`: `(-32, 64, 32)` px -> `(-2.0, 2.0, 4.0)` m
        //    - `screen(32)`: `(-32, 64 + 32, 32) = (-32, 96, 32)` px -> `(-2.0, 2.0, 6.0)` m (`+2.0 m` `+Z_yup`!)
        let e_pt_gnd = world.spawn((
            Transform::from_xyz(-32.0, 64.0, 0.0),
            LightHeight::ground(32.0),
            PointLight2d::new(engine_core::Color::WHITE, 48.0),
        ));
        let e_pt_scr = world.spawn((
            Transform::from_xyz(-32.0, 64.0, 0.0),
            LightHeight::screen(32.0),
            PointLight2d::new(engine_core::Color::WHITE, 48.0),
        ));

        // 5) Parented `PointLight2d` and `SpotLight` use `GlobalTransform` (matching 2D `lighting/extract.rs`):
        let parent_e = world.spawn((Transform::from_xyz(999.0, 999.0, 0.0),));
        let e_parented_pt = world.spawn((
            Parent(parent_e),
            Transform::from_xyz(999.0, 999.0, 0.0),
            GlobalTransform(Mat4::from_translation(Vec3::new(80.0, -32.0, 0.0))),
            LightHeight::ground(16.0),
            PointLight2d::new(engine_core::Color::WHITE, 48.0),
        ));

        extract_mesh3d(&world, &res, &mut rw);
        let scene = rw.get::<ExtractedScene3d>().expect("ExtractedScene3d");
        assert_eq!(
            scene.lights.locals.len(),
            5,
            "Both hidden SpotLights must be excluded"
        );
        let find = |e: Entity| {
            scene
                .lights
                .locals
                .iter()
                .find(|l| l.stable_id == e.to_bits().get())
                .unwrap()
                .position_yup
        };
        assert_eq!(find(e_spot_fb), Vec3::new(1.0, 3.0, 5.0));
        assert_eq!(find(e_spot_ov), Vec3::new(1.0, 1.5, 2.0));
        assert_eq!(find(e_pt_gnd), Vec3::new(-2.0, 2.0, 4.0));
        assert_eq!(find(e_pt_scr), Vec3::new(-2.0, 2.0, 6.0));
        assert_eq!(find(e_parented_pt), Vec3::new(5.0, 1.0, -2.0));
    }
}
