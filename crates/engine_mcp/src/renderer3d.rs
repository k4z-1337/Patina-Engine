//! Shared desktop/offscreen M7 3D GPU preview and screenshot renderer (`#5507`, `#5528`).
//!
//! Used identically by Patina Studio (`StudioRenderer3d`, rendering into an `egui`-registered
//! offscreen texture and servicing hosted `viewport {"capture_3d": ...}` requests) and by
//! standalone headless `patina-mcp` (`viewport {"capture_3d": ...}` on an offscreen `wgpu` device).
//!
//! Guarantees 100% Studio/MCP render & read parity across:
//! - Route A (`pixel_art`, `ScalingMode::Expand` with `internal_size = 320×180.min(target_size)`)
//!   and Route B (`native`, `scale_factor` `0.25..=2.0`, `1×`/`4×` MSAA with fallback negotiation),
//!   filling 100% of the requested target with zero pillarbox/letterbox bars so 3D gizmos,
//!   wireframe outlines, picking, and shaded pixels align 1:1 across arbitrary viewport ratios.
//! - M4 stabilized directional cascades, M6 procedural sky dome & analytical height fog, and M7
//!   bloom, 3D-LUT colour grading, vignette, tone-mapping, and PBR / stylized-banded shading.
//! - Explicit `AssetServer::unload` + event pump/drain eviction when `.glb` files change on disk.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use engine_assets::{AssetEvent, AssetServer, Handle, ImageAsset};
use engine_core::digest::sha256_hex;
use engine_core::world_space::{self, PixelsPerMeter};
use engine_core::{
    Color, Environment, Events, Resources, ScalingMode, Transform, ViewportConfig, WeatherState,
    World, WorldClock, WorldTime,
};
use engine_debug::RgbaImage;
use engine_mesh::authored_mesh::{AuthoredMesh3d, AuthoredMeshSource3d};
use engine_mesh::gltf_loader::{
    GlbInspectFailure, GlbInspectionReport, MAX_GLB_FILE_BYTES, check_glb_file_bytes,
    inspect_authored_glb_with_document, load_glb_from_bytes,
};
use engine_mesh::light3d::{AuthoredLight3d, Light3d, LightKind3d};
use engine_mesh::{
    Camera3d, DirectionalShadowConfig3d, GltfSceneAsset, HeightFogSettings3d, Mesh3d, MeshAsset,
    Projection3d, RenderResolution3d, ShadingModel3d, ShadowCascadeCount3d, SkyDomeSettings3d,
    SkyMode3d, StandardMaterial3d, box_mesh, plane, uv_sphere,
};
use engine_render::mesh3d::{
    DirectionalShadowSettings3d, Tonemap3d, extract_mesh3d, spawn_gltf_scene,
    yup_meters_to_ground_light,
};
use engine_render::{
    BloomSettings, DirectionalLight, ExternalTarget, GRADE_LUT_DEFAULT_SIZE, GpuContext,
    GradeSettings, LightSettings, LookQuality, LookSettings, PointLight2d, Renderer, SkyLight,
    SpotLight, ViewportLayout, VignetteSettings, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom, grade_lut_from_fn, meadow_day_rgb, read_texture_rgba8,
};
use engine_scene::project_path::confined_join;
use engine_scene::viewport::gizmo3d::{
    GROUND_3D_HALF_M, document_space, reference_ground_m, resolved_objects_3d,
};
use engine_scene::viewport::{
    CAMERA_3D_DEFAULT_FOV_Y_RAD, CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_MAX_DISTANCE_M,
    CAMERA_3D_MIN_DISTANCE_M, CAMERA_3D_PITCH_LIMIT_RAD, Camera3dFrameTarget, Camera3dPatch,
    Camera3dState, Renderer3dQuality, Renderer3dResolution, Renderer3dRuntimeStatus,
    Renderer3dShading, Renderer3dState, Renderer3dTonemap,
};
use engine_scene::{
    ComponentRegistry, FrozenModels3d, Play3dRefusal, PrefabRegistry, Refused3d, SceneDocument,
    SceneEntityId, document::Space,
};
use glam::{DVec3, Quat, UVec2, Vec2, Vec3};

/// Pixel-art base grid (`320×180`), expanded proportionally via `ScalingMode::Expand` so non-16:9
/// editor panels render wall-to-wall without pillarbox or letterbox bars.
pub const INTERNAL_PIXEL_ART_SIZE: UVec2 = UVec2::new(320, 180);

/// Default 3D capture dimensions (`[width, height]` in pixels), matching `GAME_FRAME_SIZE`.
pub const DEFAULT_CAPTURE_3D_SIZE: [u32; 2] = [640, 360];

/// Minimum 3D capture edge in pixels.
pub const MIN_CAPTURE_3D_DIM: u32 = 64;

/// Maximum 3D capture edge in pixels.
pub const MAX_CAPTURE_3D_DIM: u32 = 2048;

/// Dark theme clear colour (`PatinaDark` & headless standalone default).
pub const DARK_CLEAR_RGBA8: [u8; 4] = [18, 23, 29, 255];

/// Light theme clear colour (`PatinaLight`).
pub const LIGHT_CLEAR_RGBA8: [u8; 4] = [226, 224, 216, 255];

/// Lossy `f64 -> f32` helper for finite numbers already clamped to `[lo, hi]` within `f32` range.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn bounded_f32(v: f64, lo: f64, hi: f64, fallback: f32) -> f32 {
    if !v.is_finite() {
        return fallback;
    }
    let clamped = v.clamp(lo, hi);
    let out = clamped as f32;
    if out.is_finite() { out } else { fallback }
}

/// Perspective lens + orbit camera state rendered by [`PreviewRenderer3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviewLens3d {
    pub camera: Camera3dState,
    pub fov_y_rad: f64,
    pub near_m: f64,
    pub far_m: f64,
}

impl From<Camera3dState> for PreviewLens3d {
    fn from(camera: Camera3dState) -> Self {
        Self {
            camera,
            fov_y_rad: CAMERA_3D_DEFAULT_FOV_Y_RAD,
            near_m: 0.05,
            far_m: 2_000.0,
        }
    }
}

/// What 3D content [`PreviewRenderer3d`] populates into the temporary render world.
pub enum PreviewTarget3d<'a> {
    /// Open/shared scene 3D Viewport Stage (`surface = "viewport_3d"`).
    ViewportStage {
        doc: &'a SceneDocument,
        registry: &'a ComponentRegistry,
        prefabs: &'a PrefabRegistry,
        selected: &'a [SceneEntityId],
    },
    /// Project `.glb` 3D Model Inspector preview (`surface = "glb_inspector"`).
    GlbInspector { rel_path: &'a str },
}

impl PreviewTarget3d<'_> {
    #[must_use]
    pub const fn surface_label(&self) -> &'static str {
        match self {
            Self::ViewportStage { .. } => "viewport_3d",
            Self::GlbInspector { .. } => "glb_inspector",
        }
    }
}

/// Complete scene/view inputs for one M7 3D preview or screenshot render.
pub struct PreviewSceneInputs3d<'a> {
    pub project_root: &'a Path,
    pub settings: &'a Renderer3dState,
    pub lens: PreviewLens3d,
    pub clear_rgba8: [u8; 4],
    pub target: PreviewTarget3d<'a>,
}

/// Structured failure returned by [`PreviewRenderer3d::capture_scene_png`].
#[derive(Debug, Clone)]
pub struct Capture3dFailure {
    pub code: &'static str,
    pub path: &'static str,
    pub message: String,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
}

/// Raw PNG + GPU telemetry returned by [`PreviewRenderer3d::capture_scene_png`].
#[derive(Debug, Clone)]
pub struct Capture3dRaw {
    pub png: Vec<u8>,
    pub sha256: String,
    pub size: [u32; 2],
    pub crop: [u32; 4],
    pub backend: String,
    pub adapter: String,
    pub status: Renderer3dRuntimeStatus,
}

#[derive(Clone, PartialEq, Eq)]
struct GlbStamp {
    full_path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl GlbStamp {
    fn from_meta(full_path: PathBuf, meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        let dev_ino = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        Self {
            full_path,
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev_ino,
        }
    }
}

struct CachedGlbScene {
    stamp: GlbStamp,
    scene: GltfSceneAsset,
    min_y: f32,
    last_used_frame: u64,
}

/// One moment of a 3D game: its world, and the models it started with ([`FrozenModels3d`]).
#[derive(Clone, Copy)]
pub struct GameScene3d<'a> {
    pub world: &'a World,
    pub models: &'a FrozenModels3d,
}

/// What of an entity decides which meshes the game's batch holds. Everything else about it is
/// copied each frame.
#[derive(Clone, PartialEq)]
struct GameShape {
    id: SceneEntityId,
    parent: Option<SceneEntityId>,
    /// The kind of mesh, and its model when it is a `.glb`.
    mesh: Option<(AuthoredMeshSource3d, Option<String>)>,
}

/// The game's meshes, resolved in a world of their own, so drawing adds nothing to the game.
struct GameBatch3d {
    shapes: Vec<GameShape>,
    models: FrozenModels3d,
    world: World,
    entities: BTreeMap<SceneEntityId, engine_core::Entity>,
    resolved: engine_mesh::ResolvedMeshes3d,
}

/// Whether `held` are the models `now`. Equal ones read again take the place of those held, so
/// that they are compared once and only one copy is kept.
fn same_models(held: &mut FrozenModels3d, now: &FrozenModels3d) -> bool {
    if Arc::ptr_eq(held, now) {
        return true;
    }
    let same = **held == **now;
    if same {
        *held = Arc::clone(now);
    }
    same
}

/// Models with a texture over this GPU's limit. Nothing else about the game can change that.
struct Undrawable3d {
    shapes: Vec<GameShape>,
    models: FrozenModels3d,
    refused: Refused3d,
}

/// Why a frame of the game was not drawn, about the scene as a whole.
fn frame_refused(
    code: &'static str,
    expected: impl Into<String>,
    got: impl Into<String>,
    hint: &'static str,
) -> Refused3d {
    let got = got.into();
    Box::new(Play3dRefusal {
        code,
        path: "scene/entities".to_owned(),
        entity: None,
        asset: None,
        expected: expected.into(),
        message: format!("The 3D game frame was not drawn: {got}."),
        got,
        hint,
        cause: None,
    })
}

const RETRY_GPU: &str = "Check the GPU and its driver, then draw the frame again.";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MaterialCacheKey {
    rgba8: [u8; 4],
    metallic_pct: u8,
    roughness_pct: u8,
    banded: bool,
    emissive: bool,
}

/// RAII guard that lends [`PreviewRenderer3d`]'s [`AssetServer`] into `sim_resources` for extraction
/// and GPU rendering and unconditionally restores it (plus drains queued asset events) on drop —
/// including when `catch_unwind` catches an out-of-memory or validation panic during `capture_3d`.
struct LentAssetServerGuard<'a> {
    slot: &'a mut AssetServer,
    sim_resources: &'a mut Resources,
}

impl<'a> LentAssetServerGuard<'a> {
    fn lend(slot: &'a mut AssetServer, sim_resources: &'a mut Resources) -> Self {
        slot.pump(sim_resources);
        let lent = std::mem::replace(slot, AssetServer::new(""));
        sim_resources.insert(lent);
        Self {
            slot,
            sim_resources,
        }
    }
}

impl Drop for LentAssetServerGuard<'_> {
    fn drop(&mut self) {
        if let Some(returned) = self.sim_resources.remove::<AssetServer>() {
            *self.slot = returned;
        }
        drain_asset_event_buffers(self.sim_resources);
    }
}

/// Shared `egui`-free M7 3D preview & screenshot GPU renderer.
pub struct PreviewRenderer3d {
    renderer: Renderer,
    backend_name: &'static str,
    adapter_name: String,
    max_texture_dimension_2d: u32,
    assets: AssetServer,
    sim_resources: Resources,
    render_world: Resources,
    lut_handle: Handle<ImageAsset>,
    box_mesh: Handle<MeshAsset>,
    plane_mesh: Handle<MeshAsset>,
    sphere_mesh: Handle<MeshAsset>,
    material_cache: BTreeMap<MaterialCacheKey, Handle<StandardMaterial3d>>,
    glb_override_cache: BTreeMap<(u64, bool), Handle<StandardMaterial3d>>,
    glb_cache: BTreeMap<String, CachedGlbScene>,
    retired_glb_scenes: Vec<GltfSceneAsset>,
    game_batch: Option<GameBatch3d>,
    /// The game this GPU cannot draw, so that a frame of it is not decoded again to say so.
    undrawable: Option<Undrawable3d>,
    frame_index: u64,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    target_size: [u32; 2],
}

impl PreviewRenderer3d {
    /// Format rendered by `ExternalTarget` (`engine_render` encodes sRGB in shader for `Rgba8Unorm`).
    pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// Initializes the M7 3D preview renderer on an existing `wgpu` `(instance, adapter, device, queue)`.
    pub fn new(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Self {
        let info = adapter.get_info();
        let backend_name = info.backend.to_str();
        let adapter_name = info.name;
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d;
        let clamped_size = clamp_external_size(max_texture_dimension_2d, width, height);
        let target_tex = create_target_texture(
            &device,
            clamped_size[0],
            clamped_size[1],
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let vp = viewport_config_for_target(
            UVec2::new(clamped_size[0], clamped_size[1]),
            Color::from_rgba8(
                DARK_CLEAR_RGBA8[0],
                DARK_CLEAR_RGBA8[1],
                DARK_CLEAR_RGBA8[2],
                DARK_CLEAR_RGBA8[3],
            ),
        );
        let gpu = GpuContext {
            instance,
            adapter,
            device,
            queue,
        };
        let renderer = Renderer::new(gpu, None, &vp);

        let mut assets = AssetServer::new("");
        let lut_handle = assets.insert(grade_lut_from_fn(GRADE_LUT_DEFAULT_SIZE, meadow_day_rgb));
        let box_mesh = assets.insert(box_mesh(Vec3::ONE));
        let plane_mesh = assets.insert(plane(Vec2::ONE));
        let sphere_mesh = assets.insert(uv_sphere(0.5, 24, 16));

        let mut sim_resources = Resources::new();
        // Flush initial static handles' `Loaded` events once at construction so subsequent `.glb`
        // reloads share one monotonic `Events<AssetEvent<...>>` cursor stream.
        assets.pump(&mut sim_resources);
        drain_asset_event_buffers(&mut sim_resources);

        Self {
            renderer,
            backend_name,
            adapter_name,
            max_texture_dimension_2d,
            assets,
            sim_resources,
            render_world: Resources::new(),
            lut_handle,
            box_mesh,
            plane_mesh,
            sphere_mesh,
            material_cache: BTreeMap::new(),
            glb_override_cache: BTreeMap::new(),
            glb_cache: BTreeMap::new(),
            retired_glb_scenes: Vec::new(),
            game_batch: None,
            undrawable: None,
            frame_index: 0,
            target_tex,
            target_view,
            target_size: clamped_size,
        }
    }

    /// Opens an offscreen headless `wgpu` device (honoring `WGPU_BACKEND` strictly when set, else
    /// trying primary backends then GL) and constructs a [`PreviewRenderer3d`].
    pub fn open_offscreen(width: u32, height: u32) -> Result<Self, String> {
        let (instance, adapter, device, queue) = open_offscreen_gpu()?;
        Ok(Self::new(instance, adapter, device, queue, width, height))
    }

    /// Active offscreen display target dimensions `[width, height]` in physical pixels.
    #[inline]
    #[must_use]
    pub const fn target_size(&self) -> [u32; 2] {
        self.target_size
    }

    /// View of the primary display target texture (`RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`).
    #[inline]
    #[must_use]
    pub const fn target_view(&self) -> &wgpu::TextureView {
        &self.target_view
    }

    /// Backend identifier (`"vulkan"`, `"metal"`, `"dx12"`, `"gl"`, ...).
    #[inline]
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Adapter display name reported by `wgpu`.
    #[inline]
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Maximum 2D texture edge supported by the active device.
    #[inline]
    #[must_use]
    pub const fn max_texture_dimension_2d(&self) -> u32 {
        self.max_texture_dimension_2d
    }

    /// Reference to the underlying [`Renderer`].
    #[inline]
    #[must_use]
    pub const fn inner_renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Number of `.glb` scenes currently resident in `glb_cache` (exposed for cache/eviction tests).
    #[inline]
    #[must_use]
    pub fn cached_glb_count(&self) -> usize {
        self.glb_cache.len()
    }

    /// Number of resident `.glb` shading-override materials (exposed for cache/eviction tests).
    #[inline]
    #[must_use]
    pub fn cached_glb_override_material_count(&self) -> usize {
        self.glb_override_cache.len()
    }

    /// Test hook exercising [`LentAssetServerGuard`] across simulated panics (`catch_unwind`).
    #[doc(hidden)]
    pub fn run_with_lent_assets_for_test<R>(&mut self, f: impl FnOnce(&Resources) -> R) -> R {
        let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
        f(guard.sim_resources)
    }

    /// Deterministic inactive status reported when no 3D surface is actively displayed (e.g. Studio
    /// is in 2D view, Play mode, or another non-3D tab), preserving known device capabilities
    /// while clearing active sizes, pass counters, and errors.
    #[must_use]
    pub fn inactive_status(&self) -> Renderer3dRuntimeStatus {
        let msaa4 = self.renderer.msaa4_support();
        Renderer3dRuntimeStatus {
            active: false,
            surface: None,
            backend: Some(self.backend_name),
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            ..Renderer3dRuntimeStatus::default()
        }
    }

    /// Reads back the latest rendered primary `Rgba8Unorm` frame from the GPU (`width * height * 4` bytes).
    pub fn readback_rgba8(&self) -> Result<Vec<u8>, String> {
        read_texture_rgba8(self.renderer.gpu(), &self.target_tex).map_err(|e| e.to_string())
    }

    /// Ensures the primary display target texture matches `clamp_external_size(..., width, height)`.
    /// Returns `true` if `target_tex` / `target_view` was reallocated.
    pub fn ensure_size(&mut self, width: u32, height: u32) -> bool {
        let next = clamp_external_size(self.max_texture_dimension_2d, width, height);
        if next == self.target_size {
            return false;
        }
        let device = &self.renderer.gpu().device;
        self.target_tex = create_target_texture(
            device,
            next[0],
            next[1],
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        self.target_view = self
            .target_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.target_size = next;
        true
    }

    /// Renders `inputs` into the primary display target texture (`self.target_tex`), resizing it
    /// if needed. `requested_output_px` is the panel's size, not rounded, as the picture must fit
    /// its exact shape. Returns `(status, target_resized)`.
    pub fn render_to_display_target(
        &mut self,
        inputs: &PreviewSceneInputs3d<'_>,
        requested_output_px: [f64; 2],
    ) -> (Renderer3dRuntimeStatus, bool) {
        let [w, h] = requested_output_px;
        let resized = self.ensure_size(whole_px(w), whole_px(h));
        let external = ExternalTarget {
            view: self.target_view.clone(),
            size: UVec2::new(self.target_size[0], self.target_size[1]),
            format: Self::TARGET_FORMAT,
        };
        let label = inputs.target.surface_label();
        let status = self.render_into_target(inputs, &external, w / h, label);
        (status, resized)
    }

    /// Renders `inputs` into a dedicated offscreen capture texture (never disturbing Studio's
    /// primary `egui` `target_tex` or `renderer_3d_runtime_status`), reads back RGBA8 pixels,
    /// crops to `crop` (or the full `[width, height]`), and encodes a bounded PNG + SHA-256 digest.
    ///
    /// A panic is passed on to the caller, after the renderer's large GPU targets are dropped.
    pub fn capture_scene_png(
        &mut self,
        inputs: &PreviewSceneInputs3d<'_>,
        requested_size_px: [u32; 2],
        crop: Option<[u32; 4]>,
    ) -> Result<Capture3dRaw, Capture3dFailure> {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.capture_scene_png_inner(inputs, requested_size_px, crop)
        }));
        match caught {
            Ok(result) => result,
            Err(panic) => {
                // The usual release draws two frames, which could panic again on a half-updated
                // renderer. Dropping its passes draws nothing.
                self.renderer.drop_frame_passes();
                std::panic::resume_unwind(panic)
            }
        }
    }

    fn capture_scene_png_inner(
        &mut self,
        inputs: &PreviewSceneInputs3d<'_>,
        requested_size_px: [u32; 2],
        crop: Option<[u32; 4]>,
    ) -> Result<Capture3dRaw, Capture3dFailure> {
        let [w, h] = requested_size_px;
        if w == 0 || h == 0 {
            return Err(Capture3dFailure {
                code: "invalid_arguments",
                path: "capture_3d.size",
                message: format!("Requested 3D capture size {w}x{h} must be non-zero."),
                expected: format!(
                    "width and height in {MIN_CAPTURE_3D_DIM}..={}",
                    self.max_texture_dimension_2d.min(MAX_CAPTURE_3D_DIM)
                ),
                got: format!("[{w}, {h}]"),
                hint: "Pass positive pixel dimensions within 64..=2048.",
            });
        }
        if w > self.max_texture_dimension_2d || h > self.max_texture_dimension_2d {
            return Err(Capture3dFailure {
                code: "capture_3d_size_exceeds_device",
                path: "capture_3d.size",
                message: format!(
                    "Requested 3D capture size {w}x{h} exceeds this GPU's {}px 2D texture limit.",
                    self.max_texture_dimension_2d
                ),
                expected: format!(
                    "width and height in {MIN_CAPTURE_3D_DIM}..={}",
                    self.max_texture_dimension_2d.min(MAX_CAPTURE_3D_DIM)
                ),
                got: format!("[{w}, {h}]"),
                hint: "Request a smaller capture_3d.size within the device's max_texture_dimension_2d.",
            });
        }
        let needs_shrink = requested_size_px != self.target_size;
        let crop_rect = crop.unwrap_or([0, 0, w, h]);
        let capture_tex = create_target_texture(
            &self.renderer.gpu().device,
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let capture_view = capture_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let external = ExternalTarget {
            view: capture_view,
            size: UVec2::new(w, h),
            format: Self::TARGET_FORMAT,
        };
        let aspect = f64::from(w) / f64::from(h);
        let label = inputs.target.surface_label();
        let status = self.render_into_target(inputs, &external, aspect, label);
        if let Some(err_code) = status.native_target_error {
            drop(external);
            drop(capture_tex);
            if needs_shrink {
                self.release_transient_capture_targets();
            }
            return Err(Capture3dFailure {
                code: err_code,
                path: "capture_3d.size",
                message: format!(
                    "3D native render target ({}x{} at scale_factor {:.2}) was refused by device limits ({err_code}).",
                    status.native_size_px[0],
                    status.native_size_px[1],
                    inputs.settings.scale_factor
                ),
                expected: format!(
                    "scaled native dimensions <= {}px",
                    self.max_texture_dimension_2d
                ),
                got: format!(
                    "[{} , {}]",
                    status.native_size_px[0], status.native_size_px[1]
                ),
                hint: "Reduce renderer_3d.scale_factor or capture_3d.size, or switch renderer_3d.resolution to pixel_art.",
            });
        }
        if !status.active {
            drop(external);
            drop(capture_tex);
            if needs_shrink {
                self.release_transient_capture_targets();
            }
            return Err(Capture3dFailure {
                code: "capture_3d_failed",
                path: "capture_3d",
                message: format!(
                    "3D renderer did not produce an active frame for {w}x{h} capture."
                ),
                expected: "an active 3D render pass (renderer_3d_status.active == true)".into(),
                got: "renderer_3d_status.active == false".into(),
                hint: "Verify capture_3d.size and 3D renderer settings and retry.",
            });
        }
        let rgba8_res = read_texture_rgba8(self.renderer.gpu(), &capture_tex);
        drop(external);
        drop(capture_tex);
        if needs_shrink {
            self.release_transient_capture_targets();
        }
        let rgba8 = rgba8_res.map_err(|e| Capture3dFailure {
            code: "capture_3d_failed",
            path: "capture_3d",
            message: format!("Could not read back 3D capture pixels from GPU: {e}"),
            expected: format!("a {w}x{h} Rgba8Unorm readback"),
            got: e.to_string(),
            hint: "Check GPU availability and retry viewport capture_3d.",
        })?;
        let png =
            crop_and_encode_png(&rgba8, [w, h], crop_rect).map_err(|reason| Capture3dFailure {
                code: "capture_3d_failed",
                path: "capture_3d",
                message: format!("Could not encode 3D capture PNG: {reason}"),
                expected: "valid RGBA8 image crop and PNG encoding".into(),
                got: reason,
                hint: "Verify capture_3d.size and capture_3d.crop bounds and retry.",
            })?;
        let sha256 = sha256_hex(&png);
        Ok(Capture3dRaw {
            png,
            sha256,
            size: [w, h],
            crop: crop_rect,
            backend: self.backend_name.to_owned(),
            adapter: self.adapter_name.clone(),
            status,
        })
    }

    /// Shrinks and releases oversized transient GPU render targets (`NativeState.targets`,
    /// `GradePass`, `PostStack` / bloom mip chain, and directional shadow atlas) after an off-size
    /// `capture_scene_png` call without disturbing `self.target_tex`.
    fn release_transient_capture_targets(&mut self) {
        const SHRINK_DIM: u32 = 64;
        let tiny_tex = create_target_texture(
            &self.renderer.gpu().device,
            SHRINK_DIM,
            SHRINK_DIM,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let tiny_external = ExternalTarget {
            view: tiny_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            size: UVec2::splat(SHRINK_DIM),
            format: Self::TARGET_FORMAT,
        };
        let clear = Color::from_rgba8(
            DARK_CLEAR_RGBA8[0],
            DARK_CLEAR_RGBA8[1],
            DARK_CLEAR_RGBA8[2],
            DARK_CLEAR_RGBA8[3],
        );
        self.sim_resources
            .insert(viewport_config_for_target(tiny_external.size, clear));
        self.sim_resources.insert(Tonemap3d::None);
        self.sim_resources
            .insert(DirectionalShadowSettings3d::disabled());
        let _ = self.sim_resources.remove::<SkyDomeSettings3d>();
        let _ = self.sim_resources.remove::<HeightFogSettings3d>();
        forget_game_resources(&mut self.sim_resources);
        self.sim_resources.insert(LookSettings {
            quality: LookQuality::High,
            gl_quality_cap: LookQuality::High,
            lights: LightSettings {
                enabled: false,
                intensity: 0.0,
            },
            bloom: BloomSettings {
                enabled: true,
                ..BloomSettings::default()
            },
            grade: GradeSettings {
                enabled: true,
                lut: Some(self.lut_handle.clone()),
                ..GradeSettings::default()
            },
            vignette: VignetteSettings {
                enabled: false,
                ..VignetteSettings::default()
            },
            ..LookSettings::default()
        });

        // Pass 1: 64x64 Native (0.25x, 1x MSAA) with bloom + grade shrinks GradePass and PostStack
        // from up to 2048x2048 (64 MiB) down to 64x64 (< 64 KiB) and frees any shadow atlas.
        let mut shrink_world = World::new();
        shrink_world.spawn((
            Camera3d {
                resolution: RenderResolution3d::Native {
                    scale_factor: 0.25,
                    msaa_samples: 1,
                },
                ..Camera3d::default()
            },
            Transform::from_xyz(0.0, 1.0, 4.0),
        ));
        {
            let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
            extract_look(&shrink_world, guard.sim_resources, &mut self.render_world);
            extract_lighting(&shrink_world, guard.sim_resources, &mut self.render_world);
            extract_sprites(&shrink_world, guard.sim_resources, &mut self.render_world);
            extract_view_zoom(&shrink_world, guard.sim_resources, &mut self.render_world);
            extract_mesh3d(&shrink_world, guard.sim_resources, &mut self.render_world);
            let _ = self.renderer.render_to_external(
                &self.render_world,
                guard.sim_resources,
                &tiny_external,
            );
        }

        // Pass 2: Empty world with no Camera3d triggers Mesh3dState::reset_inactive_frame,
        // releasing NativeState.targets completely (`None`).
        let _ = self.sim_resources.remove::<LookSettings>();
        let empty_world = World::new();
        {
            let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
            extract_look(&empty_world, guard.sim_resources, &mut self.render_world);
            extract_lighting(&empty_world, guard.sim_resources, &mut self.render_world);
            extract_sprites(&empty_world, guard.sim_resources, &mut self.render_world);
            extract_view_zoom(&empty_world, guard.sim_resources, &mut self.render_world);
            extract_mesh3d(&empty_world, guard.sim_resources, &mut self.render_world);
            let _ = self.renderer.render_to_external(
                &self.render_world,
                guard.sim_resources,
                &tiny_external,
            );
        }
        drop(tiny_external);
        drop(tiny_tex);
        let _ = self.renderer.gpu().device.poll(wgpu::PollType::Poll);
    }

    /// Evaluates [`RenderResolution3d::Native`] directly against an explicit `ExternalTarget`
    /// texture (used by GPU tests to verify oversized `native_target_too_large` refusal without
    /// clamping the external target first).
    pub fn render_minimal_external(
        &mut self,
        settings: &Renderer3dState,
        external: &ExternalTarget,
    ) -> Renderer3dRuntimeStatus {
        self.begin_frame();
        let clear = Color::from_rgba8(
            DARK_CLEAR_RGBA8[0],
            DARK_CLEAR_RGBA8[1],
            DARK_CLEAR_RGBA8[2],
            DARK_CLEAR_RGBA8[3],
        );
        let vp = viewport_config_for_target(external.size, clear);
        let scale_f32 = bounded_f32(settings.scale_factor, 0.25, 2.0, 1.0);
        let requested_msaa = if settings.msaa_samples == 4 { 4 } else { 1 };
        let resolution = match settings.resolution {
            Renderer3dResolution::PixelArt => RenderResolution3d::PixelArtSceneTarget,
            Renderer3dResolution::Native => RenderResolution3d::Native {
                scale_factor: scale_f32,
                msaa_samples: requested_msaa,
            },
        };
        let mut world = World::new();
        world.spawn((
            Camera3d {
                resolution,
                ..Camera3d::default()
            },
            Transform::from_xyz(0.0, 2.0, 6.0),
        ));

        self.sim_resources.insert(vp);
        self.sim_resources.insert(map_tonemap(settings.tonemap));
        let _ = self.sim_resources.remove::<SkyDomeSettings3d>();
        let _ = self.sim_resources.remove::<HeightFogSettings3d>();
        forget_game_resources(&mut self.sim_resources);
        let _ = self.sim_resources.remove::<DirectionalShadowSettings3d>();
        let _ = self.sim_resources.remove::<LookSettings>();

        let frame_stats = {
            let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
            extract_look(&world, guard.sim_resources, &mut self.render_world);
            extract_lighting(&world, guard.sim_resources, &mut self.render_world);
            extract_sprites(&world, guard.sim_resources, &mut self.render_world);
            extract_view_zoom(&world, guard.sim_resources, &mut self.render_world);
            extract_mesh3d(&world, guard.sim_resources, &mut self.render_world);
            self.renderer
                .render_to_external(&self.render_world, guard.sim_resources, external)
        };

        let mesh_stats = self.renderer.mesh3d_stats();
        let msaa4 = self.renderer.msaa4_support();
        let is_native = settings.resolution == Renderer3dResolution::Native;
        let fog_density = if mesh_stats.active_fog_density.is_finite() {
            mesh_stats.active_fog_density
        } else {
            0.0
        };
        Renderer3dRuntimeStatus {
            active: frame_stats.rendered,
            surface: Some("external"),
            backend: Some(self.backend_name),
            output_size_px: [external.size.x, external.size.y],
            logical_size_px: [frame_stats.logical_size.x, frame_stats.logical_size.y],
            native_size_px: [mesh_stats.native_size.x, mesh_stats.native_size.y],
            native_resampled: mesh_stats.native_resampled,
            requested_scale: if is_native { scale_f32 } else { 1.0 },
            requested_msaa_samples: if is_native { requested_msaa } else { 1 },
            effective_msaa_samples: if frame_stats.native_target_error.is_some() {
                0
            } else {
                mesh_stats.msaa_samples
            },
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            msaa_fallback: mesh_stats.msaa_fallback,
            native_target_error: frame_stats.native_target_error.map(|e| e.code),
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            drawn_submeshes: mesh_stats.drawn_submeshes,
            culled_submeshes: mesh_stats.culled_submeshes,
            draw_calls: frame_stats.draw_calls.saturating_add(mesh_stats.draw_calls),
            shadow_passes: mesh_stats.shadow_passes,
            shadow_atlas_bytes: mesh_stats.shadow_atlas_bytes,
            sky_drawn: mesh_stats.sky_drawn,
            active_fog_density: fog_density,
            bloom_active: false,
            bloom_levels: 0,
            grade_active: false,
            vignette_active: false,
        }
    }

    fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.saturating_add(1);
        for scene in self.retired_glb_scenes.drain(..) {
            unload_gltf_scene(&mut self.assets, &mut self.glb_override_cache, &scene);
        }
    }

    /// Lets go of the game's meshes and models once it no longer plays. Cheap when there are none.
    pub fn end_game(&mut self) {
        self.undrawable = None;
        if self.game_batch.take().is_some() {
            self.assets.pump(&mut self.sim_resources);
        }
    }

    /// Draws the game into the display target, first giving it `requested_output_px`. The first
    /// value says that the target was replaced, also when the frame was refused.
    ///
    /// The camera, lights and meshes are the map's own: no editor ground, boxes, or sun.
    pub fn render_game_to_display(
        &mut self,
        scene: GameScene3d<'_>,
        requested_output_px: [f64; 2],
    ) -> (bool, Result<Renderer3dRuntimeStatus, Refused3d>) {
        let [w, h] = requested_output_px;
        let resized = self.ensure_size(whole_px(w), whole_px(h));
        let external = ExternalTarget {
            view: self.target_view.clone(),
            size: UVec2::new(self.target_size[0], self.target_size[1]),
            format: Self::TARGET_FORMAT,
        };
        (resized, self.render_game(scene, &external, None))
    }

    /// Draws one frame of the game at `size` pixels and reads it back, leaving the display
    /// target as it was. `aim_at` turns the game's camera, where it stands, toward an entity.
    ///
    /// # Errors
    /// Why the game cannot be drawn.
    pub fn capture_game_rgba8(
        &mut self,
        scene: GameScene3d<'_>,
        size: [u32; 2],
        aim_at: Option<SceneEntityId>,
    ) -> Result<(RgbaImage, Renderer3dRuntimeStatus), Refused3d> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.capture_game(scene, size, aim_at)
        }))
        .unwrap_or_else(|panic| {
            self.renderer.drop_frame_passes();
            self.game_batch = None;
            std::panic::resume_unwind(panic)
        })
    }

    /// [`Self::capture_game_rgba8`] of a game that is not the one on display, whose meshes stay
    /// loaded. Nothing of this one does.
    ///
    /// # Errors
    /// Why the game cannot be drawn.
    pub fn capture_other_game_rgba8(
        &mut self,
        scene: GameScene3d<'_>,
        size: [u32; 2],
    ) -> Result<(RgbaImage, Renderer3dRuntimeStatus), Refused3d> {
        let shown = (self.game_batch.take(), self.undrawable.take());
        let drawn = self.capture_game_rgba8(scene, size, None);
        self.end_game();
        (self.game_batch, self.undrawable) = shown;
        drawn
    }

    fn capture_game(
        &mut self,
        scene: GameScene3d<'_>,
        size: [u32; 2],
        aim_at: Option<SceneEntityId>,
    ) -> Result<(RgbaImage, Renderer3dRuntimeStatus), Refused3d> {
        let [w, h] = size;
        let limit = self.max_texture_dimension_2d;
        if !(1..=limit).contains(&w) || !(1..=limit).contains(&h) {
            return Err(frame_refused(
                "capture_3d_size_exceeds_device",
                format!("1 to {limit} pixels a side"),
                format!("{w}x{h}"),
                "Ask for a smaller frame, or use a GPU with a higher texture limit.",
            ));
        }
        let texture = create_target_texture(
            &self.renderer.gpu().device,
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let external = ExternalTarget {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            size: UVec2::new(w, h),
            format: Self::TARGET_FORMAT,
        };
        let drawn = self
            .render_game(scene, &external, aim_at)
            .and_then(|status| {
                read_texture_rgba8(self.renderer.gpu(), &texture)
                    .map_err(|err| err.to_string())
                    .and_then(|pixels| RgbaImage::from_raw(w, h, pixels))
                    .map(|image| (image, status))
                    .map_err(|err| {
                        frame_refused("capture_3d_failed", "readable GPU pixels", err, RETRY_GPU)
                    })
            });
        drop(external);
        drop(texture);
        if size != self.target_size {
            self.release_transient_capture_targets();
        }
        drawn
    }

    /// [`Self::capture_game_rgba8`] as a PNG with its SHA-256.
    ///
    /// # Errors
    /// Why the game cannot be drawn.
    pub fn capture_game_png(
        &mut self,
        scene: GameScene3d<'_>,
        size: [u32; 2],
        aim_at: Option<SceneEntityId>,
    ) -> Result<Capture3dRaw, Refused3d> {
        let [w, h] = size;
        let (image, status) = self.capture_game_rgba8(scene, size, aim_at)?;
        let crop = [0, 0, w, h];
        let png = crop_and_encode_png(&image.rgba8, size, crop)
            .map_err(|err| frame_refused("capture_3d_failed", "a PNG image", err, RETRY_GPU))?;
        Ok(Capture3dRaw {
            sha256: sha256_hex(&png),
            png,
            size,
            crop,
            backend: self.backend_name.to_owned(),
            adapter: self.adapter_name.clone(),
            status,
        })
    }

    /// Brings the batch up to `scene`. Its models are decoded only when an entity, its parent or
    /// its model changed since the frame before.
    fn sync_game_batch(&mut self, scene: GameScene3d<'_>) -> Result<(), Refused3d> {
        let source = scene.world;
        let mut owners: Vec<(SceneEntityId, engine_core::Entity)> = source
            .query::<(engine_core::Entity, &SceneEntityId)>()
            .iter()
            .map(|(entity, id)| (*id, entity))
            .collect();
        owners.sort_unstable_by_key(|(id, _)| *id);
        let meshes: Vec<_> = owners
            .iter()
            .filter_map(|&(id, entity)| {
                let mesh = source.get::<&AuthoredMesh3d>(entity).ok()?;
                Some((id, entity, (*mesh).clone()))
            })
            .collect();
        let mut drawn = meshes.iter().peekable();
        let shapes: Vec<_> = owners
            .iter()
            .map(|&(id, entity)| GameShape {
                id,
                parent: source
                    .get::<&engine_ecs::Parent>(entity)
                    .ok()
                    .and_then(|p| source.get::<&SceneEntityId>(p.0).ok().map(|id| *id)),
                mesh: drawn
                    .next_if(|(owner, _, _)| *owner == id)
                    .map(|(_, _, m)| {
                        let glb = m.source == AuthoredMeshSource3d::Glb;
                        (m.source, glb.then(|| m.glb.clone()))
                    }),
            })
            .collect();
        if let Some(known) = &mut self.undrawable
            && known.shapes == shapes
            && same_models(&mut known.models, scene.models)
        {
            return Err(known.refused.clone());
        }
        let current = self.game_batch.as_mut().is_some_and(|batch| {
            batch.shapes == shapes && same_models(&mut batch.models, scene.models)
        });
        if !current {
            self.undrawable = None;
            self.game_batch = None;
            let batch = self.resolve_game_batch(scene, &owners, &meshes, shapes);
            // The batch before it, or half of a refused one, frees its assets now.
            self.assets.pump(&mut self.sim_resources);
            self.game_batch = Some(batch?);
        }
        let Some(batch) = self.game_batch.as_mut() else {
            return Ok(());
        };
        for &(id, entity) in &owners {
            copy_owner(source, entity, &mut batch.world, batch.entities[&id]);
        }
        let looks: BTreeMap<u64, _> = meshes.iter().map(|(id, _, m)| (id.0, m)).collect();
        for draw in batch.resolved.draws() {
            if let Some(look) = looks.get(&draw.key.scene_entity)
                && let Ok(mut mesh) = batch.world.get::<&mut engine_mesh::Mesh3d>(draw.entity)
            {
                mesh.tint = look.tint_color().unwrap_or(mesh.tint);
                mesh.cast_shadows = look.cast_shadows;
                mesh.receive_shadows = look.receive_shadows;
            }
        }
        engine_scene::propagate_scene_3d(&mut batch.world).map_err(|err| {
            frame_refused(
                "invalid_render_transform",
                "a finite place for every entity",
                err.to_string(),
                "Correct the entity's transform or its parents.",
            )
        })
    }

    fn resolve_game_batch(
        &mut self,
        scene: GameScene3d<'_>,
        owners: &[(SceneEntityId, engine_core::Entity)],
        meshes: &[(SceneEntityId, engine_core::Entity, AuthoredMesh3d)],
        shapes: Vec<GameShape>,
    ) -> Result<GameBatch3d, Refused3d> {
        let mut world = World::new();
        let mut entities = BTreeMap::new();
        for &(id, entity) in owners {
            let owner = world.spawn((
                id,
                engine_core::RenderOrderKey3d::root(id.0),
                engine_core::GlobalTransform::default(),
            ));
            copy_owner(scene.world, entity, &mut world, owner);
            entities.insert(id, owner);
        }
        for shape in &shapes {
            if let Some(&parent) = shape.parent.and_then(|id| entities.get(&id)) {
                let _ = world.insert_one(entities[&shape.id], engine_ecs::Parent(parent));
            }
        }
        let meshes: Vec<_> = meshes
            .iter()
            .map(|(id, _, mesh)| (*id, entities[id], mesh.clone()))
            .collect();
        let requests = engine_scene::mesh_requests_3d(&meshes, scene.models)?;
        let resolved = engine_mesh::resolve_meshes_3d(&mut world, &mut self.assets, &requests)
            .map_err(|err| Play3dRefusal::resolved(&err, &requests))?;
        for draw in resolved.draws() {
            if let Err(refused) = self.check_texture_sizes(&world, draw, &requests) {
                self.undrawable = Some(Undrawable3d {
                    shapes,
                    models: Arc::clone(scene.models),
                    refused: refused.clone(),
                });
                return Err(refused);
            }
        }
        Ok(GameBatch3d {
            shapes,
            models: Arc::clone(scene.models),
            world,
            entities,
            resolved,
        })
    }

    /// Names a texture this GPU cannot hold, which would otherwise only be missing.
    fn check_texture_sizes(
        &self,
        world: &World,
        draw: &engine_mesh::ResolvedDraw3d,
        requests: &[engine_mesh::MeshRequest3d<'_>],
    ) -> Result<(), Refused3d> {
        let (_, material) = draw
            .handles(world)
            .map_err(|err| Play3dRefusal::resolved(&err, requests))?;
        let limit = self.max_texture_dimension_2d;
        let Some(material) = self.assets.get(&material) else {
            return Ok(());
        };
        for image in material.texture_handles().into_iter().flatten() {
            let Some(image) = self.assets.get(image) else {
                continue;
            };
            if image.width.max(image.height) > limit {
                let id = draw.key.scene_entity;
                let asset = requests
                    .iter()
                    .find(|r| r.scene_entity == id)
                    .and_then(|r| match r.source {
                        engine_mesh::MeshSource3d::Glb { path, .. } => Some(path.to_owned()),
                        _ => None,
                    });
                return Err(Box::new(Play3dRefusal {
                    code: "texture_exceeds_device_limit",
                    path: format!("scene/entities/{id}/components/engine.mesh3d/glb"),
                    entity: Some(SceneEntityId(id)),
                    asset,
                    expected: format!("textures of at most {limit} pixels a side on this GPU"),
                    got: format!("{}x{}", image.width, image.height),
                    message: "A texture of this model is larger than this GPU allows.".to_owned(),
                    hint: "Shrink the texture and export the `.glb` again.",
                    cause: None,
                }));
            }
        }
        Ok(())
    }

    fn render_game(
        &mut self,
        scene: GameScene3d<'_>,
        external: &ExternalTarget,
        aim_at: Option<SceneEntityId>,
    ) -> Result<Renderer3dRuntimeStatus, Refused3d> {
        self.begin_frame();
        self.sync_game_batch(scene)?;
        let Some(batch) = self.game_batch.as_ref() else {
            return Err(frame_refused(
                "render_3d_failed",
                "a scene",
                "none",
                RETRY_GPU,
            ));
        };
        let camera = engine_scene::select_active_camera_3d(&batch.world)
            .ok_or_else(|| Box::new(Play3dRefusal::no_active_camera()))?;
        let aimed = aim_at
            .filter(|&id| id != camera.id)
            .map(|id| {
                let entity = batch.entities.get(&id).ok_or_else(|| {
                    frame_refused(
                        "unknown_entity",
                        "an entity of the running game",
                        id.0.to_string(),
                        "Read the entity IDs with debug_session inspect.",
                    )
                })?;
                Ok::<_, Refused3d>(
                    batch
                        .world
                        .get::<&engine_core::GlobalTransform>(*entity)
                        .map_or(Vec3::ZERO, |g| g.0.w_axis.truncate()),
                )
            })
            .transpose()?
            .and_then(|target| aim(camera.world_transform.position, target));

        let clear = match camera.camera.sky_mode {
            SkyMode3d::SolidColor(color) => color,
            SkyMode3d::Transparent => Color::TRANSPARENT,
            SkyMode3d::ProceduralAtmosphere => Color::BLACK,
        };
        self.sim_resources
            .insert(viewport_config_for_target(external.size, clear));
        engine_render::mesh3d::apply_authored_render_resources_3d(
            &mut self.sim_resources,
            &engine_scene::authored_3d_render_resources(&camera.camera),
        );
        if let Some(viewport) = self.sim_resources.get_mut::<ViewportConfig>() {
            viewport.clear_color = clear;
        }
        let _ = self
            .sim_resources
            .remove::<engine_render::mesh3d::Camera3dOverride>();
        if let Some(rotation) = aimed {
            self.sim_resources
                .insert(engine_render::mesh3d::Camera3dOverride {
                    camera: camera.camera.clone(),
                    transform: Transform {
                        position: camera.world_transform.position,
                        rotation,
                        scale: Vec3::ONE,
                    },
                });
        }

        let frame = {
            let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
            extract_look(&batch.world, guard.sim_resources, &mut self.render_world);
            extract_lighting(&batch.world, guard.sim_resources, &mut self.render_world);
            extract_sprites(&batch.world, guard.sim_resources, &mut self.render_world);
            extract_view_zoom(&batch.world, guard.sim_resources, &mut self.render_world);
            extract_mesh3d(&batch.world, guard.sim_resources, &mut self.render_world);
            self.renderer
                .render_to_external(&self.render_world, guard.sim_resources, external)
        };
        forget_game_resources(&mut self.sim_resources);

        let mesh = self.renderer.mesh3d_stats();
        if let Some(err) = frame.native_target_error {
            return Err(frame_refused(
                err.code,
                "a 3D target this GPU can hold",
                err.to_string(),
                "Lower the camera's render scale or make the window smaller.",
            ));
        }
        // An unplannable shadow still leaves a true picture without it.
        if let Some(code) = mesh
            .proof_error_code()
            .filter(|&code| code != "shadow_unplannable")
        {
            return Err(refused_frame(code, &mesh, &batch.shapes));
        }
        if !frame.rendered || !mesh.active {
            return Err(frame_refused(
                "render_3d_failed",
                "a drawn 3D frame",
                "the GPU drew nothing",
                RETRY_GPU,
            ));
        }
        let msaa4 = self.renderer.msaa4_support();
        let (requested_scale, requested_msaa_samples) = match camera.camera.resolution {
            RenderResolution3d::PixelArtSceneTarget => (1.0, 1),
            RenderResolution3d::Native {
                scale_factor,
                msaa_samples,
            } => (scale_factor, msaa_samples),
        };
        Ok(Renderer3dRuntimeStatus {
            active: true,
            surface: Some("game_3d"),
            backend: Some(self.backend_name),
            output_size_px: [external.size.x, external.size.y],
            logical_size_px: [frame.logical_size.x, frame.logical_size.y],
            native_size_px: [mesh.native_size.x, mesh.native_size.y],
            native_resampled: mesh.native_resampled,
            requested_scale,
            requested_msaa_samples,
            effective_msaa_samples: mesh.msaa_samples,
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            msaa_fallback: mesh.msaa_fallback,
            native_target_error: None,
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            drawn_submeshes: mesh.drawn_submeshes,
            culled_submeshes: mesh.culled_submeshes,
            draw_calls: frame.draw_calls.saturating_add(mesh.draw_calls),
            shadow_passes: mesh.shadow_passes,
            shadow_atlas_bytes: mesh.shadow_atlas_bytes,
            sky_drawn: mesh.sky_drawn,
            active_fog_density: Some(mesh.active_fog_density)
                .filter(|density| density.is_finite())
                .unwrap_or(0.0),
            ..Renderer3dRuntimeStatus::default()
        })
    }

    fn render_into_target(
        &mut self,
        inputs: &PreviewSceneInputs3d<'_>,
        external: &ExternalTarget,
        aspect: f64,
        surface_label: &'static str,
    ) -> Renderer3dRuntimeStatus {
        self.begin_frame();
        forget_game_resources(&mut self.sim_resources);
        let settings = inputs.settings;
        let clear = Color::from_rgba8(
            inputs.clear_rgba8[0],
            inputs.clear_rgba8[1],
            inputs.clear_rgba8[2],
            inputs.clear_rgba8[3],
        );
        let vp = viewport_config_for_target(external.size, clear);

        let mut world = World::new();

        // 1. Active 3D camera (`PixelArtSceneTarget` vs `Native { scale_factor, msaa_samples }`).
        let scale_f32 = bounded_f32(settings.scale_factor, 0.25, 2.0, 1.0);
        let requested_msaa = if settings.msaa_samples == 4 { 4 } else { 1 };
        let resolution = match settings.resolution {
            Renderer3dResolution::PixelArt => RenderResolution3d::PixelArtSceneTarget,
            Renderer3dResolution::Native => RenderResolution3d::Native {
                scale_factor: scale_f32,
                msaa_samples: requested_msaa,
            },
        };
        let drawn_h =
            ViewportLayout::compute_clamped(&vp, external.size, self.max_texture_dimension_2d)
                .dst_size
                .y;
        let drawn_h = match settings.resolution {
            Renderer3dResolution::PixelArt => drawn_h,
            // Only the part inside the texture.
            Renderer3dResolution::Native => drawn_h.min(external.size.y),
        };
        let fov_y = fitted_fov_y(
            inputs.lens.fov_y_rad.clamp(0.1, 2.8),
            aspect,
            external.size,
            drawn_h,
        );
        let cam_pose = inputs.lens.camera.pose();
        let cam_tf = Transform {
            position: Vec3::new(
                bounded_f32(cam_pose.position_m[0], -100_000.0, 100_000.0, 0.0),
                bounded_f32(cam_pose.position_m[1], -100_000.0, 100_000.0, 4.0),
                bounded_f32(cam_pose.position_m[2], -100_000.0, 100_000.0, 10.0),
            ),
            rotation: Quat::from_xyzw(
                bounded_f32(cam_pose.rotation_xyzw[0], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[1], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[2], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[3], -2.0, 2.0, 1.0),
            )
            .normalize(),
            scale: Vec3::ONE,
        };
        let near = bounded_f32(inputs.lens.near_m, 0.005, 100.0, 0.05);
        let far = bounded_f32(inputs.lens.far_m, f64::from(near) + 1.0, 100_000.0, 2_000.0);
        let cam3d = Camera3d {
            resolution,
            projection: Projection3d::Perspective {
                fov_y_radians: bounded_f32(fov_y, 0.02, 3.12, std::f32::consts::FRAC_PI_4),
                near,
                far,
            },
            sky_mode: SkyMode3d::SolidColor(clear),
            exposure: bounded_f32(settings.exposure, 0.0001, 64.0, 1.0),
            ..Camera3d::default()
        };
        world.spawn((cam3d, cam_tf));

        // Single local-light intensity scale passed exclusively via `LookSettings.lights.intensity`
        // (`lamp_scale` in `extract_mesh3d`), never multiplied a second time onto individual lights.
        let lamp_scale = if settings.local_lights {
            bounded_f32(settings.local_light_intensity, 0.0, 16.0, 1.0)
        } else {
            0.0
        };

        // 2. Scene / `.glb` geometry & authored lights.
        let mut has_authored_dir_light = false;
        let mut has_authored_local_light = false;
        match &inputs.target {
            PreviewTarget3d::GlbInspector { rel_path } => {
                self.populate_glb_preview_world(
                    &mut world,
                    inputs.project_root,
                    rel_path,
                    settings.shading,
                );
            }
            PreviewTarget3d::ViewportStage {
                doc,
                registry,
                prefabs,
                selected,
            } => {
                let (dir_found, local_found) = self.populate_scene_stage_world(
                    &mut world,
                    inputs.project_root,
                    doc,
                    registry,
                    prefabs,
                    selected,
                    settings.shading,
                    settings.shadows,
                    settings.local_lights && lamp_scale > 0.0,
                );
                has_authored_dir_light = dir_found;
                has_authored_local_light = local_found;
            }
        }

        // 3. Diurnal sun/moon + SkyLight + optional local fill light when none authored.
        let focus_m = inputs.lens.camera.focus_m;
        let sky_light = spawn_diurnal_lights(
            &mut world,
            settings,
            Vec3::new(
                bounded_f32(focus_m[0], -100_000.0, 100_000.0, 0.0),
                bounded_f32(focus_m[1], -100_000.0, 100_000.0, 0.0),
                bounded_f32(focus_m[2], -100_000.0, 100_000.0, 0.0),
            ),
            !has_authored_dir_light,
            !has_authored_local_light,
            lamp_scale,
        );

        // 4. Simulation & M4/M6/M7 resources on persistent `self.sim_resources`.
        self.sim_resources.insert(vp);
        self.sim_resources.insert(map_tonemap(settings.tonemap));
        self.sim_resources.insert(sky_light);

        let clock = WorldClock::new(WorldTime::from_hour(
            0,
            settings.time_of_day_hours.clamp(0.0, 24.0),
        ));
        let mut weather = WeatherState::CLEAR;
        weather.fog_density = bounded_f32(settings.fog_density, 0.0, 1.0, 0.0);
        weather.cloud_cover = bounded_f32(settings.cloud_cover, 0.0, 1.0, 0.0);
        self.sim_resources
            .insert(Environment::new(clock.snapshot(), weather));

        if settings.shadows {
            let cascades = if settings.shadow_cascades == 1 {
                ShadowCascadeCount3d::One
            } else {
                ShadowCascadeCount3d::Two
            };
            self.sim_resources.insert(DirectionalShadowSettings3d {
                enabled: true,
                config: DirectionalShadowConfig3d {
                    cascades,
                    cascade_resolution: settings.shadow_resolution.clamp(256, 2048),
                    max_distance: bounded_f32(settings.shadow_max_distance_m, 1.0, 10_000.0, 48.0),
                    pcf_3x3: settings.shadow_pcf_3x3,
                    ..DirectionalShadowConfig3d::default()
                },
            });
        } else {
            self.sim_resources
                .insert(DirectionalShadowSettings3d::disabled());
        }

        if settings.sky_dome {
            self.sim_resources.insert(
                SkyDomeSettings3d::default()
                    .with_sun_disc_intensity(bounded_f32(
                        settings.sky_sun_disc_intensity,
                        0.0,
                        64.0,
                        3.2,
                    ))
                    .with_star_intensity(bounded_f32(settings.sky_star_intensity, 0.0, 16.0, 0.85)),
            );
        } else {
            let _ = self.sim_resources.remove::<SkyDomeSettings3d>();
        }

        if settings.height_fog {
            self.sim_resources.insert(HeightFogSettings3d {
                enabled: true,
                max_extinction: bounded_f32(settings.fog_max_extinction, 0.0, 10.0, 0.045),
                height_falloff_per_m: bounded_f32(
                    settings.fog_height_falloff_per_m,
                    0.0,
                    50.0,
                    0.18,
                ),
                start_distance_m: bounded_f32(settings.fog_start_distance_m, 0.0, 10_000.0, 1.5),
                max_opacity: bounded_f32(settings.fog_max_opacity, 0.0, 1.0, 0.95),
                ..HeightFogSettings3d::default()
            });
        } else {
            let _ = self.sim_resources.remove::<HeightFogSettings3d>();
        }

        let look = LookSettings {
            quality: map_quality(settings.quality),
            gl_quality_cap: map_quality(settings.gl_quality_cap),
            lights: LightSettings {
                enabled: settings.local_lights,
                intensity: lamp_scale,
            },
            bloom: BloomSettings {
                enabled: settings.bloom,
                threshold: bounded_f32(settings.bloom_threshold, 0.0, 4.0, 0.86),
                intensity: bounded_f32(settings.bloom_intensity, 0.0, 8.0, 0.35),
                ..BloomSettings::default()
            },
            grade: GradeSettings {
                enabled: settings.grade,
                lut: Some(self.lut_handle.clone()),
                strength: bounded_f32(settings.grade_strength, 0.0, 1.0, 1.0),
                ..GradeSettings::default()
            },
            vignette: VignetteSettings {
                enabled: settings.vignette,
                edge_opacity: bounded_f32(settings.vignette_opacity, 0.0, 1.0, 0.35),
                ..VignetteSettings::default()
            },
            ..LookSettings::default()
        };
        self.sim_resources.insert(look);

        // Lend `self.assets` via an RAII Drop guard so even an unwinding GPU panic restores the
        // live `AssetServer` and drains queued asset event buffers cleanly.
        let frame_stats = {
            let guard = LentAssetServerGuard::lend(&mut self.assets, &mut self.sim_resources);
            extract_look(&world, guard.sim_resources, &mut self.render_world);
            extract_lighting(&world, guard.sim_resources, &mut self.render_world);
            extract_sprites(&world, guard.sim_resources, &mut self.render_world);
            extract_view_zoom(&world, guard.sim_resources, &mut self.render_world);
            extract_mesh3d(&world, guard.sim_resources, &mut self.render_world);
            self.renderer
                .render_to_external(&self.render_world, guard.sim_resources, external)
        };

        let mesh_stats = self.renderer.mesh3d_stats();
        let look_stats = self.renderer.look_stats();
        let msaa4 = self.renderer.msaa4_support();
        let is_native = settings.resolution == Renderer3dResolution::Native;
        let effective_msaa = if frame_stats.native_target_error.is_some() {
            0
        } else if is_native {
            mesh_stats.msaa_samples.max(1)
        } else {
            1
        };
        let fog_density = if mesh_stats.active_fog_density.is_finite() {
            mesh_stats.active_fog_density
        } else {
            0.0
        };

        Renderer3dRuntimeStatus {
            active: frame_stats.rendered,
            surface: Some(surface_label),
            backend: Some(self.backend_name),
            output_size_px: [frame_stats.output_size.x, frame_stats.output_size.y],
            logical_size_px: [frame_stats.logical_size.x, frame_stats.logical_size.y],
            native_size_px: [mesh_stats.native_size.x, mesh_stats.native_size.y],
            native_resampled: mesh_stats.native_resampled,
            requested_scale: if is_native { scale_f32 } else { 1.0 },
            requested_msaa_samples: if is_native { requested_msaa } else { 1 },
            effective_msaa_samples: effective_msaa,
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            msaa_fallback: mesh_stats.msaa_fallback,
            native_target_error: frame_stats.native_target_error.map(|e| e.code),
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            drawn_submeshes: mesh_stats.drawn_submeshes,
            culled_submeshes: mesh_stats.culled_submeshes,
            draw_calls: frame_stats.draw_calls.saturating_add(mesh_stats.draw_calls),
            shadow_passes: mesh_stats.shadow_passes,
            shadow_atlas_bytes: mesh_stats.shadow_atlas_bytes,
            sky_drawn: mesh_stats.sky_drawn,
            active_fog_density: fog_density,
            bloom_active: look_stats.bloom_levels > 0,
            bloom_levels: look_stats.bloom_levels,
            grade_active: look_stats.graded,
            vignette_active: look_stats.post_target_used && look_stats.active.vignette,
        }
    }

    fn cached_material(
        &mut self,
        rgba8: [u8; 4],
        metallic_pct: u8,
        roughness_pct: u8,
        shading: Renderer3dShading,
        emissive: bool,
    ) -> Handle<StandardMaterial3d> {
        let banded = shading == Renderer3dShading::StylizedBanded;
        let key = MaterialCacheKey {
            rgba8,
            metallic_pct,
            roughness_pct,
            banded,
            emissive,
        };
        if let Some(existing) = self.material_cache.get(&key) {
            return existing.clone();
        }
        let base_color = Color::from_rgba8(rgba8[0], rgba8[1], rgba8[2], rgba8[3]);
        let mut mat = make_surface_material(
            base_color,
            f32::from(metallic_pct) / 100.0,
            f32::from(roughness_pct) / 100.0,
            shading,
        );
        if emissive {
            mat.emissive = Color::from_rgba8(255, 220, 150, 255);
            mat.emissive_intensity = 2.4;
        }
        let handle = self.assets.insert(mat);
        self.material_cache.insert(key, handle.clone());
        handle
    }

    fn populate_glb_preview_world(
        &mut self,
        world: &mut World,
        project_root: &Path,
        rel_path: &str,
        shading_override: Renderer3dShading,
    ) {
        let Some((scene, min_y)) = self.load_or_get_cached_glb(project_root, rel_path) else {
            return;
        };
        let spawned = spawn_gltf_scene(world, &scene, Transform::default());
        apply_shading_override_to_spawned(
            world,
            &mut self.assets,
            &mut self.glb_override_cache,
            &spawned.mesh_entities,
            shading_override,
            Color::WHITE,
            true,
            true,
        );

        // Reference shadow-receiving ground plinth beneath the `.glb` asset's lowest point.
        let floor_mat = self.cached_material([62, 70, 78, 255], 5, 88, shading_override, false);
        let mut floor_mesh = Mesh3d::single(self.plane_mesh.clone(), floor_mat);
        floor_mesh.cast_shadows = false;
        floor_mesh.receive_shadows = true;
        world.spawn((
            Transform {
                position: Vec3::new(0.0, min_y - 0.02, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(24.0, 1.0, 24.0),
            },
            floor_mesh,
        ));
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_scene_stage_world(
        &mut self,
        world: &mut World,
        project_root: &Path,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        selected: &[SceneEntityId],
        shading_override: Renderer3dShading,
        shadows_enabled: bool,
        local_lights_active: bool,
    ) -> (bool, bool) {
        let space = document_space(doc);
        // What an object's prefab holds counts too: a placed object stores only its changes.
        let objects = resolved_objects_3d(doc, registry, prefabs);
        // Studio draws its grid at `ground_m`. The ground lies just under it, so a flat face that
        // stands on it does not flicker.
        let ground_m = reference_ground_m(space, &objects);
        let ground_y = bounded_f32(ground_m - 0.01, -101_000.0, 0.0, -0.01);
        let ground_side = bounded_f32(GROUND_3D_HALF_M * 2.0, 1.0, 1_000.0, 40.0);

        // Shadow-receiving ground plane so directional shadows, local lights, and height fog
        // have an immediate, tangible reference surface in Studio's 3D Viewport Stage.
        let ground_mat = self.cached_material([58, 68, 64, 255], 4, 90, shading_override, false);
        let mut ground = Mesh3d::single(self.plane_mesh.clone(), ground_mat);
        ground.cast_shadows = false;
        ground.receive_shadows = true;
        world.spawn((
            Transform {
                position: Vec3::new(0.0, ground_y, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(ground_side, 1.0, ground_side),
            },
            ground,
        ));

        // A 3D map shows its own objects and lights. The beacon, the reference cube and the fill
        // light below are for 2D maps, which hold nothing 3D to look at.
        let authored_3d = space == Space::ThreeD;

        // Subtle HDR emissive calibration beacon near the origin so M7 bloom has an explicit
        // >1.0 HDR highlight even on matte scenes.
        if !authored_3d {
            let beacon_mat =
                self.cached_material([245, 210, 145, 255], 20, 35, shading_override, true);
            world.spawn((
                Transform {
                    position: Vec3::new(0.0, ground_y + 0.15, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::splat(0.28),
                },
                Mesh3d::single(self.sphere_mesh.clone(), beacon_mat),
            ));
        }

        let mut saw_dir_light = false;
        let mut saw_local_light = authored_3d;
        let ppm = PixelsPerMeter::DEFAULT;

        for (components, t) in &objects {
            let id = t.entity;
            // Centered directly on `t.position_m` in both 2D and 3D documents so shaded proxy boxes
            // and authored meshes match Studio's wireframe outlines, gizmo pivots, and ray picking 1:1.
            let pos = Vec3::new(
                bounded_f32(t.position_m.x, -100_000.0, 100_000.0, 0.0),
                bounded_f32(t.position_m.y, -100_000.0, 100_000.0, 0.0),
                bounded_f32(t.position_m.z, -100_000.0, 100_000.0, 0.0),
            );
            let rot = Quat::from_xyzw(
                bounded_f32(t.rotation_xyzw[0], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[1], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[2], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[3], -2.0, 2.0, 1.0),
            )
            .normalize();
            let authored_scale = Vec3::new(
                signed_scale_f32(t.scale.x),
                signed_scale_f32(t.scale.y),
                signed_scale_f32(t.scale.z),
            );
            let proxy_scale = Vec3::new(
                bounded_f32(t.scale.x.abs(), 0.15, 500.0, 1.0),
                bounded_f32(t.scale.y.abs(), 0.15, 500.0, 1.0),
                bounded_f32(t.scale.z.abs(), 0.15, 500.0, 1.0),
            );

            // Spawn authored `engine.light3d` if present on this entity.
            if let Some(raw_light) = components.get(engine_scene::scene3d::LIGHT)
                && let Ok(authored) = serde_json::from_value::<AuthoredLight3d>(raw_light.clone())
                && let Ok(light3d) = Light3d::from_authored(authored)
            {
                let world_dir = (rot * light3d.local_direction()).normalize_or_zero();
                let lin = light3d.linear_rgb();
                match light3d.kind() {
                    LightKind3d::Directional if world_dir.length_squared() > 0.25 => {
                        world.spawn((DirectionalLight {
                            direction: world_space::yup_to_xyh(world_dir),
                            color: lin,
                            intensity: light3d.intensity(),
                            shadows: shadows_enabled && light3d.casts_shadows(),
                        },));
                        saw_dir_light = true;
                    }
                    LightKind3d::Point if local_lights_active => {
                        let (tf_2d, height) = yup_meters_to_ground_light(pos, ppm);
                        let srgb = Color::rgb(
                            engine_mesh::linear_channel_to_srgb(lin.x),
                            engine_mesh::linear_channel_to_srgb(lin.y),
                            engine_mesh::linear_channel_to_srgb(lin.z),
                        );
                        world.spawn((
                            tf_2d,
                            height,
                            PointLight2d::new(srgb, light3d.radius_m() * ppm.as_f32())
                                .with_intensity(light3d.intensity()),
                        ));
                        saw_local_light = true;
                    }
                    LightKind3d::Spot
                        if local_lights_active && world_dir.length_squared() > 0.25 =>
                    {
                        let (tf_2d, height) = yup_meters_to_ground_light(pos, ppm);
                        let srgb = Color::rgb(
                            engine_mesh::linear_channel_to_srgb(lin.x),
                            engine_mesh::linear_channel_to_srgb(lin.y),
                            engine_mesh::linear_channel_to_srgb(lin.z),
                        );
                        let inner_deg = bounded_f32(light3d.authored().inner_deg, 0.0, 180.0, 15.0);
                        let outer_deg =
                            bounded_f32(light3d.authored().outer_deg, 0.01, 180.0, 30.0);
                        world.spawn((
                            tf_2d,
                            height,
                            SpotLight::new(
                                srgb,
                                light3d.radius_m() * ppm.as_f32(),
                                world_space::yup_to_xyh(world_dir),
                            )
                            .with_intensity(light3d.intensity())
                            .with_cone(inner_deg, outer_deg),
                        ));
                        saw_local_light = true;
                    }
                    _ => {}
                }
            }

            // Spawn authored `engine.mesh3d` or a clean 3D proxy mesh for the entity.
            let is_selected = selected.contains(&id);
            let default_rgba8 = if is_selected {
                [102, 198, 184, 255]
            } else {
                entity_palette_rgba8(id.0)
            };

            if let Some(raw_mesh) = components.get(engine_scene::scene3d::MESH)
                && let Ok(authored_mesh) =
                    serde_json::from_value::<AuthoredMesh3d>(raw_mesh.clone())
                && authored_mesh.validate().is_ok()
            {
                let tint = Color::rgba(
                    bounded_f32(authored_mesh.tint[0], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[1], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[2], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[3], 0.0, 1.0, 1.0),
                );
                match authored_mesh.source {
                    AuthoredMeshSource3d::Glb => {
                        if let Some((glb_scene, _)) =
                            self.load_or_get_cached_glb(project_root, &authored_mesh.glb)
                        {
                            let spawned = spawn_gltf_scene(
                                world,
                                &glb_scene,
                                Transform {
                                    position: pos,
                                    rotation: rot,
                                    scale: authored_scale,
                                },
                            );
                            apply_shading_override_to_spawned(
                                world,
                                &mut self.assets,
                                &mut self.glb_override_cache,
                                &spawned.mesh_entities,
                                shading_override,
                                tint,
                                authored_mesh.cast_shadows,
                                authored_mesh.receive_shadows,
                            );
                            continue;
                        }
                    }
                    source => {
                        let mesh_h = match source {
                            AuthoredMeshSource3d::Box | AuthoredMeshSource3d::Glb => {
                                self.box_mesh.clone()
                            }
                            AuthoredMeshSource3d::Plane => self.plane_mesh.clone(),
                            AuthoredMeshSource3d::Sphere => self.sphere_mesh.clone(),
                        };
                        // Only the tint is authored, so in a 3D map nothing else colours the shape.
                        let base = if authored_3d { [255; 4] } else { default_rgba8 };
                        let mat_h = self.cached_material(base, 12, 52, shading_override, false);
                        let mut m = Mesh3d::single(mesh_h, mat_h);
                        m.tint = tint;
                        m.cast_shadows = authored_mesh.cast_shadows;
                        m.receive_shadows = authored_mesh.receive_shadows;
                        world.spawn((
                            Transform {
                                position: pos,
                                rotation: rot,
                                scale: authored_scale,
                            },
                            m,
                        ));
                        continue;
                    }
                }
            }

            let mat_h = self.cached_material(default_rgba8, 15, 48, shading_override, false);
            let mut marker = Mesh3d::single(self.box_mesh.clone(), mat_h);
            // In a 3D map this box only marks a light, a camera or an empty object, so it must not
            // shade the real ones: a light's own marker stands in its light.
            marker.cast_shadows = !authored_3d;
            marker.receive_shadows = !authored_3d;
            world.spawn((
                Transform {
                    position: pos,
                    rotation: rot,
                    scale: proxy_scale,
                },
                marker,
            ));
        }

        // If the scene has zero entities at all, spawn one centered 1 m reference cube so
        // creators adjusting M7 renderer controls on an empty canvas still see live shading/shadows.
        if doc.entities.is_empty() && !authored_3d {
            let mat_h = self.cached_material([186, 152, 112, 255], 18, 42, shading_override, false);
            world.spawn((
                Transform::from_xyz(0.0, 0.5, 0.0),
                Mesh3d::single(self.box_mesh.clone(), mat_h),
            ));
        }

        (saw_dir_light, saw_local_light)
    }

    fn retire_cached_glb(&mut self, old: CachedGlbScene) {
        if old.last_used_frame < self.frame_index {
            unload_gltf_scene(&mut self.assets, &mut self.glb_override_cache, &old.scene);
        } else {
            self.retired_glb_scenes.push(old.scene);
        }
    }

    fn load_or_get_cached_glb(
        &mut self,
        project_root: &Path,
        rel_path: &str,
    ) -> Option<(GltfSceneAsset, f32)> {
        let trimmed = rel_path.trim();
        let evict_stale = |this: &mut Self| {
            if let Some(old) = this.glb_cache.remove(trimmed) {
                this.retire_cached_glb(old);
            }
        };
        if !trimmed.to_ascii_lowercase().ends_with(".glb") {
            return None;
        }
        let Ok(full_path) = confined_join(project_root, trimmed) else {
            evict_stale(self);
            return None;
        };
        let Ok(meta) = fs::symlink_metadata(&full_path) else {
            evict_stale(self);
            return None;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            evict_stale(self);
            return None;
        }
        if check_glb_file_bytes(meta.len()).is_err() {
            evict_stale(self);
            return None;
        }
        let stamp = GlbStamp::from_meta(full_path.clone(), &meta);
        if let Some(cached) = self.glb_cache.get_mut(trimmed)
            && cached.stamp == stamp
        {
            cached.last_used_frame = self.frame_index;
            return Some((cached.scene.clone(), cached.min_y));
        }
        // Evict stale `.glb` handles immediately before loading the updated file so CPU and GPU
        // assets are freed even if the new file fails validation.
        evict_stale(self);

        let file = fs::File::open(&full_path).ok()?;
        let open_meta = file.metadata().ok()?;
        if !open_meta.is_file() || !engine_scene::document::same_file(&meta, &open_meta) {
            return None;
        }
        check_glb_file_bytes(open_meta.len()).ok()?;
        let cap_plus_one = MAX_GLB_FILE_BYTES.saturating_add(1);
        let initial_cap = usize::try_from(open_meta.len().min(MAX_GLB_FILE_BYTES)).unwrap_or(0);
        let mut bytes = Vec::with_capacity(initial_cap);
        file.take(cap_plus_one).read_to_end(&mut bytes).ok()?;
        check_glb_file_bytes(u64::try_from(bytes.len()).unwrap_or(u64::MAX)).ok()?;

        let (_, report) = inspect_authored_glb_with_document(&bytes).ok()?;
        let min_y = report.scene_bounds.as_ref().map_or(0.0, |b| b.min_m[1]);
        let scene = load_glb_from_bytes(&bytes, &mut self.assets).ok()?;

        if self.glb_cache.len() >= 16 {
            let lru_key = self
                .glb_cache
                .iter()
                .filter(|(_, entry)| entry.last_used_frame < self.frame_index)
                .min_by_key(|(_, entry)| entry.last_used_frame)
                .map(|(k, _)| k.clone());
            if let Some(key) = lru_key
                && let Some(old) = self.glb_cache.remove(&key)
            {
                self.retire_cached_glb(old);
            }
        }
        self.glb_cache.insert(
            trimmed.to_owned(),
            CachedGlbScene {
                stamp,
                scene: scene.clone(),
                min_y,
                last_used_frame: self.frame_index,
            },
        );
        Some((scene, min_y))
    }
}

/// Takes a game frame's own resources out of the set the editor's frames share, so that the next
/// of those is not drawn by the game's rules.
fn forget_game_resources(resources: &mut Resources) {
    let _ = resources.remove::<engine_core::RenderOrderContract3d>();
    let _ = resources.remove::<engine_render::mesh3d::Camera3dOverride>();
}

/// Copies what an entity of the game may change from one frame to the next.
fn copy_owner(
    source: &World,
    from: engine_core::Entity,
    batch: &mut World,
    to: engine_core::Entity,
) {
    fn one<T: Clone + Send + Sync + 'static>(
        source: &World,
        from: engine_core::Entity,
        batch: &mut World,
        to: engine_core::Entity,
    ) {
        let value = source.get::<&T>(from).ok().map(|value| (*value).clone());
        match value {
            Some(value) => drop(batch.insert_one(to, value)),
            None => drop(batch.remove_one::<T>(to)),
        }
    }
    let place = source
        .get::<&Transform>(from)
        .map_or(Transform::IDENTITY, |t| *t);
    let previous = source
        .get::<&engine_core::PreviousTransform>(from)
        .map_or(engine_core::PreviousTransform(place), |t| *t);
    let _ = batch.insert(to, (place, previous));
    one::<engine_core::Visibility>(source, from, batch, to);
    one::<Camera3d>(source, from, batch, to);
    one::<Light3d>(source, from, batch, to);
}

/// The rotation that looks from `eye` at `target`, unless they are in one place.
fn aim(eye: Vec3, target: Vec3) -> Option<Quat> {
    let back = (eye - target).try_normalize()?;
    let up = if back.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = up.cross(back).normalize();
    let axes = glam::Mat3::from_cols(right, back.cross(right), back);
    Some(Quat::from_mat3(&axes).normalize())
}

/// The renderer's own refusal `code` of a frame, naming the entity it is about when it knows.
fn refused_frame(
    code: &'static str,
    mesh: &engine_render::mesh3d::Mesh3dFrameStats,
    shapes: &[GameShape],
) -> Refused3d {
    if let Some(err) = mesh.input_error.filter(|err| err.code == code) {
        let id = SceneEntityId(err.key.scene_entity);
        return Box::new(Play3dRefusal {
            code,
            path: format!("scene/entities/{}/components/engine.mesh3d", id.0),
            entity: Some(id),
            asset: shapes
                .iter()
                .find(|shape| shape.id == id)
                .and_then(|shape| shape.mesh.as_ref()?.1.clone()),
            expected: err.expected.to_owned(),
            got: "an input this GPU could not use".to_owned(),
            message: "The 3D game frame was not drawn: one of its meshes is not ready.".to_owned(),
            hint: err.fix,
            cause: None,
        });
    }
    let report = &mesh.report;
    let (expected, got, hint) = match code {
        "no_active_camera" => return Box::new(Play3dRefusal::no_active_camera()),
        "mesh3d_limit_exceeded" => (
            "a scene within the renderer's limits",
            mesh.limit_error
                .map_or_else(String::new, |err| err.to_string()),
            "Draw fewer or simpler meshes at once.",
        ),
        "invalid_render_transform" => (
            "meshes, lights and cameras with a finite place and no zero scale",
            format!("{} that have not", report.invalid_transforms),
            "Give each entity, and each node of its model, a scale other than zero.",
        ),
        "invalid_render_light" => (
            "lights with finite, usable values",
            format!("{} that have not", report.invalid_lights),
            "Correct the values of engine.light3d.",
        ),
        _ => (
            "one stable place in the draw order for each mesh",
            report
                .first_error
                .map_or_else(|| code.to_owned(), |err| err.to_string()),
            "Reload the map. If it happens again, report it as a bug with the map.",
        ),
    };
    frame_refused(code, expected, got, hint)
}

/// Validates and inspects a confined project-relative `.glb` path before a `glb` 3D capture,
/// returning the exact [`GlbInspectFailure`] codes used by `glb_inspect` and Studio's Inspector.
pub fn validate_project_glb_for_capture(
    project_root: &Path,
    rel_path: &str,
) -> Result<GlbInspectionReport, GlbInspectFailure> {
    let full_path = confined_join(project_root, rel_path).map_err(|reason| GlbInspectFailure {
        code: "path_outside_project",
        message: format!("Project files stay inside the project: {reason}.").into_boxed_str(),
        path: rel_path.into(),
        expected: "a project-relative .glb path inside the project folder".into(),
        got: rel_path.into(),
        hint: "Use a project-relative path without `..`, an absolute root or a link out of the project.",
    })?;
    if !rel_path.to_ascii_lowercase().ends_with(".glb") {
        return Err(GlbInspectFailure {
            code: "not_a_glb_file",
            message: format!("`{rel_path}` does not have a `.glb` extension.").into_boxed_str(),
            path: rel_path.into(),
            expected: "a binary glTF 2.0 path ending in `.glb`".into(),
            got: rel_path.into(),
            hint: "Pass a binary glTF 2.0 `.glb` asset path inside the project.",
        });
    }
    let meta = fs::symlink_metadata(&full_path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            GlbInspectFailure {
                code: "glb_not_found",
                message: format!("No `.glb` file exists at `{rel_path}`.").into_boxed_str(),
                path: rel_path.into(),
                expected: "an existing regular `.glb` file inside the project".into(),
                got: "missing".into(),
                hint: "Check `project_files` for available `.glb` models in the project.",
            }
        } else {
            GlbInspectFailure {
                code: "glb_unreadable",
                message: format!("Could not read metadata for `{rel_path}`: {e}.").into_boxed_str(),
                path: rel_path.into(),
                expected: "a readable regular `.glb` file".into(),
                got: e.to_string().into_boxed_str(),
                hint: "Verify file permissions and retry.",
            }
        }
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!("`{rel_path}` is not a regular file.").into_boxed_str(),
            path: rel_path.into(),
            expected: "a regular `.glb` file (no symlinks or directories)".into(),
            got: if meta.file_type().is_symlink() {
                "symlink"
            } else {
                "non-regular file"
            }
            .into(),
            hint: "Copy the `.glb` asset directly into the project directory.",
        });
    }
    check_glb_file_bytes(meta.len()).map_err(|_| GlbInspectFailure {
        code: "glb_file_too_large",
        message: format!(
            "`{rel_path}` ({} bytes) exceeds the {MAX_GLB_FILE_BYTES}-byte `.glb` cap.",
            meta.len()
        )
        .into_boxed_str(),
        path: rel_path.into(),
        expected: format!("at most {MAX_GLB_FILE_BYTES} bytes").into_boxed_str(),
        got: meta.len().to_string().into_boxed_str(),
        hint: "Reduce texture or mesh payload size so the `.glb` fits within 160 MiB.",
    })?;
    let file = fs::File::open(&full_path).map_err(|e| GlbInspectFailure {
        code: "glb_unreadable",
        message: format!("Could not open `{rel_path}`: {e}.").into_boxed_str(),
        path: rel_path.into(),
        expected: "a readable regular `.glb` file".into(),
        got: e.to_string().into_boxed_str(),
        hint: "Verify file permissions and retry.",
    })?;
    let open_meta = file.metadata().map_err(|e| GlbInspectFailure {
        code: "glb_unreadable",
        message: format!("Could not stat opened `{rel_path}`: {e}.").into_boxed_str(),
        path: rel_path.into(),
        expected: "a readable regular `.glb` file".into(),
        got: e.to_string().into_boxed_str(),
        hint: "Verify file permissions and retry.",
    })?;
    if !open_meta.is_file() || !engine_scene::document::same_file(&meta, &open_meta) {
        return Err(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!("`{rel_path}` changed identity while opening.").into_boxed_str(),
            path: rel_path.into(),
            expected: "a stable regular `.glb` file".into(),
            got: "changed file identity".into(),
            hint: "Wait for external writes to finish and retry.",
        });
    }
    check_glb_file_bytes(open_meta.len()).map_err(|_| GlbInspectFailure {
        code: "glb_file_too_large",
        message: format!(
            "`{rel_path}` ({} bytes) exceeds the {MAX_GLB_FILE_BYTES}-byte `.glb` cap.",
            open_meta.len()
        )
        .into_boxed_str(),
        path: rel_path.into(),
        expected: format!("at most {MAX_GLB_FILE_BYTES} bytes").into_boxed_str(),
        got: open_meta.len().to_string().into_boxed_str(),
        hint: "Reduce texture or mesh payload size so the `.glb` fits within 160 MiB.",
    })?;
    let cap_plus_one = MAX_GLB_FILE_BYTES.saturating_add(1);
    let initial_cap = usize::try_from(open_meta.len().min(MAX_GLB_FILE_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|e| GlbInspectFailure {
            code: "glb_unreadable",
            message: format!("Could not read `{rel_path}`: {e}.").into_boxed_str(),
            path: rel_path.into(),
            expected: "readable `.glb` bytes".into(),
            got: e.to_string().into_boxed_str(),
            hint: "Verify disk health and retry.",
        })?;
    let actual_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    check_glb_file_bytes(actual_len).map_err(|_| GlbInspectFailure {
        code: "glb_file_too_large",
        message: format!("`{rel_path}` grew past {MAX_GLB_FILE_BYTES} bytes while reading.")
            .into_boxed_str(),
        path: rel_path.into(),
        expected: format!("at most {MAX_GLB_FILE_BYTES} bytes").into_boxed_str(),
        got: actual_len.to_string().into_boxed_str(),
        hint: "Wait for external writes to finish or shrink the `.glb` below 160 MiB.",
    })?;
    let (_, report) = inspect_authored_glb_with_document(&bytes)?;
    Ok(report)
}

/// Computes the deterministic default orbit [`Camera3dState`] framing `report`, matching Patina
/// Studio's `.glb` Model Inspector (`fit_rig_to_report`).
#[must_use]
pub fn frame_camera_for_glb(report: &GlbInspectionReport) -> Camera3dState {
    let base = Camera3dState::default();
    let Some(b) = &report.scene_bounds else {
        return base;
    };
    let c = b.center_m;
    let half = DVec3::new(
        f64::from(b.size_m[0]) * 0.5,
        f64::from(b.size_m[1]) * 0.5,
        f64::from(b.size_m[2]) * 0.5,
    );
    let r = half.length().max(0.4);
    base.framed_sphere([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])], r)
}

/// Applies an ephemeral [`Camera3dPatch`] for `viewport {"capture_3d": {"camera_3d": ...}}`
/// without mutating view history, returning structured `invalid_camera_3d` JSON refusals at
/// `capture_3d.camera_3d.<field>`.
pub fn apply_ephemeral_camera_3d_patch(
    current: Camera3dState,
    patch: Camera3dPatch,
    frame_target: Option<Camera3dFrameTarget>,
) -> Result<Camera3dState, serde_json::Value> {
    use serde_json::json;
    let clean_zero = |v: f64| if v == 0.0 { 0.0 } else { v };
    let err = |field: &str, expected: String, got: String, hint: &str| {
        json!({
            "code": "invalid_camera_3d",
            "path": format!("capture_3d.camera_3d.{field}"),
            "mutated": false,
            "message": format!("Invalid 3D capture camera field `{field}`: expected {expected}, got {got}."),
            "expected": expected,
            "got": got,
            "hint": hint,
        })
    };
    if patch.is_empty() {
        return Err(json!({
            "code": "invalid_camera_3d",
            "path": "capture_3d.camera_3d",
            "mutated": false,
            "message": "capture_3d.camera_3d must specify at least one camera field or be omitted.",
            "expected": "at least one of focus_m, yaw_rad, pitch_rad, distance_m or frame_selection",
            "got": "{}",
            "hint": "Omit camera_3d to capture from the active 3D camera, or pass at least one camera override field.",
        }));
    }
    let mut next = current;
    if let Some(frame) = patch.frame_selection {
        if !frame {
            return Err(err(
                "frame_selection",
                "true".into(),
                "false".into(),
                "Set frame_selection to true to frame the selection (or scene/.glb), or omit it.",
            ));
        }
        next = match frame_target.unwrap_or(Camera3dFrameTarget::DefaultPose) {
            Camera3dFrameTarget::Sphere { center_m, radius_m } => {
                next.framed_sphere(center_m, radius_m)
            }
            Camera3dFrameTarget::DefaultPose => Camera3dState::default(),
        };
    }
    if let Some(focus) = patch.focus_m {
        if !focus.iter().all(|v| {
            v.is_finite() && (-CAMERA_3D_FOCUS_LIMIT_M..=CAMERA_3D_FOCUS_LIMIT_M).contains(v)
        }) {
            return Err(err(
                "focus_m",
                format!(
                    "3 finite coordinates in [{}, {}]",
                    -CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M
                ),
                format!("{focus:?}"),
                "Keep 3D camera focus within [-9000, 9000] m on every axis.",
            ));
        }
        next.focus_m = focus.map(clean_zero);
    }
    if let Some(yaw) = patch.yaw_rad {
        if !yaw.is_finite() {
            return Err(err(
                "yaw_rad",
                "a finite yaw angle in radians".into(),
                yaw.to_string(),
                "Pass a finite yaw angle in radians.",
            ));
        }
        let wrapped = yaw.rem_euclid(std::f64::consts::TAU);
        next.yaw_rad = if wrapped >= std::f64::consts::TAU {
            0.0
        } else {
            clean_zero(wrapped)
        };
    }
    if let Some(pitch) = patch.pitch_rad {
        if !pitch.is_finite()
            || !(-CAMERA_3D_PITCH_LIMIT_RAD..=CAMERA_3D_PITCH_LIMIT_RAD).contains(&pitch)
        {
            return Err(err(
                "pitch_rad",
                format!(
                    "finite pitch radians in [{}, {}]",
                    -CAMERA_3D_PITCH_LIMIT_RAD, CAMERA_3D_PITCH_LIMIT_RAD
                ),
                pitch.to_string(),
                "Keep 3D camera pitch within [-1.48, 1.48] radians.",
            ));
        }
        next.pitch_rad = clean_zero(pitch);
    }
    if let Some(dist) = patch.distance_m {
        if !dist.is_finite()
            || !(CAMERA_3D_MIN_DISTANCE_M..=CAMERA_3D_MAX_DISTANCE_M).contains(&dist)
        {
            return Err(err(
                "distance_m",
                format!(
                    "finite distance metres in [{CAMERA_3D_MIN_DISTANCE_M}, {CAMERA_3D_MAX_DISTANCE_M}]"
                ),
                dist.to_string(),
                "Keep 3D camera distance within [0.35, 800] m.",
            ));
        }
        next.distance_m = clean_zero(dist);
    }
    Ok(next)
}

/// Proportionally scales `[width, height]` so its shortest edge is at least `64` and its longest
/// edge does not exceed `min(max_dim, 4096)`, preserving aspect ratio on very wide, tall, or thin
/// Studio panels so 3D gizmos, outlines, and shaded pixels remain aligned.
#[must_use]
pub fn clamp_external_size(max_dim: u32, width: u32, height: u32) -> [u32; 2] {
    let cap = max_dim.clamp(64, 4096);
    let mut w = u64::from(width.max(1));
    let mut h = u64::from(height.max(1));
    let shortest = w.min(h);
    if shortest < 64 {
        w = (w * 64 + shortest / 2) / shortest;
        h = (h * 64 + shortest / 2) / shortest;
    }
    let longest = w.max(h);
    if longest > u64::from(cap) {
        w = (w * u64::from(cap) + longest / 2) / longest;
        h = (h * u64::from(cap) + longest / 2) / longest;
    }
    [
        u32::try_from(w).unwrap_or(cap).clamp(1, cap),
        u32::try_from(h).unwrap_or(cap).clamp(1, cap),
    ]
}

/// A panel edge as whole pixels in `1..=65_535`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn whole_px(edge: f64) -> u32 {
    if !edge.is_finite() {
        return 64;
    }
    // Clamped first, so the cast loses nothing.
    edge.round().clamp(1.0, 65_535.0) as u32
}

/// The vertical field of view that puts points where a panel of ratio `aspect` shows them, once
/// the `target` texture is stretched over it. The texture has whole pixels, so its own ratio is
/// slightly off, and `drawn_h`, the height drawn into it, can differ from its own. The longer
/// side has the exact scale. The shorter one is then off by less than one pixel, of the panel or of
/// the texture, whichever is larger. Either drawing route can also shift the whole picture by half a
/// texture pixel when the drawn aperture is smaller than the texture, as its origin is whole.
fn fitted_fov_y(fov_y_rad: f64, aspect: f64, target: UVec2, drawn_h: u32) -> f64 {
    let (w, h) = (f64::from(target.x), f64::from(target.y));
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        w / h
    };
    let fitted_h = if aspect > 1.0 { w / aspect } else { h };
    2.0 * libm::atan(libm::tan(fov_y_rad * 0.5) * f64::from(drawn_h) / fitted_h)
}

/// Opens an offscreen `wgpu` `(instance, adapter, device, queue)` honoring `WGPU_BACKEND` strictly
/// when set and falling back from primary backends to OpenGL otherwise.
pub fn open_offscreen_gpu()
-> Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    if std::env::var_os("WGPU_BACKEND").is_some() {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        return pollster::block_on(async {
            let instance = offscreen_instance(desc.backends).await;
            let (adapter, device, queue) = offscreen_device_from_instance(&instance).await?;
            Ok((instance, adapter, device, queue))
        });
    }
    pollster::block_on(async {
        let primary_res: Result<
            (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue),
            String,
        > = async {
            let instance = offscreen_instance(wgpu::Backends::PRIMARY).await;
            let (adapter, device, queue) = offscreen_device_from_instance(&instance).await?;
            Ok((instance, adapter, device, queue))
        }
        .await;
        let primary_err = match primary_res {
            Ok(gpu) => return Ok(gpu),
            Err(reason) => reason,
        };
        let instance = offscreen_instance(wgpu::Backends::GL).await;
        offscreen_device_from_instance(&instance)
            .await
            .map(|(adapter, device, queue)| (instance, adapter, device, queue))
            .map_err(|gl_err| {
                format!(
                    "No offscreen wgpu adapter could render 3D preview. PRIMARY: {primary_err}. GL: {gl_err}."
                )
            })
    })
}

async fn offscreen_instance(backends: wgpu::Backends) -> wgpu::Instance {
    let desc = wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    };
    wgpu::util::new_instance_with_webgpu_detection(desc).await
}

fn required_offscreen_limits(
    backend: wgpu::Backend,
    available: &wgpu::Limits,
) -> Result<wgpu::Limits, String> {
    let required = match backend {
        wgpu::Backend::Gl => {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(available.clone())
        }
        _ => wgpu::Limits::default(),
    };
    let mut refusal = None;
    required.check_limits_with_fail_fn(available, true, |name, want, got| {
        refusal = Some(format!(
            "device limit {name} requires {want}, adapter offers {got}"
        ));
    });
    match refusal {
        Some(reason) => Err(reason),
        None => Ok(required),
    }
}

async fn offscreen_device_from_instance(
    instance: &wgpu::Instance,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    };
    let adapter = match instance.request_adapter(&options).await {
        Ok(adapter) => adapter,
        Err(error) => instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                ..options
            })
            .await
            .map_err(|fallback| format!("adapter: {error}, software adapter: {fallback}"))?,
    };
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("patina_mcp_m7_offscreen_device"),
            required_features: wgpu::Features::empty(),
            required_limits: required_offscreen_limits(info.backend, &adapter.limits())?,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
        .map_err(|e| format!("{:?} device: {e}", info.backend))?;
    Ok((adapter, device, queue))
}

fn viewport_config_for_target(target_size: UVec2, clear_color: Color) -> ViewportConfig {
    let clamped_target = target_size.max(UVec2::ONE);
    ViewportConfig {
        internal_size: INTERNAL_PIXEL_ART_SIZE.min(clamped_target),
        scaling_mode: ScalingMode::Expand,
        scene_density: 1,
        clear_color,
        ..ViewportConfig::default()
    }
}

fn signed_scale_f32(v: f64) -> f32 {
    if !v.is_finite() {
        return 1.0;
    }
    let mag = bounded_f32(v.abs(), 0.001, 10_000.0, 1.0);
    if v.is_sign_negative() { -mag } else { mag }
}

fn unload_gltf_scene(
    assets: &mut AssetServer,
    override_cache: &mut BTreeMap<(u64, bool), Handle<StandardMaterial3d>>,
    scene: &GltfSceneAsset,
) {
    for mat_h in &scene.materials {
        let raw = mat_h.id().raw();
        for banded in [false, true] {
            if let Some(ov_h) = override_cache.remove(&(raw, banded)) {
                let _ = assets.unload(ov_h.id());
            }
        }
        let _ = assets.unload(mat_h.id());
    }
    for mesh_h in &scene.meshes {
        let _ = assets.unload(mesh_h.id());
    }
    for img_h in &scene.images {
        let _ = assets.unload(img_h.id());
    }
}

fn drain_asset_event_buffers(res: &mut Resources) {
    if let Some(ev) = res.get_mut::<Events<AssetEvent<ImageAsset>>>() {
        ev.update_buffers();
        ev.update_buffers();
    }
    if let Some(ev) = res.get_mut::<Events<AssetEvent<MeshAsset>>>() {
        ev.update_buffers();
        ev.update_buffers();
    }
    if let Some(ev) = res.get_mut::<Events<AssetEvent<StandardMaterial3d>>>() {
        ev.update_buffers();
        ev.update_buffers();
    }
}

fn crop_and_encode_png(
    rgba8: &[u8],
    full_size: [u32; 2],
    crop: [u32; 4],
) -> Result<Vec<u8>, String> {
    let [full_w, full_h] = full_size;
    let [x, y, w, h] = crop;
    if w == 0 || h == 0 {
        return Err("crop width and height must be non-zero".into());
    }
    let x_end = x
        .checked_add(w)
        .filter(|&end| end <= full_w)
        .ok_or_else(|| "crop exceeds image width".to_owned())?;
    let y_end = y
        .checked_add(h)
        .filter(|&end| end <= full_h)
        .ok_or_else(|| "crop exceeds image height".to_owned())?;
    if [x, y, w, h] == [0, 0, full_w, full_h] {
        return RgbaImage::from_raw(full_w, full_h, rgba8.to_vec())
            .and_then(|img| img.encode_png())
            .map_err(|e| e.to_string());
    }
    let px_bytes = |pixels: u32| -> Result<usize, String> {
        usize::try_from(u64::from(pixels) * 4).map_err(|e| e.to_string())
    };
    let stride = px_bytes(full_w)?;
    let start = px_bytes(x)?;
    let end = px_bytes(x_end)?;
    let area = w
        .checked_mul(h)
        .ok_or_else(|| "crop area overflow".to_owned())?;
    let mut cropped = Vec::with_capacity(px_bytes(area)?);
    for row in y..y_end {
        let base = usize::try_from(row)
            .map_err(|e| e.to_string())?
            .checked_mul(stride)
            .ok_or_else(|| "row stride overflow".to_owned())?;
        let slice = rgba8
            .get(base + start..base + end)
            .ok_or_else(|| "incomplete RGBA8 frame buffer".to_owned())?;
        cropped.extend_from_slice(slice);
    }
    RgbaImage::from_raw(w, h, cropped)
        .and_then(|img| img.encode_png())
        .map_err(|e| e.to_string())
}

fn create_target_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("patina_m7_renderer3d_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: PreviewRenderer3d::TARGET_FORMAT,
        usage,
        view_formats: &[],
    })
}

const fn map_quality(q: Renderer3dQuality) -> LookQuality {
    match q {
        Renderer3dQuality::High => LookQuality::High,
        Renderer3dQuality::Medium => LookQuality::Medium,
        Renderer3dQuality::Low => LookQuality::Low,
        Renderer3dQuality::Off => LookQuality::Off,
    }
}

const fn map_tonemap(t: Renderer3dTonemap) -> Tonemap3d {
    match t {
        Renderer3dTonemap::PbrNeutral => Tonemap3d::PbrNeutral,
        Renderer3dTonemap::AcesFitted => Tonemap3d::AcesFitted,
        Renderer3dTonemap::None => Tonemap3d::None,
    }
}

fn make_surface_material(
    base_color: Color,
    metallic: f32,
    roughness: f32,
    shading: Renderer3dShading,
) -> StandardMaterial3d {
    let shading_model = match shading {
        Renderer3dShading::Authored | Renderer3dShading::Pbr => ShadingModel3d::Pbr,
        Renderer3dShading::StylizedBanded => ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.25,
            rim_strength: 0.22,
        },
    };
    StandardMaterial3d {
        base_color,
        metallic,
        roughness,
        shading_model,
        ..StandardMaterial3d::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_shading_override_to_spawned(
    world: &mut World,
    assets: &mut AssetServer,
    override_cache: &mut BTreeMap<(u64, bool), Handle<StandardMaterial3d>>,
    mesh_entities: &[engine_ecs::Entity],
    shading_override: Renderer3dShading,
    tint: Color,
    cast_shadows: bool,
    receive_shadows: bool,
) {
    for &entity in mesh_entities {
        let updated = {
            let Ok(mesh_ref) = world.get::<&Mesh3d>(entity) else {
                continue;
            };
            let mut next_mesh = (*mesh_ref).clone();
            next_mesh.tint = tint;
            next_mesh.cast_shadows = cast_shadows;
            next_mesh.receive_shadows = receive_shadows;
            if shading_override != Renderer3dShading::Authored {
                let is_banded = shading_override == Renderer3dShading::StylizedBanded;
                let target_model = if is_banded {
                    ShadingModel3d::StylizedBanded {
                        bands: 3,
                        wrap: 0.25,
                        rim_strength: 0.22,
                    }
                } else {
                    ShadingModel3d::Pbr
                };
                let mut overridden = Vec::with_capacity(next_mesh.materials.len());
                for handle in &next_mesh.materials {
                    let cache_key = (handle.id().raw(), is_banded);
                    if let Some(cached) = override_cache.get(&cache_key) {
                        overridden.push(cached.clone());
                    } else if let Some(existing) = assets.get(handle).cloned() {
                        let mut cloned = existing;
                        cloned.shading_model = target_model;
                        let h = assets.insert(cloned);
                        override_cache.insert(cache_key, h.clone());
                        overridden.push(h);
                    } else {
                        overridden.push(handle.clone());
                    }
                }
                next_mesh.materials = overridden;
            }
            next_mesh
        };
        let _ = world.insert_one(entity, updated);
    }
}

fn entity_palette_rgba8(entity_id: u64) -> [u8; 4] {
    const SWATCHES: [[u8; 3]; 6] = [
        [188, 146, 104],
        [116, 162, 146],
        [142, 152, 184],
        [196, 126, 112],
        [156, 174, 118],
        [168, 140, 176],
    ];
    let idx = usize::try_from(entity_id % 6).unwrap_or(0);
    let [r, g, b] = SWATCHES[idx];
    [r, g, b, 255]
}

fn spawn_diurnal_lights(
    world: &mut World,
    settings: &Renderer3dState,
    focus_yup: Vec3,
    spawn_directional: bool,
    spawn_local: bool,
    lamp_scale: f32,
) -> SkyLight {
    // Smooth diurnal solar arc across `0..=24` hours:
    // 06:00 sunrise East (+X), 12:00 high noon (+Y, slight South +Z), 18:00 sunset West (-X),
    // 00:00 cool moonlight from North-West.
    let hours = settings.time_of_day_hours.clamp(0.0, 24.0);
    let phase = (hours - 6.0) / 24.0 * std::f64::consts::TAU;
    let sin_p = libm::sin(phase);
    let cos_p = libm::cos(phase);

    let (dir_yup, sun_color, sun_intensity, sky_light) = if sin_p >= -0.08 {
        let elev = (sin_p + 0.12).clamp(0.08, 1.0);
        let east_west = cos_p;
        let dir = Vec3::new(
            bounded_f32(east_west * 0.85, -1.0, 1.0, 0.3),
            bounded_f32(elev, 0.08, 1.0, 0.75),
            -0.38,
        )
        .normalize();
        let warmth = bounded_f32((1.0 - elev).clamp(0.0, 1.0), 0.0, 1.0, 0.0);
        let sun_col = Vec3::new(1.0, 0.96 - 0.34 * warmth, 0.90 - 0.56 * warmth);
        let sun_int = 0.65 + 0.95 * bounded_f32(elev, 0.0, 1.0, 0.7);
        let sky = SkyLight {
            sky: Vec3::new(
                0.22 + 0.12 * warmth,
                0.36 + 0.10 * (1.0 - warmth),
                0.68 - 0.14 * warmth,
            ),
            ground_bounce: Vec3::new(0.14, 0.12, 0.10),
            intensity: 0.42 + 0.24 * bounded_f32(elev, 0.0, 1.0, 0.5),
        };
        (dir, sun_col, sun_int, sky)
    } else {
        // Night moonlight rig so stars and local lights read crisply.
        let dir = Vec3::new(-0.35, 0.68, -0.45).normalize();
        let moon_col = Vec3::new(0.52, 0.64, 0.92);
        let sky = SkyLight {
            sky: Vec3::new(0.05, 0.08, 0.16),
            ground_bounce: Vec3::new(0.03, 0.03, 0.05),
            intensity: 0.20,
        };
        (dir, moon_col, 0.32, sky)
    };

    if spawn_directional {
        world.spawn((DirectionalLight {
            direction: world_space::yup_to_xyh(dir_yup),
            color: sun_color,
            intensity: sun_intensity,
            shadows: settings.shadows,
        },));
    }

    if spawn_local && settings.local_lights && lamp_scale > 0.0 {
        let ppm = PixelsPerMeter::DEFAULT;
        let light_pos = focus_yup + Vec3::new(1.8, 1.6, 1.5);
        let (tf_2d, height) = yup_meters_to_ground_light(light_pos, ppm);
        world.spawn((
            tf_2d,
            height,
            // Base intensity 1.35; `LookSettings.lights.intensity` (`lamp_scale`) scales it once.
            PointLight2d::new(Color::from_rgba8(255, 196, 128, 255), 9.0 * ppm.as_f32())
                .with_intensity(1.35),
        ));
    }

    sky_light
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_external_size_preserves_aspect_ratio_across_wide_thin_and_small_panels() {
        assert_eq!(clamp_external_size(8192, 0, 0), [64, 64]);
        assert_eq!(clamp_external_size(8192, 1280, 720), [1280, 720]);
        assert_eq!(clamp_external_size(8192, 4520, 1200), [4096, 1087]);
        assert_eq!(clamp_external_size(8192, 1200, 4520), [1087, 4096]);
        assert_eq!(clamp_external_size(8192, 600, 30), [1280, 64]);
        assert_eq!(clamp_external_size(8192, 30, 600), [64, 1280]);
        assert_eq!(clamp_external_size(8192, 5000, 10), [4096, 8]);
    }

    /// A `.glb` triangle with a texture 128 pixels wide.
    fn textured_glb() -> Vec<u8> {
        let png = RgbaImage::solid(128, 2, [200, 60, 30, 255])
            .encode_png()
            .unwrap();
        let mut bin: Vec<u8> = [
            0_f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bin.extend(&png);
        bin.resize(bin.len().next_multiple_of(4), 0);
        let doc = serde_json::json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
            "textures":[{"source":0}],"images":[{"bufferView":2,"mimeType":"image/png"}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":24},
                {"buffer":0,"byteOffset":60,"byteLength":png.len()}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                    "min":[0.0,0.0,0.0],"max":[1.0,1.0,0.0]},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}]
        });
        let mut text = doc.to_string().into_bytes();
        text.resize(text.len().next_multiple_of(4), b' ');
        let size = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
        let mut glb = b"glTF".to_vec();
        glb.extend(2_u32.to_le_bytes());
        glb.extend(size(28 + text.len() + bin.len()));
        glb.extend(size(text.len()));
        glb.extend(b"JSON");
        glb.extend(text);
        glb.extend(size(bin.len()));
        glb.extend(b"BIN\0");
        glb.extend(bin);
        glb
    }

    /// Models equal to those held take their place, so they are compared once.
    #[test]
    fn equal_models_are_kept_once() {
        let models = |byte| FrozenModels3d::new(BTreeMap::from([("a.glb".to_owned(), vec![byte])]));
        let (mut held, again) = (models(1), models(1));
        assert!(same_models(&mut held, &again) && Arc::ptr_eq(&held, &again));
        assert!(!same_models(&mut held, &models(2)) && Arc::ptr_eq(&held, &again));
    }

    /// A game this GPU cannot draw is refused again without decoding its models, until it ends.
    #[test]
    fn a_model_too_large_for_the_gpu_is_decoded_once() {
        let mut gpu = match PreviewRenderer3d::open_offscreen(64, 64) {
            Ok(gpu) => gpu,
            Err(err) => {
                assert!(
                    std::env::var_os("PATINA_EXPECT_GPU_BACKEND").is_none(),
                    "{err}"
                );
                eprintln!("skipped: no GPU adapter ({err})");
                return;
            }
        };
        let mut doc = engine_scene::SceneDocument::new_3d("Big");
        for (id, components) in [
            (
                1,
                serde_json::json!({"engine.transform":{"xy":[0.0,0.0],"z":5.0},"engine.camera3d":{}}),
            ),
            (
                2,
                serde_json::json!({"engine.transform":{"xy":[0.0,0.0],"z":0.0},
                    "engine.mesh3d":{"source":"glb","glb":"big.glb"}}),
            ),
        ] {
            let id = SceneEntityId(id);
            let record = engine_scene::EntityRecord {
                id,
                prefab: None,
                components: serde_json::from_value(components).unwrap(),
                extra: Default::default(),
            };
            doc.entities.insert(id, record);
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("big.glb"), textured_glb()).unwrap();
        let ready = engine_scene::prepare_play_scene_3d(
            &doc,
            &engine_scene::ComponentRegistry::with_engine_defaults(),
            &engine_scene::PrefabRegistry::new(),
            Some(dir.path()),
        )
        .unwrap();
        let (preview, run) = ready.into_run();
        let game = GameScene3d {
            world: preview.world(),
            models: run.models(),
        };
        let limit = std::mem::replace(&mut gpu.max_texture_dimension_2d, 64);
        let refused = |drawn: Result<(RgbaImage, Renderer3dRuntimeStatus), Refused3d>| {
            drawn.err().map(|refused| (refused.code, refused.entity))
        };
        let too_large = Some(("texture_exceeds_device_limit", Some(SceneEntityId(2))));
        assert_eq!(
            refused(gpu.capture_game_rgba8(game, [64, 64], None)),
            too_large
        );
        // Were the model decoded again, it would now fit.
        gpu.max_texture_dimension_2d = limit;
        assert_eq!(
            refused(gpu.capture_game_rgba8(game, [64, 64], None)),
            too_large
        );
        gpu.end_game();
        assert_eq!(refused(gpu.capture_game_rgba8(game, [64, 64], None)), None);
    }

    #[test]
    fn points_land_where_the_panel_shows_them_at_extreme_sizes() {
        let fov = CAMERA_3D_DEFAULT_FOV_Y_RAD;
        let t = libm::tan(fov * 0.5);
        for max_dim in [2048, 4096, 8192] {
            for [w, h] in [
                [5000.0, 10.0],
                [4000.0, 30.0],
                [6000.0, 20.0],
                [3000.0, 40.4],
                [4520.0, 1200.0],
                [3840.0, 721.0],
                [2560.6, 361.3],
                [2048.0, 1081.0],
                [10.0, 5000.0],
                [30.3, 4000.0],
                [300.0, 4096.0],
                [600.0, 30.0],
                [1280.0, 720.0],
                [65_535.0, 20.0],
            ] {
                let aspect = w / h;
                let size =
                    UVec2::from_array(clamp_external_size(max_dim, whole_px(w), whole_px(h)));
                let vp = viewport_config_for_target(size, Color::BLACK);
                let art = ViewportLayout::compute_clamped(&vp, size, max_dim);
                let origin = art.dst_origin.as_vec2();
                for (route, origin, drawn) in [
                    // Native draws only the part inside the texture.
                    ("native", origin.max(Vec2::ZERO), art.dst_size.min(size)),
                    ("pixel_art", origin, art.dst_size),
                ] {
                    let fitted = fitted_fov_y(fov, aspect, size, drawn.y);
                    let drawn = drawn.as_vec2();
                    let lens = Projection3d::Perspective {
                        fov_y_radians: bounded_f32(fitted, 0.02, 3.12, 1.0),
                        near: 0.05,
                        far: 2_000.0,
                    };
                    let matrix = lens.matrix(drawn.x / drawn.y);
                    for [nx, ny] in [[-0.95, -0.95], [0.95, 0.95], [0.0, 0.0]] {
                        // What the panel shows at (nx, ny), one metre ahead of the camera.
                        let point = Vec3::new(
                            bounded_f32(nx * t * aspect, -1e6, 1e6, 0.0),
                            bounded_f32(ny * t, -1e6, 1e6, 0.0),
                            -1.0,
                        );
                        let ndc = matrix.project_point3(point);
                        let got = origin + Vec2::new(ndc.x + 1.0, 1.0 - ndc.y) * 0.5 * drawn;
                        let at = Vec2::new(
                            bounded_f32((nx + 1.0) * 0.5, 0.0, 1.0, 0.0),
                            bounded_f32((1.0 - ny) * 0.5, 0.0, 1.0, 0.0),
                        );
                        let off = (got - at * size.as_vec2()).abs();
                        assert!(
                            off.max_element() < 0.8,
                            "{route} {w}x{h} (texture {size}, limit {max_dim}): off by {off}"
                        );
                    }
                }
            }
        }
        // A panel that fits exactly keeps its lens bit for bit.
        let same = fitted_fov_y(fov, 16.0 / 9.0, UVec2::new(1280, 720), 720);
        assert_eq!(
            bounded_f32(same, 0.02, 3.12, 1.0),
            bounded_f32(fov, 0.02, 3.12, 1.0)
        );
    }

    #[test]
    fn lent_asset_server_guard_restores_assets_when_unwinding_on_panic() {
        let mut assets = AssetServer::new("");
        let box_h = assets.insert(box_mesh(Vec3::ONE));
        let mut sim_resources = Resources::new();

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = LentAssetServerGuard::lend(&mut assets, &mut sim_resources);
            assert!(guard.sim_resources.get::<AssetServer>().is_some());
            panic!("simulated GPU out-of-memory panic");
        }));
        assert!(caught.is_err());
        assert!(
            sim_resources.get::<AssetServer>().is_none(),
            "Drop guard must remove lent AssetServer from sim_resources"
        );
        assert!(
            assets.get(&box_h).is_some(),
            "Drop guard must restore original AssetServer contents across panic unwind"
        );
    }
}
