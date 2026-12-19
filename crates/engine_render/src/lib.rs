#![forbid(unsafe_code)]
//! Pixel-perfect `wgpu` 2D / 2.5D renderer (ADR-0002).
//!
//! # Frame structure
//!
//! 1. **Extract**:
//!    - [`extract_look`] copies [`LookSettings`] (if present) and visible [`PointLight2d`]s first.
//!    - [`extract_lighting`] then copies the light rig ([`DirectionalLight`]s, [`SkyLight`],
//!      [`LightReference`], and in the `Lit` tier point and spot lights) while
//!      [`LookSettings::lighting`] resolves to a tier other than `Off`.
//!    - [`extract_sprites`] copies visible [`Sprite`] entities (plus [`ShadowCaster`] indices when
//!      shadows are active; sprites with [`SpriteSway`] are sheared by whole texels while
//!      [`LookSettings::wind`] is active; [`ExtractedLitSprites`] for sprites with lighting
//!      components while lighting is not `Off`) and the active [`Camera2d`] into the
//!      `RenderWorld` as [`ExtractedSprites`] and [`ExtractedView`].
//!    - [`extract_view_zoom`] copies that camera's [`CameraZoom`] as [`ExtractedViewZoom`] while
//!      its `steps` are above 0, and removes it otherwise.
//! 2. **Render** ([`render_system`]): the [`Renderer`] walks [`RenderPhase::ORDERED`]:
//!    - `World2d` sorts sprites by [`SpriteSortKey`], packs them into instanced quads
//!      ([`SpriteInstance`]) grouped by texture, and draws them into the low-resolution
//!      [`SceneTarget`] (`(W+2)×(H+2)` `Rgba8Unorm` + `Depth24Plus`) with the camera snapped to
//!      whole texels ([`SceneView`]), optionally preceded by an R8 shadow-mask pass and split by
//!      the shadow resolve (see [`ShadowCaster`]).
//!    - `LightingAndGrade` copies the scene to a scratch texture and redraws it through a 3D LUT
//!      ([`LookSettings::grade`]); bars and UI are not graded.
//!    - `CompositeUpscale` blits the scene to the output ([`RenderTarget`]: the window surface
//!      or an [`ExternalTarget`] texture such as an editor viewport) at an integer scale
//!      ([`ViewportLayout`]), shifted by `-round(frac * scale)` physical pixels for smooth
//!      sub-pixel camera motion, with sRGB-aware output ([`CompositeUniform`]). While an
//!      [`ExtractedViewZoom`] is present the frame uses [`ViewportLayout::zoomed`] of the
//!      output's layout (a larger integer scale, a smaller scene): the composite and the post
//!      passes are scissored to the unzoomed aperture, the bars come from the pass clears,
//!      logical-px post widths are scaled by `S / S'` and the UI keeps the unzoomed scale.
//!      Scene-size resources are cached for up to four sizes (the unzoomed one and three zoom
//!      steps), so revisiting a zoom step allocates nothing.
//!    - `Ui` draws the [`ExtractedUi`] quads (written by a UI crate such as `engine_ui`) into
//!      their own integer-scaled canvas ([`UiTarget`], UI pixels, painter's order) and
//!      composites it crisp-nearest over the output with premultiplied alpha.
//!    - When active, the native-resolution post stack (`PostLights`, `PostBloom`, and fused
//!      `PostFog` resolve via [`PostTarget`]) runs between `CompositeUpscale` and `Ui`;
//!      `PostContactShadows`, `PostDepthOfField`, and `DebugOverlay` remain reserved.
//!
//! # Coordinate conventions
//!
//! World space is in pixels, **+X right and +Y down** (the same convention as LDtk and
//! `engine_core::YSort`, where a larger foot `y` is closer to the viewer). One world pixel is
//! `Camera2d::zoom` scene texels. [`Camera2d::position`] is the world point at the centre of the
//! view.
//!
//! 3D-ready positions use lighting space (X, Y, H) (`engine_core::world_space`, ADR-0008): a
//! point is drawn at (X, Y − H) on this world plane, and its depth key is Y + H.
//! [`SceneView::view_proj_oblique`] projects such points for the future mesh path; sprites keep
//! [`SceneView::view_proj`].
//!
//! # Camera rig
//!
//! The opt-in [`CameraRigPlugin`] steps an `engine_camera::CameraRig` held in a
//! [`CameraRigComponent`] on the [`Camera2d`] entity as the last `FixedPostUpdate` system and
//! writes its pose into `Camera2d.position` and [`CameraZoom`] in `PostUpdate` (ADR-0009).
//! [`CameraFollow`] marks targets and [`CameraCommandQueue`] carries commands. The plugin adds
//! no extract or render system, so without a rig every frame is unchanged.
//! [`ViewportLayout::zoom_scales`] and [`ViewportLayout::zoomed`] hold the integer zoom-step
//! maths; [`CameraZoom`] on the rendered camera is the zoom render path's only input,
//! whichever rig wrote it (see "Frame structure" above).
//!
//! # Indexed palette remap
//!
//! A [`Sprite`] with a [`SpritePalette`] draws its image as an `R8Unorm` index texture looked
//! up in a palette strip, with the palette row per instance (see the [`palette`] module docs
//! and [`decode_indexed_png`] for PNG-8 files kept as raw indices).
//!
//! # Look stack
//!
//! Optional 2.5D look effects (cast shadows, 3D-LUT colour grading, foliage sway, palette cycling,
//! native-resolution point lights, dual-filter bloom, fog, and vignette) are configured at runtime
//! via [`LookSettings`] and [`ActiveLook`] (ADR-0006). With no [`LookSettings`] resource or
//! [`LookQuality::Off`], zero extra GPU allocations or render passes occur.
//!
//! # Lighting v1
//!
//! The [`lighting`] module (ADR-0007) holds the light model's settings
//! ([`LookSettings::lighting`], disabled by default), components, extract and CPU mirror. In this
//! release they are plumbing only: no pass reads them, so no setting changes a pixel.
//!
//! # WebGL2 safety
//!
//! All pipelines use uniform buffers and per-instance vertex buffers only (no storage buffers,
//! no compute, no base-instance draws), and every texture is `Rgba8Unorm` (`R8Unorm` for palette
//! indices and the shadow mask); a linear sampler is used only for the bloom chain, and LUT
//! strips are `Rgba8Unorm` data read with `textureLoad`, at most 2025 px wide.

mod bloom;
mod camera_rig;
mod components;
mod composite;
mod extract;
mod fog;
mod gpu;
#[cfg(feature = "profiling")]
mod gpu_timing;
mod grade;
mod instance;
pub mod lighting;
mod lights;
mod look;
mod look_passes;
#[cfg(feature = "materials")]
pub mod material;
mod math;
#[cfg(feature = "mesh3d")]
pub mod mesh3d;
pub mod oblique;
mod oblique_sync;
mod overlay;
pub mod palette;
mod palette_fade;
pub mod particles;
mod phases;
mod post;
mod post_registry;
mod transitions;
pub use post_registry::{GroundFocus, PostContact, PostEffects, RegisteredPostPass};
pub use transitions::{ScreenTransition, TransitionDirection, TransitionKind};
#[cfg(not(target_family = "wasm"))]
mod readback;
mod reference_row;
mod renderer;
pub mod rig2d;
mod row_effects;
mod scene_cache;
mod scene_target;
mod shadow;
pub mod spline_terrain;
// `wgpu` only enables naga's GLSL writer where its GL backend is built (Windows/Linux).
#[cfg(all(test, any(windows, target_os = "linux")))]
mod shader_validation;
mod sprite_batch;
mod sway;
mod ui_pass;

pub use bloom::{
    BloomUniform, bloom_anchor, bloom_blur_cpu, bloom_bright_cpu, bloom_level_sizes,
    bloom_sample_cpu,
};
pub use camera_rig::{
    CameraCommandQueue, CameraFollow, CameraRigComponent, CameraRigDiagnostics, CameraRigPlugin,
    CameraRigView, CameraZoom, camera_rig_apply, camera_rig_step, camera_view_info,
    camera_view_info_for_mode,
};
pub use components::{
    Camera2d, PointLight2d, ShadowCaster, Sprite, SpritePalette, SpriteRect, SpriteSway,
};
pub use composite::{CompositePass, CompositeUniform, OutputPlan};
pub use engine_core::{
    MAX_MASK_CHANNEL, MaskInteraction, SortingGroup, SpriteMask, SpriteMaskInteraction,
};
pub use extract::{
    ExtractedCamera, ExtractedSprite, ExtractedSpriteMask, ExtractedSpriteMasks,
    ExtractedSpriteOrder, ExtractedSprites, ExtractedView, ExtractedViewBounds, ExtractedViewZoom,
    ProjectedEntity2d, extract_sprites, extract_view_zoom,
};
pub use fog::{fog_density_cpu, fog_noise_value};
pub use gpu::{GpuContext, RenderInitError, RenderSettings, SurfaceState, choose_surface_format};
#[cfg(feature = "mesh3d")]
pub use gpu::{Msaa4Support, msaa4_support};
#[cfg(feature = "profiling")]
pub use gpu_timing::{GPU_PHASES, GpuFrameSample, GpuReadbackLosses};
pub use grade::{
    GRADE_LUT_DEFAULT_SIZE, GRADE_LUT_MAX_SIZE, grade_apply, grade_lut_from_fn, grade_lut_identity,
    grade_lut_lookup, grade_lut_node, grade_lut_size, meadow_day_rgb,
};
pub use instance::{SpriteInstance, pack_sprite_instance, pack_sprite_instance_for_zoom};
pub use lighting::{
    AoSettings, DEFAULT_PROXY_ALPHA_CUTOFF, DirectionalLight, EmissiveRect, ExitGroup,
    ExtractedDirectionalLight, ExtractedLighting, ExtractedLitPointLight, ExtractedLitSprite,
    ExtractedLitSprites, ExtractedSpotLight, GableAxis, LightAnchor, LightGlow, LightGroup,
    LightHeight, LightProxy, LightReference, LightingFrameStats, LightingPeriod, LightingSettings,
    LightingTier, LitMode, LitSurface, MAX_PROXY_PARTS, PartShape, ProxyError, ProxyPart,
    ReceiverMask, SkyLight, SpotLight, SpriteEmissive, extract_lighting, from_shadow_screen_angle,
    light_direction, shadow_ground_point, shadow_offset_per_height,
};
pub use lights::{LIGHT_GLOW_WGSL, LightInstance, cone_falloff, light_band, light_glow};
pub use look::{
    ActiveLook, BloomSettings, ExtractedLight, ExtractedLights, ExtractedLook,
    ExtractedShadowCaster, ExtractedShadowCasters, FogSettings, FrameGlobals, GradeSettings,
    LightCone, LightSettings, LookFrameStats, LookQuality, LookSettings, ShadowSettings,
    VignetteSettings, WindSettings, extract_look,
};
pub use math::{
    CameraSnap, DEPTH_RANGE, OBLIQUE_HEIGHT_RANGE, SceneView, SpriteSortKey, ViewportLayout,
    composite_sharp_bilinear_sample, composite_source_texel, ordered_f32_bits, sub_pixel_shift,
};
#[cfg(feature = "mesh3d")]
pub use mesh3d::{
    DirectionalShadowSettings3d, MAX_LOCAL_LIGHTS_3D, Mesh3dFrameStats, RenderStats3d,
    ShadowCaster3d, yup_meters_to_ground_light,
};
pub use overlay::{OverlayPass, OverlayPassHook, OverlayRenderContext};
pub use palette::{
    IndexedPng, PaletteSlotCycle, decode_indexed_png, index_texels, load_indexed_image,
    palette_lookup,
};
pub use palette_fade::PaletteRowFade;
pub use phases::{PhaseResolution, RenderPhase, UiTarget};
pub use post::{
    FOG_FLAT, FOG_NOISE, FOG_OFF, PostResolveUniform, PostTarget, PostViewUniform,
    post_logical_px_from_edge, post_pixel_to_texel, post_scene_texel, post_texel_to_pixel,
    post_texel_to_world, post_visible_rect, post_world_to_texel, vignette_alpha,
    vignette_width_for_zoom,
};
#[cfg(not(target_family = "wasm"))]
pub use readback::{read_texture_r8, read_texture_rgba8};
pub use reference_row::{ReferenceRowError, index_from_reference_row};
pub use renderer::{
    ExternalTarget, RenderFrameStats, RenderTarget, Renderer, SceneCacheStats,
    encode_world_2d_pass, encode_world_2d_pass_split, render_system,
};
pub use rig2d::{Rig2dPlugin, step_rigs_2d, sync_rigs_2d};
pub use row_effects::{PaletteRowEffect, PaletteRowEffectError};
pub use scene_target::SceneTarget;
pub use shadow::{
    CasterShadow, OpaqueBounds, SHADOW_MASK_FORMAT, ShadowResolveUniform, caster_shadow,
    opaque_bounds, pillow_ellipse_rows, shadow_mask_cpu, shadow_resolve_cpu,
};
pub use spline_terrain::{SplineTerrain2dPlugin, sync_spline_terrains_2d};
pub use sprite_batch::{SpriteBatch, SpriteBatcher, SpritePrepareStats};
pub use sway::{SwayClock, apply_sway_shear, strip_sway_shear, sway_offset, sway_row_shift_texels};
pub use ui_pass::{ExtractedUi, UiCompositeUniform, UiQuad, ui_source_pixel};

/// Re-exported so downstream crates can name GPU types without a direct `wgpu` dependency.
pub use wgpu;

use engine_core::{App, Plugin};

/// Internal resolution used when no `ViewportConfig` resource exists (art frame `640×360`,
/// 32 px tiles). Every real frame uses `ViewportConfig::internal_size`.
pub const DEFAULT_INTERNAL_SIZE: glam::UVec2 = glam::UVec2::new(640, 360);

/// Registers the renderer: [`RenderSettings`] and [`RenderFrameStats`] in `RenderResources`,
/// the extract systems [`extract_look`], [`extract_lighting`], [`extract_sprites`] and
/// [`extract_view_zoom`] (in that order; a game registering them by hand keeps it, and leaves
/// out [`extract_view_zoom`] only if it never zooms) and the [`render_system`] render system.
///
/// GPU initialisation starts on the first frame after `engine_platform` has inserted its
/// `WindowResource` (synchronously on native, asynchronously on the web).
///
/// Add `RenderPlugin` **before** any plugin whose extract system pushes extra draws into
/// [`ExtractedSprites`], because [`extract_sprites`] clears that list every frame.
#[derive(Debug, Clone, Default)]
pub struct RenderPlugin {
    /// Device, surface and presentation preferences.
    pub settings: RenderSettings,
}

impl Plugin for RenderPlugin {
    fn build(&self, app: &mut App) {
        app.add_system(engine_core::Stage::PostUpdate, |_, res| {
            let dt = res
                .get::<engine_core::Time>()
                .map(engine_core::Time::delta)
                .unwrap_or_default();
            if let Some(t) = res.get_mut::<ScreenTransition>() {
                t.advance(dt);
            }
        });
        app.insert_render_resource(self.settings.clone());
        app.insert_render_resource(RenderFrameStats::default());
        app.add_extract_system(extract_look);
        app.add_extract_system(extract_lighting);
        app.add_extract_system(oblique::extract_oblique_meshes);
        app.add_extract_system(extract_sprites);
        app.add_extract_system(extract_view_zoom);
        #[cfg(feature = "mesh3d")]
        app.add_extract_system(mesh3d::extract_mesh3d);
        app.add_render_system(render_system);
    }
}

#[cfg(feature = "mesh3d")]
pub use mesh3d::{
    HeightFogEvalParams3d, HeightFogSample3d, HeightFogSettings3d, SKY3D_WGSL, SkyDomeSettings3d,
    evaluate_exponential_height_fog_cpu,
};
