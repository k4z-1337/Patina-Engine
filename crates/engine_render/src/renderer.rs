//! The per-frame renderer stored in `RenderResources`, its output targets and the render system.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use engine_assets::{AssetEvent, AssetServer, ImageAsset, PaletteAsset};
use engine_core::{Color, EffectPreferences, EventReader, RenderLayer, Resources, ViewportConfig};
use engine_platform::{WindowLifecycleEvent, WindowResource};
use glam::{IVec2, UVec2};

use crate::DEFAULT_INTERNAL_SIZE;
use crate::composite::{CompositePass, CompositeUniform, OutputPlan};
use crate::extract::{ExtractedCamera, ExtractedSprites, ExtractedView, ExtractedViewZoom};
use crate::gpu::{GpuContext, RenderInitError, RenderSettings, SurfaceState};
use crate::lighting::{ExtractedLitSprites, LightingFrameStats, LightingTier};
use crate::look::{
    ActiveLook, ExtractedLights, ExtractedLook, ExtractedShadowCasters, LookFrameStats,
};
use crate::look_passes::{LookFrame, LookPasses};
use crate::math::{SceneView, ViewportLayout, sub_pixel_shift};
use crate::overlay::{OverlayPass, OverlayPassHook, OverlayRenderContext};
use crate::phases::{RenderPhase, UiTarget};
use crate::post::PostTarget;
use crate::scene_cache::{SCENE_SLOTS, SceneCache};
use crate::scene_target::SceneTarget;
use crate::shadow::ShadowPass;
use crate::sprite_batch::{SpriteBatcher, SpritePrepareStats};
use crate::ui_pass::{ExtractedUi, UiCompositeUniform, UiLayer};

#[cfg(feature = "mesh3d")]
macro_rules! skip_frame {
    ($self:ident) => {
        $self.skipped_frame()
    };
}

#[cfg(not(feature = "mesh3d"))]
macro_rules! skip_frame {
    ($self:ident) => {
        RenderFrameStats::default()
    };
}

/// Where `CompositeUpscale` writes. Insert into `RenderResources` to switch (default `Surface`).
#[derive(Debug, Clone, Default)]
pub enum RenderTarget {
    /// The platform window's swapchain.
    #[default]
    Surface,
    /// An external texture created on [`Renderer::gpu`]'s device (editor viewport, capture).
    External(ExternalTarget),
}

/// An external colour target. Integer scaling is computed from `size` and the sRGB-aware
/// conversion follows `format`, independent of the window.
#[derive(Debug, Clone)]
pub struct ExternalTarget {
    /// View to render into (needs `RENDER_ATTACHMENT` usage).
    pub view: wgpu::TextureView,
    /// Size of the view in pixels.
    pub size: UVec2,
    /// Format of the view (`Rgba8Unorm[Srgb]` or `Bgra8Unorm[Srgb]`).
    pub format: wgpu::TextureFormat,
}

/// What the last frame did, stored in `RenderResources` after every render.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderFrameStats {
    /// `false` when the frame was skipped (no GPU yet, hidden window, surface unavailable).
    pub rendered: bool,
    /// If a native 3D request was refused, the output is untouched. Do not use a previous image.
    #[cfg(feature = "mesh3d")]
    pub native_target_error: Option<crate::mesh3d::NativeTargetError>,
    /// Backend in use.
    pub backend: Option<wgpu::Backend>,
    /// Output size in pixels.
    pub output_size: UVec2,
    /// Output format.
    pub output_format: Option<wgpu::TextureFormat>,
    /// Logical size of the drawn layout, including any zoom step (ADR-0009 §10).
    pub logical_size: UVec2,
    /// Integer upscale factor of the layout drawn (`S'` while a zoom step is drawn).
    pub scale: u32,
    /// Sub-pixel composite shift in physical pixels.
    pub shift: IVec2,
    /// Sprite counters.
    pub sprites: SpritePrepareStats,
    /// UI quad counters of the `Ui` phase ([`ExtractedUi`]).
    pub ui: SpritePrepareStats,
    /// Draw calls recorded (sprite batches + shadow mask/resolve + grade + composite + post passes + UI batches and composite).
    pub draw_calls: u32,
    /// Zoom steps drawn: 0 when unzoomed, else the [`ExtractedViewZoom`] steps after the clamp
    /// to the output's allowed steps.
    pub zoom_steps: u32,
}

/// The scene-size cache after the last frame (tests and diagnostics).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SceneCacheStats {
    /// The scene size (`ViewportLayout::scene_size`) each slot holds; slot 0 is the unzoomed
    /// size, slots 1 to 3 hold zoom sizes of it.
    pub slots: [Option<UVec2>; 4],
    /// The slot the last frame rendered into.
    pub current: usize,
    /// Slot-keyed allocations so far: scene targets, composite bind groups, grade scratch
    /// textures and bind groups, shadow masks (with their bind groups), bloom chains and post
    /// resolve bind groups. A frame that revisits a cached size adds nothing.
    pub allocations: u64,
}

/// What the passes need while a zoom step is drawn (`None` when unzoomed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ZoomFrame {
    /// The unzoomed layout's visible rect as a scissor `[x, y, w, h]` (never empty).
    pub base_scissor: [u32; 4],
    /// The unzoomed composite scale `S`.
    pub base_scale: u32,
    /// The bar colour as the output pass clear: opaque, as the composite writes its bars, and
    /// linearised for sRGB outputs so the hardware encode writes the exact bytes.
    pub bar_clear: wgpu::Color,
}

/// The layout drawn for the unzoomed `base` under `zoom` and the steps drawn:
/// `base.zoomed(min(steps, n))`, with `n` the allowed steps within `zoom.max_ratio()`. `None`
/// (draw `base`) when that equals `base` (a fractional layout, no allowed step, overflow) or
/// `base` shows nothing on the surface.
pub(crate) fn zoomed_layout(
    base: &ViewportLayout,
    zoom: &ExtractedViewZoom,
) -> Option<(ViewportLayout, u32)> {
    let allowed = base.zoom_scales(zoom.max_ratio()).count();
    let steps = zoom.steps.min(u32::try_from(allowed).unwrap_or(u32::MAX));
    let layout = base.zoomed(steps);
    (steps > 0 && layout != *base && base.visible_scissor().is_some()).then_some((layout, steps))
}

/// Records the `World2d` phase: clears `scene` (colour to `clear`, raw sRGB; depth to `1.0`)
/// and draws the prepared sprite batches. Returns the number of draw calls.
fn begin_world_2d_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    scene: &SceneTarget,
    clear: Color,
    share: Option<&wgpu::TextureView>,
) -> wgpu::RenderPass<'e> {
    let attachments = [
        Some(wgpu::RenderPassColorAttachment {
            view: scene.color_view(),
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                // The scene stores raw bytes, so the clear colour is used as-is.
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: f64::from(clear.r),
                    g: f64::from(clear.g),
                    b: f64::from(clear.b),
                    a: f64::from(clear.a),
                }),
                store: wgpu::StoreOp::Store,
            },
        }),
        share.map(|view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        }),
    ];
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("world_2d_pass"),
        color_attachments: &attachments[..if share.is_some() { 2 } else { 1 }],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: scene.depth_view(),
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0),
                store: wgpu::StoreOp::Discard,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

pub fn encode_world_2d_pass(
    encoder: &mut wgpu::CommandEncoder,
    scene: &SceneTarget,
    sprites: &SpriteBatcher,
    clear: Color,
) -> u32 {
    let mut pass = begin_world_2d_pass(encoder, scene, clear, None);
    let mut draws = sprites.draw_masks(&mut pass, false);
    draws += sprites.draw(&mut pass);
    draws
}

/// Like [`encode_world_2d_pass`], but records `between` after the receiver batches
/// (`..sprites.split_batch()`) and before the rest, in the same pass. `between` must use
/// `SceneTarget::COLOR_FORMAT` and a non-testing, non-writing `SceneTarget::DEPTH_FORMAT` state.
pub fn encode_world_2d_pass_split(
    encoder: &mut wgpu::CommandEncoder,
    scene: &SceneTarget,
    sprites: &SpriteBatcher,
    clear: Color,
    between: impl FnOnce(&mut wgpu::RenderPass<'_>) -> u32,
) -> u32 {
    let mut pass = begin_world_2d_pass(encoder, scene, clear, None);
    let mut draws = sprites.draw_masks(&mut pass, false);
    let split = sprites.split_batch();
    draws += sprites.draw_batches(&mut pass, 0..split);
    draws += between(&mut pass);
    draws + sprites.draw_batches(&mut pass, split..usize::MAX)
}

/// GPU state for the whole pipeline, stored in `RenderResources`.
pub struct Renderer {
    #[cfg(feature = "profiling")]
    timer: Option<crate::gpu_timing::FrameTimer>,
    gpu: GpuContext,
    device_lost: Arc<AtomicBool>,
    surface: Option<SurfaceState>,
    /// One scene target per cached scene size (the unzoomed size and up to three zoom steps).
    scene: SceneCache,
    sprites: SpriteBatcher,
    particles: Option<crate::particles::ParticlePass>,
    oblique: Option<crate::oblique::ObliquePass>,
    look: LookPasses,
    post_registry: crate::post_registry::PostPassRegistry,
    #[cfg(feature = "materials")]
    surfaces: crate::material::SurfaceCache,
    composites: Vec<CompositePass>,
    ui_target: Option<UiTarget>,
    ui_layer: Option<UiLayer>,
    overlay_pass: Option<Box<dyn OverlayPass>>,
    #[cfg(feature = "mesh3d")]
    mesh3d: Frame3d,
    #[cfg(feature = "mesh3d")]
    native_camera: NativeCameraState,
    lifecycle_reader: EventReader<WindowLifecycleEvent>,
    image_reader: EventReader<AssetEvent<ImageAsset>>,
    palette_reader: EventReader<AssetEvent<PaletteAsset>>,
    pending_size: Option<UVec2>,
    fallback_assets: AssetServer,
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let formats: Vec<_> = self.composites.iter().map(CompositePass::format).collect();
        f.debug_struct("Renderer")
            .field("backend", &self.gpu.backend())
            .field("surface", &self.surface)
            .field("scene", self.scene.current())
            .field("composite_formats", &formats)
            .field("ui_target", &self.ui_target)
            .finish_non_exhaustive()
    }
}

impl Renderer {
    /// Builds the renderer on `gpu`, optionally presenting to `surface`.
    ///
    /// Embedders that own their device can wrap it in a [`GpuContext`], insert
    /// `Renderer::new(gpu, None, &viewport)` into `RenderResources` and render with
    /// [`RenderTarget::External`].
    pub fn new(gpu: GpuContext, surface: Option<SurfaceState>, viewport: &ViewportConfig) -> Self {
        let size = surface
            .as_ref()
            .map_or(viewport.internal_size, SurfaceState::size);
        let layout = ViewportLayout::compute_clamped(viewport, size, gpu.max_texture_dimension());
        let scene = SceneCache::new(&gpu.device, layout.scene_size());
        let sprites = SpriteBatcher::new(&gpu);
        Self {
            #[cfg(feature = "profiling")]
            timer: crate::gpu_timing::FrameTimer::new(&gpu.device),
            device_lost: gpu.watch_loss(),
            #[cfg(feature = "mesh3d")]
            native_camera: NativeCameraState::new(&gpu),
            gpu,
            surface,
            scene,
            sprites,
            particles: None,
            oblique: None,
            look: LookPasses::default(),
            post_registry: Default::default(),
            #[cfg(feature = "materials")]
            surfaces: Default::default(),
            composites: Vec::new(),
            ui_target: None,
            ui_layer: None,
            overlay_pass: None,
            #[cfg(feature = "mesh3d")]
            mesh3d: Frame3d::default(),
            lifecycle_reader: EventReader::default(),
            image_reader: EventReader::default(),
            palette_reader: EventReader::default(),
            pending_size: None,
            fallback_assets: AssetServer::new(""),
        }
    }

    /// Force one draw per texture run, for comparisons with the portable path.
    pub fn use_bounded_sprite_batches(&mut self) {
        self.sprites.arrays_allowed = false;
    }

    /// Most recent asynchronous duration for the main World2d submission, in nanoseconds.
    /// Available after readback on a backend that granted timestamp queries.
    #[cfg(feature = "profiling")]
    pub fn gpu_frame_ns(&self) -> Option<u64> {
        self.timer.as_ref()?.latest_ns()
    }

    /// Completed sample count and nearest-rank p95 of the last 60 asynchronous World2d GPU measurements.
    #[cfg(feature = "profiling")]
    pub fn gpu_p95_ns(&self) -> Option<(usize, u64)> {
        self.timer.as_ref()?.p95_ns()
    }

    /// Up to 60 samples in readback order from the same window as [`Self::gpu_p95_ns`].
    #[cfg(feature = "profiling")]
    pub fn gpu_samples(&self) -> impl Iterator<Item = &crate::GpuFrameSample> {
        self.timer.iter().flat_map(|timer| timer.completed())
    }

    /// Failed readbacks observed since the last timing reset, or zeroes without a GPU timer.
    #[cfg(feature = "profiling")]
    pub fn gpu_readback_losses(&self) -> crate::GpuReadbackLosses {
        self.timer
            .as_ref()
            .map(|timer| timer.losses())
            .unwrap_or_default()
    }

    /// Start a new GPU timing window so a capture that skips warm-up frames measures only later frames.
    #[cfg(feature = "profiling")]
    pub fn reset_gpu_window(&mut self) {
        if let Some(timer) = self.timer.as_mut() {
            timer.reset_window();
        }
    }

    /// Device context (create external targets on `gpu().device`).
    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    /// The device loss callback has fired. Frames are skipped until recovery.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// Rebuild device-owned caches and passes. The next frame uploads assets
    /// again from the asset server. Recreate external targets on `gpu().device`
    /// before drawing. Windowed games using `render_system` recover automatically.
    pub async fn recreate_device(
        &mut self,
        settings: &RenderSettings,
        viewport: &ViewportConfig,
    ) -> Result<(), RenderInitError> {
        if self.has_overlay_pass() {
            return Err(RenderInitError::OverlayNeedsRebuild);
        }
        let gpu = self
            .gpu
            .recreate_device(self.surface.as_ref(), settings)
            .await?;
        let mut next = Self::new(gpu, None, viewport);
        if !self.sprites.arrays_allowed && self.gpu.supports_sprite_arrays() {
            next.use_bounded_sprite_batches();
        }
        next.post_registry
            .restore(&next.gpu.device, &self.post_registry)
            .await?;
        if let Some(surface) = &mut self.surface {
            surface.rebind(&next.gpu)?;
        }
        next.surface = self.surface.take();
        next.pending_size = self.pending_size;
        next.post_registry
            .inherit_flash_limit(&mut self.post_registry);
        *self = next;
        Ok(())
    }

    /// Install or replace a programmable screen pass for a transition or a native post stage. Supply a WGSL fragment entry
    /// `fs_custom(in: FullscreenOut) -> @location(0) vec4<f32>` with `@fragment`.
    /// `source_pixel(pixel)` samples the scene; `effect.values.y` is coverage in 0..1
    /// and `effect.color` is the requested color. Validation failure preserves the previous shader.
    pub async fn register_post_shader(
        &mut self,
        name: impl Into<String>,
        shader: &str,
    ) -> Result<(), wgpu::Error> {
        self.post_registry
            .register(&self.gpu.device, name.into(), shader)
            .await
    }

    /// Window surface, if presenting to one.
    pub fn surface(&self) -> Option<&SurfaceState> {
        self.surface.as_ref()
    }

    /// Installs or removes the [`OverlayPass`] executed during [`RenderPhase::DebugOverlay`].
    pub fn set_overlay_pass(&mut self, pass: Option<Box<dyn OverlayPass>>) {
        self.overlay_pass = pass;
    }

    /// Returns `true` when an [`OverlayPass`] is currently attached.
    pub fn has_overlay_pass(&self) -> bool {
        self.overlay_pass.is_some()
    }

    /// Consumes window resize / scale-factor events and image / palette / 3D change events.
    pub fn handle_events(&mut self, res: &Resources) {
        #[cfg(feature = "mesh3d")]
        if let Some(mesh3d) = self.mesh3d.state.as_mut() {
            mesh3d.handle_events(res);
        }
        if let Some(events) = res.events::<WindowLifecycleEvent>() {
            for event in self.lifecycle_reader.read(events) {
                match event {
                    WindowLifecycleEvent::Created { physical_size, .. }
                    | WindowLifecycleEvent::Resized { physical_size, .. }
                    | WindowLifecycleEvent::ScaleFactorChanged { physical_size, .. } => {
                        self.pending_size = Some(*physical_size);
                    }
                    _ => {}
                }
            }
        }
        if let Some(events) = res.events::<AssetEvent<ImageAsset>>() {
            for event in self.image_reader.read(events) {
                match event {
                    AssetEvent::Loaded(handle) | AssetEvent::Modified(handle) => {
                        invalidate_image(
                            &mut self.sprites,
                            &mut self.ui_layer,
                            &mut self.look,
                            handle.id().raw(),
                        );
                        #[cfg(feature = "mesh3d")]
                        if let Some(mesh3d) = self.mesh3d.state.as_mut() {
                            mesh3d.invalidate_image(handle.id().raw());
                        }
                    }
                    AssetEvent::Unloaded(id) => {
                        invalidate_image(
                            &mut self.sprites,
                            &mut self.ui_layer,
                            &mut self.look,
                            id.raw(),
                        );
                        #[cfg(feature = "mesh3d")]
                        if let Some(mesh3d) = self.mesh3d.state.as_mut() {
                            mesh3d.invalidate_image(id.raw());
                        }
                    }
                    AssetEvent::Failed { .. } => {}
                }
            }
        }
        if let Some(events) = res.events::<AssetEvent<PaletteAsset>>() {
            for event in self.palette_reader.read(events) {
                match event {
                    AssetEvent::Loaded(handle) | AssetEvent::Modified(handle) => {
                        self.sprites.invalidate_palette(handle.id().raw());
                        self.look.invalidate_palette(handle.id().raw());
                    }
                    AssetEvent::Unloaded(id) => {
                        self.sprites.invalidate_palette(id.raw());
                        self.look.invalidate_palette(id.raw());
                    }
                    AssetEvent::Failed { .. } => {}
                }
            }
        }
    }

    /// Renders one frame to `target` (window surface or external texture).
    pub fn render_frame(
        &mut self,
        render_world: &Resources,
        res: &Resources,
        target: &RenderTarget,
    ) -> RenderFrameStats {
        if self.is_device_lost() {
            return skip_frame!(self);
        }
        self.handle_events(res);
        match target {
            RenderTarget::External(external) => self.draw(
                render_world,
                res,
                &external.view,
                external.size,
                external.format,
                false,
            ),
            RenderTarget::Surface => self.render_to_surface(render_world, res),
        }
    }

    /// Renders one frame into `target` only (no surface acquire / present) **without**
    /// [`RenderPhase::DebugOverlay`], producing clean post-composite + UI captures (`ADR-0011` `S1`).
    pub fn render_to_external(
        &mut self,
        render_world: &Resources,
        res: &Resources,
        target: &ExternalTarget,
    ) -> RenderFrameStats {
        if self.is_device_lost() {
            return skip_frame!(self);
        }
        self.handle_events(res);
        self.draw(
            render_world,
            res,
            &target.view,
            target.size,
            target.format,
            false,
        )
    }

    /// Like [`Self::render_to_external`], but includes [`RenderPhase::DebugOverlay`] (for headless
    /// overlay GPU readback tests).
    pub fn render_to_external_with_overlay(
        &mut self,
        render_world: &Resources,
        res: &Resources,
        target: &ExternalTarget,
    ) -> RenderFrameStats {
        if self.is_device_lost() {
            return skip_frame!(self);
        }
        self.handle_events(res);
        self.draw(
            render_world,
            res,
            &target.view,
            target.size,
            target.format,
            true,
        )
    }

    fn render_to_surface(&mut self, render_world: &Resources, res: &Resources) -> RenderFrameStats {
        let window = res.get::<WindowResource>();
        if window.is_some_and(|w| !w.visible) {
            return skip_frame!(self);
        }
        let Some(surface) = self.surface.as_mut() else {
            return skip_frame!(self);
        };
        match (self.pending_size.take(), window) {
            (Some(size), _) => {
                surface.resize(&self.gpu, size);
            }
            (None, Some(w)) if w.physical_size != surface.size() => {
                surface.resize(&self.gpu, w.physical_size);
            }
            _ => {}
        }
        let (size, format) = (surface.size(), surface.format());
        let Some(frame) = surface.acquire(&self.gpu) else {
            return skip_frame!(self);
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let stats = self.draw(render_world, res, &view, size, format, true);
        if stats.rendered {
            self.gpu.queue.present(frame);
        }
        stats
    }

    fn composite_index(&mut self, format: wgpu::TextureFormat) -> usize {
        if let Some(i) = self.composites.iter().position(|c| c.format() == format) {
            return i;
        }
        self.composites
            .push(CompositePass::new(&self.gpu.device, format));
        self.composites.len() - 1
    }

    fn draw(
        &mut self,
        render_world: &Resources,
        res: &Resources,
        output: &wgpu::TextureView,
        output_size: UVec2,
        output_format: wgpu::TextureFormat,
        include_debug_overlay: bool,
    ) -> RenderFrameStats {
        let (camera, viewport) = match render_world.get::<ExtractedView>() {
            Some(view) => (view.camera, view.viewport.clone()),
            None => (
                ExtractedCamera {
                    position: glam::Vec2::ZERO,
                    zoom: 1,
                },
                res.get::<ViewportConfig>()
                    .cloned()
                    .unwrap_or_else(|| ViewportConfig {
                        internal_size: DEFAULT_INTERNAL_SIZE,
                        ..ViewportConfig::default()
                    }),
            ),
        };
        let base_plan = OutputPlan::new(
            &viewport,
            output_size,
            output_format,
            self.gpu.max_texture_dimension(),
        );
        #[cfg(feature = "mesh3d")]
        let scene3d = render_world.get::<crate::mesh3d::ExtractedScene3d>();
        #[cfg(feature = "mesh3d")]
        let native_plan = if let Some(resolution @ engine_mesh::RenderResolution3d::Native { .. }) =
            scene3d.map(|scene| scene.camera.camera.resolution)
        {
            // Validate the actual request, even when the pixel layout would clamp it.
            let mut layout = base_plan.layout;
            layout.surface_size = output_size;
            match crate::mesh3d::NativePlan::new(
                &layout,
                resolution,
                self.gpu.max_texture_dimension(),
                self.native_camera.msaa4,
            ) {
                Ok(plan) => Some(plan),
                Err(error) => return self.reject_native_frame(error, output_format),
            }
        } else {
            None
        };
        #[cfg(feature = "mesh3d")]
        let native_3d = native_plan.is_some();
        // A zoom step draws the zoomed layout; everything else keeps the base plan (camera
        // ADR-0009 §10). Without `ExtractedViewZoom` the frame path is unchanged.
        let zoom = render_world
            .get::<ExtractedViewZoom>()
            .and_then(|z| zoomed_layout(&base_plan.layout, z));
        let (plan, zoom_steps) = match zoom {
            Some((layout, steps)) => (
                OutputPlan {
                    layout,
                    ..base_plan
                },
                steps,
            ),
            None => (base_plan, 0),
        };
        let opaque_bar = Color {
            a: 1.0,
            ..viewport.clear_color
        };
        let zoom_frame = zoom.and_then(|_| {
            Some(ZoomFrame {
                base_scissor: base_plan.layout.visible_scissor()?,
                base_scale: base_plan.layout.scale,
                bar_clear: base_plan.clear_color(opaque_bar),
            })
        });
        let scene_size = plan.layout.scene_size();
        let density = plan.layout.scene_density.max(1);
        let (slot, evicted) =
            self.scene
                .select(&self.gpu.device, base_plan.layout.scene_size(), scene_size);
        if evicted != 0 {
            let live = self.scene.live_ids();
            for composite in &mut self.composites {
                composite.retain_scenes(|g| live.contains(&Some(g)));
            }
            self.look.evict_slots(evicted);
        }
        let view = SceneView::new(
            camera.position,
            camera.zoom.saturating_mul(density),
            scene_size,
        );
        #[cfg(feature = "mesh3d")]
        let (shift, sub_texel_frac) = if scene3d.is_some() && !native_3d {
            (IVec2::ZERO, glam::Vec2::ZERO)
        } else {
            (
                plan.layout
                    .texel_upscale()
                    .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts)),
                view.snap.frac,
            )
        };
        #[cfg(not(feature = "mesh3d"))]
        let shift = plan
            .layout
            .texel_upscale()
            .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));

        let sprites = render_world
            .get::<ExtractedSprites>()
            .map_or(&[][..], |s| s.sprites.as_slice());
        let oblique_data = render_world.get::<crate::oblique::ExtractedObliqueMeshes>();
        #[cfg(feature = "mesh3d")]
        let oblique_data = oblique_data.filter(|_| scene3d.is_none());
        #[cfg(feature = "materials")]
        if let Some(library) = res.get::<crate::material::MaterialLibrary>() {
            self.post_registry
                .warm_materials(&self.gpu, library, render_world.get());
        }
        let assets = res.get::<AssetServer>().unwrap_or(&self.fallback_assets);
        #[cfg(feature = "materials")]
        let surface_sprites = self.surfaces.prepare(
            &self.gpu,
            &self.post_registry,
            &mut self.sprites,
            assets,
            sprites,
            render_world.get(),
            res.get::<crate::material::SurfaceBudget>()
                .map_or_else(|| crate::material::SurfaceBudget::default().0, |b| b.0),
        );
        #[cfg(feature = "materials")]
        let source_sprites = sprites;
        #[cfg(feature = "materials")]
        let sprites = surface_sprites.as_deref().unwrap_or(sprites);
        let extras = res.get::<crate::PostEffects>();
        #[cfg(feature = "materials")]
        let merged = res
            .get::<crate::material::MaterialLibrary>()
            .filter(|lib| !lib.scene_passes.is_empty())
            .map(|lib| {
                let mut effects = extras.cloned().unwrap_or_default();
                for (&phase, pass) in &lib.scene_passes {
                    effects.passes.entry(phase).or_insert_with(|| pass.clone());
                }
                effects
            });
        #[cfg(feature = "materials")]
        let extras = merged.as_ref().or(extras);
        let extras = extras.filter(|e| e.active());
        let fallback;
        #[cfg(not(feature = "mesh3d"))]
        let native_3d = false;
        let look = if let Some(look) = render_world.get::<ExtractedLook>() {
            Some(look)
        } else if extras.is_some() || oblique_data.is_some() || native_3d {
            fallback = ExtractedLook {
                settings: Default::default(),
                globals: crate::FrameGlobals::from_time(res.get()),
                reduced_motion: viewport.reduced_motion,
            };
            Some(&fallback)
        } else {
            None
        };
        let mut active = look.map_or_else(ActiveLook::default, |l| {
            ActiveLook::resolve(l, Some(self.gpu.backend()))
        });
        active.force_post_target |= extras.is_some();
        #[cfg(feature = "mesh3d")]
        if native_3d {
            // A native camera always owns a PostTarget, even without a LookPlugin.
            // Its meshes carry their own lights and atmospheric height fog.
            active.force_post_target = true;
            active.fog = false;
            active.shadows = false;
            active.lighting = LightingTier::Off;
        }
        let casters = render_world
            .get::<ExtractedShadowCasters>()
            .map_or(&[][..], |c| c.casters.as_slice());
        let lights = render_world
            .get::<ExtractedLights>()
            .map_or(&[][..], |l| l.lights.as_slice());
        let lit = render_world.get::<ExtractedLitSprites>();
        let rig = render_world.get();
        let lighting = LightingFrameStats::from_extracted(rig, lit);
        let shadow_split = (active.shadows
            && (!casters.is_empty()
                || (active.lighting == LightingTier::ProxyMask && lighting.proxies > 0)))
            .then(|| {
                look.map_or(RenderLayer::ACTORS.0, |l| {
                    l.settings.shadows.receivers_below.0
                })
            });
        let sprite_stats = self.sprites.prepare_frame(
            &self.gpu,
            &view,
            sprites,
            assets,
            shadow_split,
            active.lighting == LightingTier::Lit || oblique_data.is_some(),
        );
        #[cfg(feature = "mesh3d")]
        let (active, lights) = Self::filter_3d_look(
            active,
            lights,
            scene3d.is_some(),
            native_3d && sprite_stats.drawn > 0,
        );
        if let Some(meshes) = oblique_data {
            self.oblique
                .get_or_insert_with(|| crate::oblique::ObliquePass::new(&self.gpu, &self.sprites))
                .prepare(&self.gpu, &view, &mut self.sprites, assets, meshes);
        }
        let particle_data = render_world
            .get::<crate::particles::ExtractedParticles>()
            .filter(|data| !data.is_empty());
        #[cfg(feature = "mesh3d")]
        let particle_data = particle_data.filter(|_| scene3d.is_none());
        if let Some(data) = particle_data {
            self.particles
                .get_or_insert_with(|| {
                    crate::particles::ParticlePass::new(&self.gpu, &self.sprites)
                })
                .prepare(&self.gpu, &mut self.sprites, assets, data);
        }
        if active.lighting != LightingTier::Lit
            && self.look.stats.active.lighting == LightingTier::Lit
        {
            if let Some(particles) = &mut self.particles {
                particles.release_graded();
            }
            if let Some(meshes) = &mut self.oblique {
                meshes.release_lighting();
            }
        }
        let use_post = self.look.prepare(
            &self.gpu,
            &LookFrame {
                plan: &plan,
                zoom: zoom_frame.as_ref(),
                slot,
                output_format,
                view: &view,
                shift,
                look,
                active,
                casters,
                lights,
                sprites,
                #[cfg(feature = "materials")]
                source_sprites,
                assets,
                lighting,
                oblique: oblique_data,
                period: res
                    .get::<crate::LightingPeriod>()
                    .map(|p| p.0)
                    .or_else(|| {
                        res.get::<engine_core::Environment>()
                            .map(|env| env.clock().day)
                    })
                    .unwrap_or_default(),
                rig,
                #[cfg(feature = "mesh3d")]
                world2d: scene3d.is_none(),
                #[cfg(feature = "mesh3d")]
                native_3d,
                #[cfg(not(feature = "mesh3d"))]
                world2d: true,
                lit: lit.map_or(&[], |s| s.sprites.as_slice()),
            },
            &self.sprites,
            self.scene.current(),
        );
        if self.look.lit_ready
            && oblique_data.is_some()
            && let (Some(geometry), Some(lit)) = (&mut self.oblique, &self.look.lit)
        {
            geometry.prepare_lighting(&self.gpu, &self.sprites, lit);
        }
        let sprite_masks = render_world
            .get::<crate::extract::ExtractedSpriteMasks>()
            .map_or(&[][..], |m| m.masks.as_slice());
        #[cfg(feature = "mesh3d")]
        let mask_graded = scene3d.is_none() && self.look.grade_share().is_some();
        #[cfg(not(feature = "mesh3d"))]
        let mask_graded = self.look.grade_share().is_some();
        self.sprites
            .prepare_masks(&self.gpu, &view, sprite_masks, assets, mask_graded);
        #[cfg(feature = "mesh3d")]
        let post_size = self.look.post.target().map(PostTarget::size);
        #[cfg(feature = "mesh3d")]
        if let Some(scene) = scene3d.filter(|_| native_3d)
            && (!use_post || post_size != Some(output_size))
        {
            return self.reject_native_frame(
                crate::mesh3d::NativeTargetError {
                    code: "native_post_target_unavailable",
                    output: output_size,
                    resolution: scene.camera.camera.resolution,
                    max_edge: self.gpu.max_texture_dimension(),
                    hint: "Recreate the output-sized post target before rendering again.",
                },
                output_format,
            );
        }
        #[cfg(feature = "mesh3d")]
        {
            self.native_camera.last_error = None;
            Self::prepare_scene3d(
                &mut self.mesh3d,
                &self.gpu,
                self.scene.current(),
                render_world,
                native_plan,
                viewport.clear_color,
                assets,
            );
        }
        #[cfg(feature = "mesh3d")]
        if self.mesh3d_stats().preparation_failed() {
            self.look.stats = Default::default();
            return RenderFrameStats {
                backend: Some(self.gpu.backend()),
                output_size,
                output_format: Some(output_format),
                ..Default::default()
            };
        }
        // `assets` must not be used below this line: `composite_index` takes `&mut self`.

        // Into the PostTarget the composite writes raw bytes and the raw bar colour (ADR-0006).
        let composite_plan = if use_post {
            OutputPlan {
                srgb_output: false,
                ..plan
            }
        } else {
            plan
        };
        let ci = self.composite_index(if use_post {
            PostTarget::FORMAT
        } else {
            output_format
        });
        let uniform = CompositeUniform::new(
            &composite_plan.layout,
            shift,
            composite_plan.srgb_output,
            viewport.clear_color,
        );
        #[cfg(feature = "mesh3d")]
        let uniform = uniform.with_sub_texel_frac(sub_texel_frac);
        #[cfg(not(feature = "mesh3d"))]
        let uniform = uniform.with_sub_texel_frac(view.snap.frac);
        // Under a zoom step the bars outside the unzoomed aperture are the pass clear (the
        // draw is scissored to the aperture), so the clear is the bar colour the shader writes.
        let composite_clear = match zoom_frame {
            Some(_) => composite_plan.clear_color(opaque_bar),
            None => composite_plan.clear_color(viewport.clear_color),
        };
        // A pure native frame has no sprite pass. Leave both the binding
        // cache and the uniform buffer alone in that case.
        #[cfg(feature = "mesh3d")]
        if !native_3d || sprite_stats.drawn > 0 {
            let composite = &mut self.composites[ci];
            composite.prepare_cached(
                &self.gpu.device,
                &self.gpu.queue,
                self.scene.current(),
                &uniform,
                composite_clear,
            );
            if native_3d {
                composite.prepare_overlay(&self.gpu.device);
            }
        }
        // The default renderer has only the scene composite and requires
        // no additional pipeline or per-frame dispatch.
        #[cfg(not(feature = "mesh3d"))]
        self.composites[ci].prepare_cached(
            &self.gpu.device,
            &self.gpu.queue,
            self.scene.current(),
            &uniform,
            composite_clear,
        );
        self.composites[ci].set_scissor(zoom_frame.map(|z| z.base_scissor));
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine_render_frame"),
            });
        #[cfg(feature = "profiling")]
        let app_frame = res
            .get::<engine_core::Time>()
            .map(engine_core::Time::frame_count);
        #[cfg(feature = "profiling")]
        let measure = {
            #[cfg(feature = "mesh3d")]
            let world2d = scene3d.is_none();
            #[cfg(not(feature = "mesh3d"))]
            let world2d = true;
            world2d
                && self.timer.as_mut().is_some_and(|t| {
                    t.begin(&self.gpu.device, &self.gpu.queue, &mut encoder, app_frame)
                })
        };

        #[cfg(feature = "materials")]
        let mut draw_calls = self.surfaces.draws;
        #[cfg(not(feature = "materials"))]
        let mut draw_calls = 0;
        let mut ui_stats = SpritePrepareStats::default();
        for phase in RenderPhase::ORDERED {
            #[cfg(feature = "profiling")]
            if measure && let Some(t) = &self.timer {
                t.phase(&mut encoder, phase);
            }
            match phase {
                #[cfg(feature = "mesh3d")]
                RenderPhase::Opaque3d if scene3d.is_some() => {
                    if let Some(state) = self.mesh3d.state.as_ref() {
                        draw_calls += match self.look.post.target().filter(|_| native_3d) {
                            Some(post) => state.encode_native(&mut encoder, post),
                            None => state.encode_route_a2(&mut encoder, self.scene.current()),
                        };
                    }
                }
                #[cfg(feature = "mesh3d")]
                RenderPhase::World2d if scene3d.is_some() => {
                    if sprite_stats.drawn > 0 {
                        draw_calls += self.draw_sprite_overlay(&mut encoder, native_3d);
                    }
                }
                #[cfg(feature = "mesh3d")]
                RenderPhase::LightingAndGrade if native_3d => {
                    // The transition needs the complete graded image, even
                    // when there is no sprite layer to composite.
                    if sprite_stats.drawn > 0
                        && let Some(post) = self.look.post.target()
                    {
                        draw_calls += self.composites[ci].encode_overlay(
                            &mut encoder,
                            post,
                            self.look.post.frame().scissor,
                        );
                    }
                    draw_calls += self.look.encode_native_grade(&mut encoder);
                }
                #[cfg(feature = "mesh3d")]
                RenderPhase::CompositeUpscale if native_3d => {}
                RenderPhase::Opaque3d => {
                    if let Some(maps) = &self.look.occlusion {
                        draw_calls += maps.encode(
                            &mut encoder,
                            &self.sprites,
                            self.oblique.as_ref().filter(|_| oblique_data.is_some()),
                        );
                    }
                }
                RenderPhase::World2d if oblique_data.is_some() => {
                    let shadow = self.look.shadow.as_ref().filter(|p| p.has_work());
                    if let Some(shadow) = shadow {
                        let calls = shadow.encode_mask(&mut encoder, &self.sprites);
                        self.look.stats.shadow_draws = calls + u32::from(!self.look.lit_ready);
                        self.look.stats.extra_passes += 1;
                        draw_calls += calls;
                    }
                    let mut pass = begin_world_2d_pass(
                        &mut encoder,
                        self.scene.current(),
                        viewport.clear_color,
                        self.look.grade_share(),
                    );
                    draw_calls += self
                        .sprites
                        .draw_masks(&mut pass, self.look.grade_share().is_some());
                    let receivers = self
                        .look
                        .lit
                        .as_ref()
                        .filter(|_| self.look.oblique_receivers_ready);
                    let draw_range = |pass: &mut wgpu::RenderPass<'_>, slots| match receivers {
                        Some(receiver) => receiver.draw_range(pass, &self.sprites, slots, true),
                        None => self.sprites.draw_slots(pass, slots),
                    };
                    let boundary = |layer: i16| {
                        self.sprites
                            .visible_indices()
                            .partition_point(|&i| sprites[i as usize].sort_key.layer() < layer)
                            as u32
                    };
                    let ground = boundary(look.map_or(RenderLayer::ACTORS.0, |l| {
                        l.settings.lighting.ground_layers_below.0
                    }));
                    let shadow_cut = shadow_split.map_or(ground, boundary);
                    let resolve = |pass: &mut wgpu::RenderPass<'_>| {
                        shadow
                            .filter(|_| !self.look.lit_ready)
                            .map_or(0, |s| s.encode_resolve(pass))
                    };
                    draw_calls += draw_range(&mut pass, 0..ground.min(shadow_cut));
                    if shadow_cut <= ground {
                        draw_calls += resolve(&mut pass);
                        draw_calls += draw_range(&mut pass, shadow_cut..ground);
                    }
                    draw_calls += self.oblique.as_ref().expect("prepared oblique mesh").draw(
                        &mut pass,
                        &self.sprites,
                        receivers.filter(|_| self.look.lit_ready),
                        self.look.grade_share().is_some(),
                    );
                    if shadow_cut > ground {
                        draw_calls += draw_range(&mut pass, ground..shadow_cut);
                        draw_calls += resolve(&mut pass);
                    }
                    draw_calls += draw_range(&mut pass, ground.max(shadow_cut)..u32::MAX);
                }
                RenderPhase::World2d if self.look.lit_ready => {
                    if let Some(contacts) = self.look.shadow.as_ref().filter(|p| p.has_work()) {
                        let calls = contacts.encode_mask(&mut encoder, &self.sprites);
                        self.look.stats.shadow_draws = calls;
                        self.look.stats.extra_passes += 1;
                        draw_calls += calls;
                    }
                    let mut pass = begin_world_2d_pass(
                        &mut encoder,
                        self.scene.current(),
                        viewport.clear_color,
                        self.look.grade_share(),
                    );
                    draw_calls += self
                        .sprites
                        .draw_masks(&mut pass, self.look.grade_share().is_some());
                    draw_calls += self
                        .look
                        .lit
                        .as_ref()
                        .expect("prepared lit pipeline")
                        .draw(&mut pass, &self.sprites);
                }
                RenderPhase::World2d => {
                    let clear = viewport.clear_color;
                    draw_calls += match self.look.shadow.as_ref().filter(|s| s.has_work()) {
                        Some(shadow) => {
                            let mask = shadow.encode_mask(&mut encoder, &self.sprites);
                            self.look.stats.shadow_draws = mask + 1;
                            self.look.stats.extra_passes += 1;
                            mask + encode_world_2d_pass_split(
                                &mut encoder,
                                self.scene.current(),
                                &self.sprites,
                                clear,
                                |pass| shadow.encode_resolve(pass),
                            )
                        }
                        None => encode_world_2d_pass(
                            &mut encoder,
                            self.scene.current(),
                            &self.sprites,
                            clear,
                        ),
                    };
                }
                RenderPhase::LightingAndGrade => {
                    if particle_data.is_some()
                        && let Some(particles) = &mut self.particles
                    {
                        draw_calls += particles.encode(
                            &self.gpu,
                            self.look.grade_share(),
                            &mut encoder,
                            self.scene.current(),
                            &self.sprites,
                        );
                    }
                    draw_calls += self.look.encode_grade(&mut encoder, self.scene.current());
                }
                RenderPhase::CompositeUpscale => {
                    let target = if use_post {
                        self.look.post.target_view().unwrap_or(output)
                    } else {
                        output
                    };
                    draw_calls += self.composites[ci].encode(&mut encoder, target);
                }
                RenderPhase::Transition => {
                    let flash_enabled = !viewport.reduced_motion
                        && res.get::<EffectPreferences>().is_none_or(|p| p.flash);
                    draw_calls += self.post_registry.transition(
                        &self.gpu,
                        &mut encoder,
                        self.scene.current(),
                        #[cfg(feature = "mesh3d")]
                        native_3d.then_some(&self.look.post),
                        res.get::<crate::ScreenTransition>(),
                        flash_enabled,
                    );
                }
                p if use_post && RenderPhase::POST_STACK.contains(&p) => {
                    draw_calls += self.post_registry.native(
                        &self.gpu,
                        &mut encoder,
                        p,
                        &self.look.post,
                        extras,
                        output,
                        output_format,
                    );
                }
                RenderPhase::Ui => {
                    let ui = render_world.get::<ExtractedUi>();
                    // The UI never zooms: its fallback scale is the unzoomed layout's (as
                    // `engine_ui` computes it from the unzoomed layout).
                    let ui_target = match ui.and_then(|u| u.scale) {
                        Some(scale) => UiTarget::with_scale(output_size, scale),
                        None => UiTarget::compute(&viewport, output_size, base_plan.layout.scale),
                    };
                    self.ui_target = Some(ui_target);
                    if let Some(ui) = ui.filter(|u| !u.quads.is_empty()) {
                        let layer = self
                            .ui_layer
                            .get_or_insert_with(|| UiLayer::new(&self.gpu, ui_target.logical_size));
                        let assets = res.get::<AssetServer>().unwrap_or(&self.fallback_assets);
                        ui_stats = layer.prepare(&self.gpu, &ui_target, ui, assets);
                        let uniform =
                            UiCompositeUniform::new(output_size, &ui_target, plan.srgb_output);
                        draw_calls +=
                            layer.encode(&self.gpu, &mut encoder, output, output_format, &uniform);
                    }
                }
                RenderPhase::DebugOverlay => {
                    if include_debug_overlay && let Some(overlay) = self.overlay_pass.as_mut() {
                        let scale_factor = res
                            .get::<WindowResource>()
                            .map_or(1.0, |w| w.scale_factor as f32);
                        draw_calls += overlay.render(
                            render_world,
                            res,
                            OverlayRenderContext {
                                device: &self.gpu.device,
                                queue: &self.gpu.queue,
                                encoder: &mut encoder,
                                output_view: output,
                                output_format,
                                output_size,
                                scale_factor,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        #[cfg(feature = "profiling")]
        if measure && let Some(t) = &self.timer {
            t.end(&mut encoder);
        }
        if self.is_device_lost() {
            return skip_frame!(self);
        }
        self.gpu.queue.submit(std::iter::once(encoder.finish()));
        if self.is_device_lost() {
            return skip_frame!(self);
        }
        #[cfg(feature = "profiling")]
        if measure && let Some(t) = &mut self.timer {
            t.submitted(app_frame);
        }

        RenderFrameStats {
            rendered: true,
            #[cfg(feature = "mesh3d")]
            native_target_error: None,
            backend: Some(self.gpu.backend()),
            output_size: plan.layout.surface_size,
            output_format: Some(output_format),
            logical_size: plan.layout.logical_size,
            scale: plan.layout.scale,
            shift,
            sprites: sprite_stats,
            ui: ui_stats,
            draw_calls,
            zoom_steps,
        }
    }
}

fn invalidate_image(
    sprites: &mut SpriteBatcher,
    ui: &mut Option<UiLayer>,
    look: &mut LookPasses,
    image: u64,
) {
    sprites.invalidate_image(image);
    if let Some(ui) = ui.as_mut() {
        ui.invalidate_image(image);
    }
    look.invalidate_image(image);
}

type InitResult = Result<Renderer, RenderInitError>;
type InitSlot = Arc<Mutex<Option<InitResult>>>;

/// Asynchronous initialisation state kept in `RenderResources` until the [`Renderer`] exists.
enum RendererInit {
    Pending(InitSlot),
    Failed,
}

/// Browser device creation must return to its event loop before the future can resolve.
fn spawn_init<F: std::future::Future<Output = ()> + 'static>(future: F) {
    #[cfg(not(target_family = "wasm"))]
    pollster::block_on(future);
    #[cfg(target_family = "wasm")]
    wasm_bindgen_futures::spawn_local(future);
}

/// Starts or completes GPU initialisation. Returns `true` once a `Renderer` is available.
fn poll_renderer_init(
    render_world: &Resources,
    res: &Resources,
    render_res: &mut Resources,
) -> bool {
    if let Some(renderer) = render_res.get::<Renderer>() {
        if !renderer.is_device_lost() {
            return true;
        }
        // An embedder owns its external target and must replace it in the
        // same operation as the device. Never draw into a stale view.
        if renderer.surface().is_none()
            || matches!(
                render_res.get::<RenderTarget>(),
                Some(RenderTarget::External(_))
            )
        {
            return false;
        }
    }
    if render_res.get::<RendererInit>().is_none() {
        let viewport = render_world
            .get::<ExtractedView>()
            .map(|v| v.viewport.clone())
            .or_else(|| res.get::<ViewportConfig>().cloned())
            .unwrap_or_default();
        let settings = render_res
            .get::<RenderSettings>()
            .cloned()
            .unwrap_or_default();
        let slot: InitSlot = Arc::default();
        let out = Arc::clone(&slot);
        if let Some(mut renderer) = render_res.remove::<Renderer>() {
            spawn_init(async move {
                let result = renderer
                    .recreate_device(&settings, &viewport)
                    .await
                    .map(|()| renderer);
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            });
        } else if settings.present_to_window {
            let Some(window) = res.get::<WindowResource>() else {
                return false; // The platform has not created the window yet.
            };
            let (handle, size) = (Arc::clone(&window.window), window.physical_size);
            let vsync = settings.vsync.unwrap_or(window.vsync);
            spawn_init(async move {
                let result = GpuContext::new_for_window(handle, size, vsync, &settings)
                    .await
                    .map(|(gpu, surface)| Renderer::new(gpu, Some(surface), &viewport));
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            });
        } else {
            spawn_init(async move {
                let result = GpuContext::new_headless(&settings)
                    .await
                    .map(|gpu| Renderer::new(gpu, None, &viewport));
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            });
        }
        render_res.insert(RendererInit::Pending(slot));
    }

    let result = match render_res.get::<RendererInit>() {
        Some(RendererInit::Pending(slot)) => slot.lock().unwrap_or_else(|e| e.into_inner()).take(),
        _ => None,
    };
    match result {
        Some(Ok(renderer)) => {
            render_res.insert(renderer);
            render_res.remove::<RendererInit>();
            true
        }
        Some(Err(error)) => {
            log::error!("engine_render: GPU initialisation failed: {error}");
            render_res.insert(error);
            render_res.insert(RendererInit::Failed);
            false
        }
        None => false,
    }
}

/// Render system registered by `RenderPlugin`: initialises the GPU on first use, then renders
/// the extracted frame to the current [`RenderTarget`] and stores [`RenderFrameStats`].
pub fn render_system(render_world: &Resources, res: &Resources, render_res: &mut Resources) {
    if !poll_renderer_init(render_world, res, render_res) {
        #[cfg(feature = "mesh3d")]
        {
            if let Some(renderer) = render_res.get_mut::<Renderer>() {
                renderer.skipped_frame();
            }
            render_res.insert(LookFrameStats::default());
            render_res.insert(crate::mesh3d::Mesh3dFrameStats::default());
        }
        render_res.insert(RenderFrameStats::default());
        return;
    }
    let pending_overlay = render_res.remove::<OverlayPassHook>();
    let target = render_res
        .get::<RenderTarget>()
        .cloned()
        .unwrap_or_default();
    let Some(renderer) = render_res.get_mut::<Renderer>() else {
        return;
    };
    if let Some(OverlayPassHook(pass)) = pending_overlay {
        renderer.set_overlay_pass(Some(pass));
    }
    let stats = renderer.render_frame(render_world, res, &target);
    let look_stats = renderer.look_stats();
    #[cfg(feature = "mesh3d")]
    let mesh3d_stats = renderer.mesh3d_stats();
    render_res.insert(stats);
    render_res.insert(look_stats);
    #[cfg(feature = "mesh3d")]
    render_res.insert(mesh3d_stats);
}

#[cfg(feature = "mesh3d")]
fn begin_world_2d_overlay_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    scene: &SceneTarget,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("world_2d_overlay_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: scene.color_view(),
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: scene.depth_view(),
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0),
                store: wgpu::StoreOp::Discard,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

#[cfg(feature = "mesh3d")]
fn encode_world_2d_overlay_pass(
    encoder: &mut wgpu::CommandEncoder,
    scene: &SceneTarget,
    sprites: &SpriteBatcher,
) -> u32 {
    let mut pass = begin_world_2d_overlay_pass(encoder, scene);
    let mut draws = sprites.draw_masks(&mut pass, false);
    draws += sprites.draw(&mut pass);
    draws
}

#[cfg(feature = "mesh3d")]
fn encode_world_2d_overlay_pass_split(
    encoder: &mut wgpu::CommandEncoder,
    scene: &SceneTarget,
    sprites: &SpriteBatcher,
    between: impl FnOnce(&mut wgpu::RenderPass<'_>) -> u32,
) -> u32 {
    let mut pass = begin_world_2d_overlay_pass(encoder, scene);
    let mut draws = sprites.draw_masks(&mut pass, false);
    let split = sprites.split_batch();
    draws += sprites.draw_batches(&mut pass, 0..split);
    draws += between(&mut pass);
    draws + sprites.draw_batches(&mut pass, split..usize::MAX)
}

// A target can fail before the first mesh pass exists. Keep the last
// rejection on this renderer, even for that first attempted frame.
#[cfg(feature = "mesh3d")]
struct NativeCameraState {
    msaa4: crate::Msaa4Support,
    last_error: Option<&'static str>,
}

#[cfg(feature = "mesh3d")]
impl NativeCameraState {
    fn new(gpu: &GpuContext) -> Self {
        Self {
            msaa4: crate::msaa4_support(&gpu.adapter, &gpu.device),
            last_error: None,
        }
    }
}

#[cfg(feature = "mesh3d")]
impl Renderer {
    fn draw_sprite_overlay(&mut self, encoder: &mut wgpu::CommandEncoder, native: bool) -> u32 {
        let scene = self.scene.current();
        if native {
            // Straight-alpha sprites accumulate premultiplied colour and coverage
            // in the pixel canvas. Empty texels must leave the 3D image alone.
            return encode_world_2d_pass(encoder, scene, &self.sprites, Color::TRANSPARENT);
        }
        match self.look.shadow.as_ref().filter(|s| s.has_work()) {
            Some(shadow) => {
                let mask = shadow.encode_mask(encoder, &self.sprites);
                self.look.stats.shadow_draws = mask + 1;
                self.look.stats.extra_passes += 1;
                mask + encode_world_2d_overlay_pass_split(encoder, scene, &self.sprites, |pass| {
                    shadow.encode_resolve(pass)
                })
            }
            None => encode_world_2d_overlay_pass(encoder, scene, &self.sprites),
        }
    }

    fn filter_3d_look(
        mut active: ActiveLook,
        lights: &[crate::look::ExtractedLight],
        has_3d: bool,
        native_overlay: bool,
    ) -> (ActiveLook, &[crate::look::ExtractedLight]) {
        if has_3d {
            // A 3D lamp is already shaded on the mesh. Only explicitly authored
            // overlay glows may reach PostLights on a native frame.
            active.lights &= native_overlay;
            active.fog = false;
            (active, &[])
        } else {
            (active, lights)
        }
    }

    fn reject_native_frame(
        &mut self,
        error: crate::mesh3d::NativeTargetError,
        format: wgpu::TextureFormat,
    ) -> RenderFrameStats {
        self.mesh3d.unselected = Default::default();
        if let Some(state) = &mut self.mesh3d.state {
            state.reset_inactive_frame(&self.gpu.device);
        }
        self.look.stats = Default::default();
        // Resolution may vary while resizing or even contain NaN. The
        // diagnostic code is stable and each frame still returns its details.
        if self.native_camera.last_error.replace(error.code) != Some(error.code) {
            log::error!("{error}");
        }
        RenderFrameStats {
            backend: Some(self.gpu.backend()),
            output_size: error.output,
            output_format: Some(format),
            native_target_error: Some(error),
            ..Default::default()
        }
    }

    fn prepare_scene3d(
        mesh3d: &mut Frame3d,
        gpu: &GpuContext,
        scene_target: &SceneTarget,
        render_world: &Resources,
        native_plan: Option<crate::mesh3d::NativePlan>,
        clear_color: Color,
        assets: &AssetServer,
    ) {
        mesh3d.unselected = Default::default();
        if let Some(scene) = render_world.get::<crate::mesh3d::ExtractedScene3d>() {
            let state = mesh3d
                .state
                .get_or_insert_with(|| crate::mesh3d::Mesh3dState::new(gpu));
            if let Some(plan) = native_plan {
                state.prepare_native(gpu, scene, plan, clear_color, assets);
            } else {
                state.prepare(gpu, scene, scene_target, clear_color, assets);
            }
        } else {
            if let Some(state) = mesh3d.state.as_mut() {
                state.reset_inactive_frame(&gpu.device);
            }
            mesh3d.unselected = render_world
                .get::<crate::mesh3d::ExtractionReport3d>()
                .copied()
                .unwrap_or_default();
        }
    }

    /// Nominal bytes of the textures a 3D frame holds: native colour and depth, shadow atlas,
    /// grade copy, post target and bloom. Leaves out the pixel scene canvas, the 2D shadow
    /// mask, uploaded art and driver padding.
    #[doc(hidden)]
    pub fn frame_target_bytes_3d(&self) -> u64 {
        self.mesh3d
            .state
            .as_ref()
            .map_or(0, crate::mesh3d::Mesh3dState::target_bytes)
            + self.look.target_bytes()
    }

    /// Drops the 3D pass and the look stack with every texture they hold, for a 3D preview whose
    /// frame panicked half way. Nothing is drawn or created here. The next frame builds both again.
    #[doc(hidden)]
    pub fn drop_frame_passes(&mut self) {
        self.mesh3d = Frame3d::default();
        self.look = LookPasses::default();
    }

    #[doc(hidden)]
    pub fn has_resident_shadow_atlas_3d(&self) -> bool {
        self.mesh3d
            .state
            .as_ref()
            .is_some_and(crate::mesh3d::Mesh3dState::has_resident_shadow_atlas)
    }

    #[doc(hidden)]
    pub fn shadow_bind_group_uses_fallback_3d(&self) -> bool {
        self.mesh3d
            .state
            .as_ref()
            .is_none_or(crate::mesh3d::Mesh3dState::shadow_bind_group_uses_fallback)
    }

    #[doc(hidden)]
    pub fn unplannable_shadow_warning_count_3d(&self) -> u32 {
        self.mesh3d.state.as_ref().map_or(
            0,
            crate::mesh3d::Mesh3dState::unplannable_shadow_warning_count,
        )
    }

    #[doc(hidden)]
    pub fn shadow_frame_bind_group_generation_3d(&self) -> u64 {
        self.mesh3d.state.as_ref().map_or(
            0,
            crate::mesh3d::Mesh3dState::shadow_frame_bind_group_generation,
        )
    }
}

// Keep the key audit available even on the first frame of a world with no
// eligible camera. Such a world must not allocate a GPU pipeline.
#[cfg(feature = "mesh3d")]
#[derive(Default)]
struct Frame3d {
    state: Option<crate::mesh3d::Mesh3dState>,
    unselected: crate::mesh3d::ExtractionReport3d,
}

// Frame diagnostics and readback accessors live outside the draw sequence.
impl Renderer {
    /// Surface acquisition and device loss can bypass preparation altogether.
    /// Clear the last report without touching a lost device or evicting targets.
    #[cfg(feature = "mesh3d")]
    #[inline]
    fn skipped_frame(&mut self) -> RenderFrameStats {
        self.look.stats = Default::default();
        self.mesh3d.unselected = Default::default();
        if let Some(state) = self.mesh3d.state.as_mut() {
            state.discard_stats();
        }
        RenderFrameStats::default()
    }

    /// The low-resolution scene target of the last frame (the zoom step's cached target while
    /// a zoom step is drawn).
    pub fn scene_target(&self) -> &SceneTarget {
        self.scene.current()
    }

    /// The scene-size cache after the last frame (tests and diagnostics).
    #[doc(hidden)]
    pub fn scene_cache_stats(&self) -> SceneCacheStats {
        let sizes = self.scene.sizes();
        let mut slots = [None; 4];
        slots[..SCENE_SLOTS].copy_from_slice(&sizes);
        SceneCacheStats {
            slots,
            current: self.scene.current_index(),
            allocations: self.scene.allocations()
                + self
                    .composites
                    .iter()
                    .map(CompositePass::allocations)
                    .sum::<u64>()
                + self.look.slot_allocations(),
        }
    }

    /// What the look did last frame.
    pub fn look_stats(&self) -> LookFrameStats {
        self.look.stats
    }

    /// Bytes in resident World2d packed occlusion maps and their shared depth
    /// attachments, excluding driver allocation overhead. Zero outside Lit.
    pub fn proxy_occlusion_texture_bytes(&self) -> u64 {
        self.look.occlusion.as_ref().map_or(
            0,
            crate::lighting::occlusion_pass::OcclusionPass::texture_bytes,
        )
    }

    /// Last frame's packed World2d light-space map, its world rectangle, shadow
    /// offset per unit height and directional light entity id. The RG and BA
    /// pairs are little-endian 16-bit height (1/16 px) and group id.
    pub fn proxy_occlusion_map(
        &self,
        index: usize,
    ) -> Option<(crate::lighting::cpu::IRect, glam::Vec2, u64, &wgpu::Texture)> {
        self.look.occlusion.as_ref()?.texture(index)
    }

    /// The R8 shadow mask of the last frame that drew shadows (tests).
    pub fn shadow_mask(&self) -> Option<&wgpu::Texture> {
        self.look.shadow.as_ref().and_then(ShadowPass::mask_texture)
    }

    /// The native-resolution intermediate, once allocated (tests).
    pub fn post_target(&self) -> Option<&PostTarget> {
        self.look.post.target()
    }

    #[doc(hidden)]
    pub fn bloom_level0(&self) -> Option<&wgpu::Texture> {
        self.look.post.bloom_level0()
    }

    /// The sprite batcher (instances and batches of the last frame).
    pub fn sprite_batcher(&self) -> &SpriteBatcher {
        &self.sprites
    }

    /// UI canvas used by the last frame's `Ui` phase.
    pub fn ui_target(&self) -> Option<UiTarget> {
        self.ui_target
    }

    /// Four-sample support for the native 3D route on the current device.
    #[cfg(feature = "mesh3d")]
    pub fn msaa4_support(&self) -> crate::Msaa4Support {
        self.native_camera.msaa4
    }

    /// Per-frame counters, including the ordering audit if no authored camera was eligible.
    #[cfg(feature = "mesh3d")]
    pub fn mesh3d_stats(&self) -> crate::mesh3d::Mesh3dFrameStats {
        if self.mesh3d.unselected.authored {
            return crate::mesh3d::Mesh3dFrameStats {
                report: self.mesh3d.unselected,
                render_order_rejected: self.mesh3d.unselected.render_order_rejected,
                ..Default::default()
            };
        }
        self.mesh3d
            .state
            .as_ref()
            .map_or_else(Default::default, crate::mesh3d::Mesh3dState::stats)
    }
}

#[cfg(test)]
mod tests {
    use engine_core::ScalingMode;

    use super::*;

    #[cfg(feature = "mesh3d")]
    #[test]
    fn pending_or_failed_init_does_not_republish_the_last_3d_frame() {
        use crate::mesh3d::Mesh3dFrameStats;
        for init in [RendererInit::Pending(Arc::default()), RendererInit::Failed] {
            let mut output = Resources::default();
            output.insert(init);
            output.insert(RenderFrameStats {
                rendered: true,
                ..Default::default()
            });
            output.insert(LookFrameStats {
                graded: true,
                ..Default::default()
            });
            output.insert(Mesh3dFrameStats {
                active: true,
                shadow_caster_id: Some(8),
                ..Default::default()
            });
            render_system(&Resources::default(), &Resources::default(), &mut output);
            assert!(!output.get::<RenderFrameStats>().unwrap().rendered);
            assert_eq!(
                output.get::<Mesh3dFrameStats>(),
                Some(&Mesh3dFrameStats::default())
            );
            assert_eq!(
                output.get::<LookFrameStats>(),
                Some(&LookFrameStats::default())
            );
        }
    }

    fn expand(density: u32) -> ViewportConfig {
        ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            scene_density: density,
            ..ViewportConfig::default()
        }
    }

    fn zoom(steps: u32, max_ratio_milli: Option<u32>) -> ExtractedViewZoom {
        ExtractedViewZoom {
            steps,
            max_ratio_milli,
        }
    }

    /// The layout override: `base.zoomed(min(steps, allowed))`, with no extra clamp when the
    /// ratio is `None`, and the unzoomed frame whenever that equals the base layout.
    #[test]
    fn zoomed_layout_clamps_to_the_ratio_and_skips_identity() {
        // 4K, D 1: S 6; within 1.5 the steps are S' 7, 8, 9.
        let base = ViewportLayout::compute(&expand(1), UVec2::new(3840, 2160));
        assert_eq!(base.scale, 6);
        assert_eq!(
            zoomed_layout(&base, &zoom(2, None)),
            Some((base.zoomed(2), 2))
        );
        assert_eq!(
            zoomed_layout(&base, &zoom(5, Some(1500))),
            Some((base.zoomed(3), 3))
        );
        assert_eq!(
            zoomed_layout(&base, &zoom(40, None)),
            Some((base.zoomed(40), 40)),
            "None: no clamp below the renderer's own limit"
        );
        assert_eq!(
            zoomed_layout(&base, &zoom(u32::MAX, None)).unwrap().0.scale,
            48
        );
        assert_eq!(zoomed_layout(&base, &zoom(0, None)), None);
        assert_eq!(zoomed_layout(&base, &zoom(1, Some(1000))), None, "ratio 1");
        // 720p at D 2: S 2, the only step S' 4 is beyond 1.6, so the zoom is skipped.
        let hd = ViewportLayout::compute(&expand(2), UVec2::new(1280, 720));
        assert_eq!(zoomed_layout(&hd, &zoom(1, Some(1600))), None);
        assert_eq!(
            zoomed_layout(&hd, &zoom(1, None)).map(|(l, s)| (l.scale, s)),
            Some((4, 1))
        );
        // The fractional small-window fallback never zooms.
        let small = ViewportLayout::compute(&expand(1), UVec2::new(960, 540));
        assert!(small.is_fractional_upscale());
        assert_eq!(zoomed_layout(&small, &zoom(3, None)), None);
        // A layout whose aperture misses the surface draws unzoomed.
        let off = ViewportLayout {
            dst_origin: IVec2::new(5000, 0),
            ..base
        };
        assert_eq!(zoomed_layout(&off, &zoom(1, None)), None);
    }
}
