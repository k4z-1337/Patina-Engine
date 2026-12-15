//! The current renderer, `engine_render`, as games, examples and the exported player use it:
//! extracted sprites and view in, `Renderer::render_to_external` into an offscreen target.
//!
//! The sprite list is built once and handed in every frame, as the lean side's is: the ECS
//! extract that fills it in a game is not part of either measurement.

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedLight, ExtractedLights, ExtractedLook,
    ExtractedSprite, ExtractedSprites, ExtractedUi, ExtractedView, FrameGlobals, GpuContext,
    LightSettings, LookQuality, LookSettings, RenderFrameStats, RenderSettings, Renderer,
    SpriteRect, SpriteSortKey, UiQuad, read_texture_rgba8,
};
use glam::{IVec2, Mat2, UVec2, Vec2, Vec3};

use std::sync::{Arc, OnceLock};

use crate::report::Environment;
use crate::scene::Scene;
use crate::{Bench, Options};

/// `engine_render`'s `Renderer` with its resources and offscreen target.
pub struct Current {
    renderer: Renderer,
    render_world: Resources,
    res: Resources,
    texture: wgpu::Texture,
    target: ExternalTarget,
    last: RenderFrameStats,
    gpu_error: Arc<OnceLock<String>>,
    /// Sprites only (no lights, no UI): may be resized.
    plain: bool,
}

/// An `Rgba8Unorm` offscreen output of `size` and its external target.
fn output(renderer: &Renderer, size: UVec2) -> (wgpu::Texture, ExternalTarget) {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("render_bench_output"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target = ExternalTarget {
        view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        size,
        format,
    };
    (texture, target)
}

fn watch_errors(device: &wgpu::Device, error: Arc<OnceLock<String>>) {
    device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
        let _ = error.set(e.to_string());
    }));
}

impl Bench for Current {
    const RENDERER: &'static str = "current";
    type Device = GpuContext;

    fn device(timestamps: bool) -> Result<GpuContext, String> {
        // `engine_render` asks for timestamp queries only when built with its `profiling`
        // feature (this crate's `timestamps`), which also runs its own frame timer.
        if timestamps && !cfg!(feature = "timestamps") {
            return Err(
                "this render-bench-current was built without the `timestamps` feature, so its device asks for no timestamp queries; use render-bench-current-timed"
                    .to_owned(),
            );
        }
        GpuContext::new_headless_blocking(&RenderSettings {
            present_to_window: false,
            ..RenderSettings::default()
        })
        .map_err(|e| e.to_string())
    }

    fn new(gpu: GpuContext, scene: &Scene, options: &Options) -> Result<Self, String> {
        let [r, g, b, a] = scene.clear;
        let viewport = ViewportConfig {
            internal_size: UVec2::new(scene.width, scene.height),
            scaling_mode: ScalingMode::Letterbox,
            clear_color: Color::from_rgba8(r, g, b, a),
            ..ViewportConfig::default()
        };
        let mut assets = AssetServer::new("");
        let handles: Vec<Handle<ImageAsset>> = scene
            .images
            .iter()
            .map(|image| {
                assets.insert(ImageAsset {
                    width: image.width,
                    height: image.height,
                    rgba8: image.rgba8.clone(),
                })
            })
            .collect();
        let sprites = scene
            .sprites
            .iter()
            .map(|s| {
                let image = usize::try_from(s.image)
                    .ok()
                    .and_then(|i| handles.get(i))
                    .ok_or_else(|| format!("sprite {} names image {}", s.id, s.image))?;
                Ok(ExtractedSprite {
                    image: image.clone(),
                    source_rect: Some(SpriteRect::new(s.src[0], s.src[1], s.src[2], s.src[3])),
                    flip_x: false,
                    flip_y: false,
                    tint: Color::WHITE,
                    pivot: Vec2::ZERO,
                    palette: None,
                    // Whole pixels, far below f32's 2^24: exact.
                    #[allow(clippy::cast_precision_loss)]
                    translation: Vec3::new(s.pos[0] as f32, s.pos[1] as f32, 0.0),
                    linear: Mat2::IDENTITY,
                    sort_key: SpriteSortKey::new(RenderLayer(s.layer), None, s.sort_y),
                    stable_id: s.id,
                    mask_interaction: Default::default(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut render_world = Resources::new();
        if !scene.ui.is_empty() {
            // Solid fills stretch one white texel, as UI crates draw them.
            let white = assets.insert(ImageAsset::solid(1, 1, [255; 4]));
            let quads = scene
                .ui
                .iter()
                .map(|q| {
                    let (image, src) = match q.image {
                        None => (white.clone(), SpriteRect::new(0, 0, 1, 1)),
                        Some(i) => (
                            usize::try_from(i)
                                .ok()
                                .and_then(|i| handles.get(i))
                                .ok_or_else(|| format!("a UI quad names image {i}"))?
                                .clone(),
                            SpriteRect::new(q.src[0], q.src[1], q.src[2], q.src[3]),
                        ),
                    };
                    let [r, g, b, a] = q.tint;
                    let mut quad = UiQuad::new(image, src, IVec2::new(q.pos[0], q.pos[1]))
                        .with_size(UVec2::new(q.size[0], q.size[1]));
                    quad.tint = Color::from_rgba8(r, g, b, a);
                    Ok(quad)
                })
                .collect::<Result<Vec<_>, String>>()?;
            render_world.insert(ExtractedUi { quads, scale: None });
        }
        let mut res = Resources::new();
        res.insert(assets);
        render_world.insert(ExtractedSprites { sprites });
        if !scene.lights.is_empty() {
            // As a game with lit `PointLight2d`s: the look stack's additive PostLights pass.
            render_world.insert(ExtractedLights {
                lights: scene
                    .lights
                    .iter()
                    .map(|l| ExtractedLight {
                        // Whole pixels and small radii, far below f32's 2^24: exact.
                        #[allow(clippy::cast_precision_loss)]
                        position: Vec2::new(l.pos[0] as f32, l.pos[1] as f32),
                        color: [
                            f32::from(l.color[0]) / 255.0,
                            f32::from(l.color[1]) / 255.0,
                            f32::from(l.color[2]) / 255.0,
                            1.0,
                        ],
                        #[allow(clippy::cast_precision_loss)]
                        radius: l.radius as f32,
                        bands: l.bands,
                        cone: None,
                    })
                    .collect(),
            });
            render_world.insert(ExtractedLook {
                settings: LookSettings {
                    quality: LookQuality::Medium,
                    lights: LightSettings {
                        enabled: true,
                        intensity: 1.0,
                    },
                    ..LookSettings::default()
                },
                globals: FrameGlobals::default(),
                reduced_motion: false,
            });
        }
        // Whole sizes far below 2^24: exact. The view's top-left is world (0, 0).
        #[allow(clippy::cast_precision_loss)]
        let centre = Vec2::new(scene.width as f32 / 2.0, scene.height as f32 / 2.0);
        render_world.insert(ExtractedView {
            camera: ExtractedCamera {
                position: centre,
                zoom: 1,
            },
            viewport: viewport.clone(),
        });
        // Release builds log uncaptured errors, but a benchmark must never
        // report a fast empty frame after a validation failure.
        let gpu_error = Arc::new(OnceLock::new());
        watch_errors(&gpu.device, gpu_error.clone());
        let mut renderer = Renderer::new(gpu, None, &viewport);
        if options.table_mode == "bounded" {
            renderer.use_bounded_sprite_batches();
        }
        let (texture, target) = output(&renderer, UVec2::new(scene.width, scene.height));
        Ok(Self {
            renderer,
            render_world,
            res,
            texture,
            target,
            last: RenderFrameStats::default(),
            gpu_error,
            plain: scene.lights.is_empty() && scene.ui.is_empty(),
        })
    }

    fn frame(&mut self) -> Result<u32, String> {
        self.last = self
            .renderer
            .render_to_external(&self.render_world, &self.res, &self.target);
        if !self.last.rendered {
            return Err("engine_render skipped the frame".to_owned());
        }
        Ok(self.last.draw_calls)
    }

    fn wait_idle(&self) -> Result<(), String> {
        self.renderer
            .gpu()
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| format!("device poll: {e}"))?;
        self.gpu_error.get().map_or(Ok(()), |e| Err(e.clone()))
    }

    fn capture(&mut self) -> Result<Vec<u8>, String> {
        read_texture_rgba8(self.renderer.gpu(), &self.texture)
    }

    fn environment(&self) -> Environment {
        Environment::from_adapter(
            &self.renderer.gpu().adapter.get_info(),
            format!(
                "engine_render (scale {}, {})",
                self.last.scale,
                if self.renderer.sprite_batcher().using_texture_array() {
                    "binding array"
                } else {
                    "bounded"
                }
            ),
        )
    }

    fn gpu_memory(&self) -> (Option<(u64, u64)>, Option<u64>) {
        let report = self.renderer.gpu().device.generate_allocator_report();
        (
            report.map(|r| (r.total_allocated_bytes, r.total_reserved_bytes)),
            None,
        )
    }

    fn drawn(&self) -> u64 {
        u64::from(self.last.sprites.drawn)
    }

    fn raw(&self) -> (wgpu::Device, wgpu::Queue) {
        let gpu = self.renderer.gpu();
        (gpu.device.clone(), gpu.queue.clone())
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if !self.plain {
            return Err("resize is measured on sprite-only scenes".to_owned());
        }
        let size = UVec2::new(width, height);
        let view = self
            .render_world
            .get_mut::<ExtractedView>()
            .ok_or("no extracted view")?;
        view.viewport.internal_size = size;
        (self.texture, self.target) = output(&self.renderer, size);
        Ok(())
    }
}

impl Current {
    /// Destroy the actual device, wait for the callback, and replace the
    /// harness-owned output before allowing another frame.
    pub fn lose_and_recover_device(&mut self) -> Result<(), String> {
        let old = self.renderer.gpu().device.clone();
        old.destroy();
        self.wait_idle()?;
        if !self.renderer.is_device_lost() || self.frame().is_ok() {
            return Err("lost device was not detected or accepted a frame".into());
        }
        let viewport = &self
            .render_world
            .get::<ExtractedView>()
            .ok_or("no view")?
            .viewport;
        pollster::block_on(
            self.renderer
                .recreate_device(&RenderSettings::default(), viewport),
        )
        .map_err(|e| e.to_string())?;
        if self.renderer.is_device_lost() || old == self.renderer.gpu().device {
            return Err("replacement device unavailable".into());
        }
        watch_errors(&self.renderer.gpu().device, self.gpu_error.clone());
        (self.texture, self.target) = output(&self.renderer, self.target.size);
        Ok(())
    }
}
