//! The lean renderer, `engine_gpu_2d::Renderer2d`, through its public API: images registered as
//! RGBA8 texture slots, sprites as `Sprite2d`, one `render` per frame into its own target.
//!
//! Lights go through `apply_post_lights_2d`, lean's additive PostLights pass, onto the frame.
//!
//! `--table-mode bounded` asks for `ResourceTableMode::WebGpuBounded` (one draw per texture run,
//! as the current renderer batches); `native` takes the adapter's mode, which may merge textures
//! into one draw with binding arrays.

use engine_gpu::{
    GpuDevice, GpuError, NegotiationPolicy, ResourceTableMode, TextureDesc, TextureFormat,
    TextureHandle, TextureUsage,
};
use engine_gpu_2d::camera::Camera2d;
use engine_gpu_2d::composite::ViewportConfig2d;
use engine_gpu_2d::renderer::{FrameStats2d, Renderer2d, Renderer2dConfig, Sprite2d};
use engine_gpu_2d::sort_key::RenderLayer2d;
use engine_gpu_2d::{
    ExtractedPostLight2d, ExtractedUi2d, LightInstance2d, PostViewUniform2d, UiLayer2dPass,
    UiQuad2d, UiTarget2d, build_post_light_instances_2d,
};

use engine_gpu_2d::lit_pass2d::MAX_LIT_INSTANCES_2D;
use engine_gpu_2d::post_lights_resolve2d::MAX_POST_LIGHTS_2D;
use engine_gpu_2d::ui_pass::MAX_UI_QUADS_PER_FRAME_2D;

use crate::report::{Environment, RendererLimits};
use crate::scene::Scene;
use crate::{Bench, Options, scene_refused};

/// `Renderer2d` with its device, camera and sprites.
pub struct Lean {
    gpu: GpuDevice,
    renderer: Renderer2d,
    camera: Camera2d,
    sprites: Vec<Sprite2d>,
    output: Option<TextureHandle>,
    last: Option<FrameStats2d>,
    lights: Vec<ExtractedPostLight2d>,
    post_view: PostViewUniform2d,
    instances: Vec<LightInstance2d>,
    /// The UI pass, its target and quads, when the scene has UI.
    ui: Option<(UiLayer2dPass, UiTarget2d, ExtractedUi2d)>,
}

impl Bench for Lean {
    const RENDERER: &'static str = "lean";
    type Device = GpuDevice;

    fn device(timestamps: bool) -> Result<GpuDevice, String> {
        let policy = NegotiationPolicy {
            request_timestamps: timestamps,
            ..NegotiationPolicy::default()
        };
        GpuDevice::new_headless_blocking(&policy).map_err(|e| e.to_string())
    }

    fn new(mut gpu: GpuDevice, scene: &Scene, options: &Options) -> Result<Self, String> {
        let sprite_count = u32::try_from(scene.sprites.len())
            .map_err(|_| "too many sprites for one frame".to_owned())?;
        let mut renderer = Renderer2d::new(
            &mut gpu,
            Renderer2dConfig {
                width: scene.width,
                height: scene.height,
                clear_rgba8: scene.clear,
                force_table_mode: (options.table_mode == "bounded")
                    .then_some(ResourceTableMode::WebGpuBounded),
                include_lighting_feature: false,
                max_sprites_per_frame: sprite_count.max(1),
            },
        )
        .map_err(|e| format!("Renderer2d::new: {e}"))?;
        let mut slots = Vec::with_capacity(scene.images.len());
        for (i, image) in scene.images.iter().enumerate() {
            let slot = renderer
                .register_rgba8_texture(
                    &mut gpu,
                    &format!("bench_image_{i}"),
                    image.width,
                    image.height,
                    &image.rgba8,
                )
                .map_err(|e| {
                    let message = format!("registering image {i} of {}: {e}", scene.images.len());
                    // Lean's own typed capacity errors are its refusal; anything else is not.
                    if matches!(
                        e,
                        GpuError::PoolExhausted { .. } | GpuError::SizeOutOfBounds { .. }
                    ) {
                        scene_refused(message)
                    } else {
                        message
                    }
                })?;
            slots.push((slot, image.width, image.height));
        }
        let sprites = scene
            .sprites
            .iter()
            .map(|s| {
                let &(slot, w, h) = usize::try_from(s.image)
                    .ok()
                    .and_then(|i| slots.get(i))
                    .ok_or_else(|| format!("sprite {} names image {}", s.id, s.image))?;
                // Whole pixels and texel counts far below f32's 2^24: exact.
                #[allow(clippy::cast_precision_loss)]
                let (pos, size, uv) = (
                    [s.pos[0] as f32, s.pos[1] as f32],
                    [s.src[2] as f32, s.src[3] as f32],
                    [
                        s.src[0] as f32 / w as f32,
                        s.src[1] as f32 / h as f32,
                        (s.src[0] + s.src[2]) as f32 / w as f32,
                        (s.src[1] + s.src[3]) as f32 / h as f32,
                    ],
                );
                let mut sprite = Sprite2d::new(slot, pos, size);
                sprite.uv_rect = uv;
                sprite.render_layer = Some(RenderLayer2d(s.layer));
                sprite.sort_y = s.sort_y;
                sprite.stable_id = s.id;
                Ok(sprite)
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Whole sizes far below 2^24: exact. The view's top-left is world (0, 0).
        #[allow(clippy::cast_precision_loss)]
        let camera = Camera2d {
            center: [scene.width as f32 / 2.0, scene.height as f32 / 2.0],
            viewport_px: [scene.width, scene.height],
            snap_to_texels: true,
        };
        let lights: Vec<ExtractedPostLight2d> = scene
            .lights
            .iter()
            .map(|l| ExtractedPostLight2d {
                // Whole pixels and small radii, far below f32's 2^24: exact.
                #[allow(clippy::cast_precision_loss)]
                position: [l.pos[0] as f32, l.pos[1] as f32],
                #[allow(clippy::cast_precision_loss)]
                radius: l.radius as f32,
                bands: l.bands,
                color: [
                    f32::from(l.color[0]) / 255.0,
                    f32::from(l.color[1]) / 255.0,
                    f32::from(l.color[2]) / 255.0,
                ],
            })
            .collect();
        let size = [
            i32::try_from(scene.width).map_err(|_| "width")?,
            i32::try_from(scene.height).map_err(|_| "height")?,
        ];
        // The frame is the whole output at scale 1; the scene target's origin is the view's
        // top-left texel less its 1-texel margin, as `engine_render`'s `SceneView`.
        #[allow(clippy::cast_precision_loss)]
        let (w, h) = (scene.width as f32, scene.height as f32);
        let post_view = PostViewUniform2d {
            surface_size: [w, h],
            px_per_logical: [1.0, 1.0],
            dst_origin: [0, 0],
            dst_size: size,
            shift: [0, 0],
            texel_upscale: 1,
            zoom: 1.0,
            scene_origin: [-1.0, -1.0],
            sub_texel_frac: [0.0, 0.0],
            scene_size: [w, h],
            _pad: [0.0; 2],
            globals: [0.0; 4],
        };
        let ui = if scene.ui.is_empty() {
            None
        } else {
            Some(ui_layer(&mut gpu, scene)?)
        };
        Ok(Self {
            gpu,
            renderer,
            camera,
            sprites,
            output: None,
            last: None,
            ui,
            instances: Vec::with_capacity(lights.len()),
            lights,
            post_view,
        })
    }

    fn frame(&mut self) -> Result<u32, String> {
        let (output, stats) = self
            .renderer
            .render(&mut self.gpu, &self.camera, &self.sprites, None)
            .map_err(|e| format!("Renderer2d::render: {e}"))?;
        self.output = Some(output);
        self.last = Some(stats);
        let mut draws = stats.total_draw_calls();
        if !self.lights.is_empty() {
            // As the current renderer, the instances are built from the lights every frame.
            build_post_light_instances_2d(&self.lights, 1.0, &self.post_view, &mut self.instances);
            let lit = self
                .renderer
                .apply_post_lights_2d(&mut self.gpu, output, &self.post_view, &self.instances)
                .map_err(|e| format!("Renderer2d::apply_post_lights_2d: {e}"))?;
            // It returns the lights drawn, all in one instanced draw.
            draws = draws.saturating_add(u32::from(lit > 0));
        }
        if let Some((pass, target, quads)) = &mut self.ui {
            pass.begin_frame(&mut self.gpu);
            let mut enc = self.gpu.create_encoder("render_bench_ui");
            let stats = pass
                .encode_to_texture(
                    &mut self.gpu,
                    &mut enc,
                    target,
                    quads,
                    output,
                    TextureFormat::Rgba8Unorm,
                )
                .map_err(|e| format!("UiLayer2dPass::encode_to_texture: {e}"))?;
            self.gpu
                .try_submit(enc)
                .map_err(|e| format!("UI submit: {e}"))?;
            draws = draws.saturating_add(stats.draw_calls);
        }
        Ok(draws)
    }

    fn wait_idle(&self) -> Result<(), String> {
        self.gpu
            .raw_wgpu()
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| format!("device poll: {e}"))
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if !self.lights.is_empty() || self.ui.is_some() {
            return Err("resize is measured on sprite-only scenes".to_owned());
        }
        self.renderer
            .resize(&mut self.gpu, width, height)
            .map_err(|e| format!("Renderer2d::resize: {e}"))?;
        self.camera.viewport_px = [width, height];
        self.output = None;
        Ok(())
    }

    fn capture(&mut self) -> Result<Vec<u8>, String> {
        let output = self.output.ok_or("no frame rendered yet")?;
        self.gpu
            .readback_rgba8_canonical(output, 0)
            .map(|image| image.rgba8)
            .map_err(|e| format!("readback: {e}"))
    }

    fn environment(&self) -> Environment {
        let caps = self.gpu.capabilities();
        Environment::from_adapter(
            &self.gpu.raw_wgpu().adapter.get_info(),
            format!(
                "engine_gpu_2d ({:?}, table mode {:?} -> {:?})",
                caps.tier,
                caps.resource_table_mode,
                self.last.map(|s| s.table_mode)
            ),
        )
    }

    fn gpu_memory(&self) -> (Option<(u64, u64)>, Option<u64>) {
        let report = self.gpu.raw_wgpu().device.generate_allocator_report();
        (
            report.map(|r| (r.total_allocated_bytes, r.total_reserved_bytes)),
            Some(self.gpu.memory_stats().total_live_vram_bytes()),
        )
    }

    fn drawn(&self) -> u64 {
        self.last.map_or(0, |s| u64::from(s.sprite_count))
    }

    fn raw(&self) -> (wgpu::Device, wgpu::Queue) {
        let raw = self.gpu.raw_wgpu();
        (raw.device.clone(), raw.queue.clone())
    }

    fn limits(&self) -> Option<RendererLimits> {
        Some(RendererLimits {
            post_lights: u64::try_from(MAX_POST_LIGHTS_2D).unwrap_or(u64::MAX),
            lit_instances: u64::try_from(MAX_LIT_INSTANCES_2D).unwrap_or(u64::MAX),
            ui_quads: u64::from(MAX_UI_QUADS_PER_FRAME_2D),
        })
    }
}

impl Lean {
    /// Loses the device on purpose (`simulate_device_loss`) and recreates it with its resources
    /// (`recreate_device_blocking`), as lean recovers from a real loss. The current renderer has
    /// no such path: it recovers a lost surface, never a lost device.
    pub fn lose_and_recover_device(&mut self) -> Result<(), String> {
        self.gpu.simulate_device_loss();
        self.gpu
            .recreate_device_blocking()
            .map(|_| ())
            .map_err(|e| format!("recreate_device_blocking: {e}"))?;
        self.output = None;
        Ok(())
    }
}

/// Lean's UI layer for `scene.ui`: the images UI quads name uploaded as plain textures (the UI
/// pass samples textures, not `Renderer2d` slots), solid fills on its built-in white texel.
fn ui_layer(
    gpu: &mut GpuDevice,
    scene: &Scene,
) -> Result<(UiLayer2dPass, UiTarget2d, ExtractedUi2d), String> {
    let pass = UiLayer2dPass::new(gpu).map_err(|e| format!("UiLayer2dPass::new: {e}"))?;
    let target = UiTarget2d::compute(
        &ViewportConfig2d {
            internal_size_px: [scene.width, scene.height],
            ..ViewportConfig2d::default()
        },
        [scene.width, scene.height],
    );
    let mut textures: Vec<Option<TextureHandle>> = vec![None; scene.images.len()];
    let mut quads = ExtractedUi2d::new();
    for q in &scene.ui {
        let [r, g, b, a] = q.tint.map(|c| f32::from(c) / 255.0);
        // Whole pixels and texel counts far below f32's 2^24: exact.
        #[allow(clippy::cast_precision_loss)]
        let rect = [
            q.pos[0] as f32,
            q.pos[1] as f32,
            q.size[0] as f32,
            q.size[1] as f32,
        ];
        let quad = match q.image {
            None => UiQuad2d::solid(rect, [r, g, b, a]),
            Some(i) => {
                let index = usize::try_from(i).map_err(|_| "image index")?;
                let image = scene
                    .images
                    .get(index)
                    .ok_or_else(|| format!("a UI quad names image {i}"))?;
                let texture = match textures[index] {
                    Some(t) => t,
                    None => {
                        let t = gpu
                            .create_texture(&TextureDesc {
                                label: format!("bench_ui_image_{i}"),
                                width: image.width,
                                height: image.height,
                                format: TextureFormat::Rgba8Unorm,
                                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                                ..TextureDesc::default()
                            })
                            .map_err(|e| format!("UI texture {i}: {e}"))?;
                        gpu.write_texture_2d(t, &image.rgba8)
                            .map_err(|e| format!("UI texture {i}: {e}"))?;
                        textures[index] = Some(t);
                        t
                    }
                };
                #[allow(clippy::cast_precision_loss)]
                let (w, h) = (image.width as f32, image.height as f32);
                #[allow(clippy::cast_precision_loss)]
                let uv = [
                    q.src[0] as f32 / w,
                    q.src[1] as f32 / h,
                    (q.src[0] + q.src[2]) as f32 / w,
                    (q.src[1] + q.src[3]) as f32 / h,
                ];
                UiQuad2d::textured(texture, rect, uv, [r, g, b, a])
            }
        };
        quads.push(quad);
    }
    Ok((pass, target, quads))
}
