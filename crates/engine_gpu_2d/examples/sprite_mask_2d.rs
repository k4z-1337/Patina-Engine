//! Dual native + browser (`wasm32-unknown-unknown`) 8-channel 2D hardware stencil `SpriteMask`
//! proof rendered 100% through `engine_gpu_2d` + `engine_gpu` with zero direct `wgpu` dependency.

use engine_gpu::{GpuDevice, NegotiationPolicy};
use engine_gpu_2d::{
    Camera2d, Layer2d, Renderer2d, Renderer2dConfig, Sprite2d, SpriteMask, SpriteMask2d,
    SpriteMaskInteraction, rasterize_masked_sprites_2d,
};

const W: u32 = 160;
const H: u32 = 90;
const CLEAR_RGBA: [u8; 4] = [16, 22, 34, 255];
const EMERALD_RGBA: [u8; 4] = [32, 212, 120, 255];
const CORAL_RGBA: [u8; 4] = [232, 84, 68, 255];
const AZURE_RGBA: [u8; 4] = [56, 156, 248, 255];

fn make_solid_2x2(c: [u8; 4]) -> Vec<u8> {
    c.repeat(4)
}

fn make_circle_mask_32() -> Vec<u8> {
    let mut out = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            #[allow(clippy::cast_precision_loss)]
            let dx = (x as f32 + 0.5) - 16.0;
            #[allow(clippy::cast_precision_loss)]
            let dy = (y as f32 + 0.5) - 16.0;
            let dist = (dx * dx + dy * dy).sqrt();
            // Strict cutoff 0.5 (`127 / 255 <= 0.5` discards; `240 / 255 > 0.5` writes stencil).
            let a = if dist <= 12.0 {
                240
            } else if dist <= 13.5 {
                127
            } else {
                0
            };
            out.extend_from_slice(&[255, 255, 255, a]);
        }
    }
    out
}

struct MaskScene {
    renderer: Renderer2d,
    camera: Camera2d,
    masks: Vec<SpriteMask2d>,
    sprites: Vec<Sprite2d>,
    circle_bytes: Vec<u8>,
    white_bytes: Vec<u8>,
    emerald_bytes: Vec<u8>,
    coral_bytes: Vec<u8>,
    azure_bytes: Vec<u8>,
    circle_slot: engine_gpu::TextureSlotHandle,
    white_slot: engine_gpu::TextureSlotHandle,
    emerald_slot: engine_gpu::TextureSlotHandle,
    coral_slot: engine_gpu::TextureSlotHandle,
    azure_slot: engine_gpu::TextureSlotHandle,
}

fn build_scene(gpu: &mut GpuDevice) -> Result<MaskScene, engine_gpu::GpuError> {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR_RGBA,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )?;

    let circle_bytes = make_circle_mask_32();
    let white_bytes = make_solid_2x2([255, 255, 255, 255]);
    let emerald_bytes = make_solid_2x2(EMERALD_RGBA);
    let coral_bytes = make_solid_2x2(CORAL_RGBA);
    let azure_bytes = make_solid_2x2(AZURE_RGBA);

    let circle_slot = renderer.register_rgba8_texture(gpu, "mask_circle", 32, 32, &circle_bytes)?;
    let white_slot = renderer.register_rgba8_texture(gpu, "mask_white", 2, 2, &white_bytes)?;
    let emerald_slot = renderer.register_rgba8_texture(gpu, "emerald", 2, 2, &emerald_bytes)?;
    let coral_slot = renderer.register_rgba8_texture(gpu, "coral", 2, 2, &coral_bytes)?;
    let azure_slot = renderer.register_rgba8_texture(gpu, "azure", 2, 2, &azure_bytes)?;

    // Channel 0: circular alpha-cutoff mask revealing emerald treasure inside.
    let mask_ch0 =
        SpriteMask2d::new(circle_slot, [14.0, 29.0], [32.0, 32.0], 0).with_alpha_cutoff(0.5);
    let mut emerald_in = Sprite2d::new(emerald_slot, [8.0, 16.0], [44.0, 58.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(0));
    emerald_in.stable_id = 1;

    // Channel 3: two overlapping window masks OR-ed together (`VisibleOutsideMask` punches both).
    let mask_ch3_a = SpriteMask2d::new(white_slot, [64.0, 26.0], [18.0, 18.0], 3);
    let mask_ch3_b = SpriteMask2d::new(white_slot, [76.0, 36.0], [18.0, 18.0], 3);
    let mut coral_out = Sprite2d::new(coral_slot, [58.0, 16.0], [48.0, 58.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_outside(3));
    coral_out.stable_id = 2;

    // Channel 7 (highest stencil bit 0x80): `draw_sprite = true` tinted gold badge clipping a
    // `Layer2d::UI` azure ribbon across layers.
    let mut badge_sp = Sprite2d::new(white_slot, [116.0, 24.0], [32.0, 42.0]);
    badge_sp.layer = Layer2d::GROUND;
    badge_sp.tint = [1.0, 0.82, 0.25, 1.0];
    badge_sp.stable_id = 3;
    let mask_ch7 = SpriteMask2d::from_sprite(badge_sp, SpriteMask::new(7).with_draw_sprite(true));

    let mut azure_ui = Sprite2d::new(azure_slot, [112.0, 38.0], [40.0, 14.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(7));
    azure_ui.layer = Layer2d::UI;
    azure_ui.stable_id = 4;

    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    Ok(MaskScene {
        renderer,
        camera,
        masks: vec![mask_ch0, mask_ch3_a, mask_ch3_b, mask_ch7],
        sprites: vec![emerald_in, coral_out, azure_ui],
        circle_bytes,
        white_bytes,
        emerald_bytes,
        coral_bytes,
        azure_bytes,
        circle_slot,
        white_slot,
        emerald_slot,
        coral_slot,
        azure_slot,
    })
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let mut scene = build_scene(&mut gpu).expect("build_scene");
    let (tex, stats) = scene
        .renderer
        .render_with_masks(&mut gpu, &scene.camera, &scene.masks, &scene.sprites, None)
        .expect("render_with_masks");
    let pixels = gpu.readback_rgba8(tex).expect("readback");
    let mut cpu = vec![0u8; usize::try_from(W * H * 4).unwrap()];
    rasterize_masked_sprites_2d(
        &scene.camera,
        CLEAR_RGBA,
        &scene.masks,
        &scene.sprites,
        |slot| {
            if slot == scene.circle_slot {
                Some((32, 32, &scene.circle_bytes))
            } else if slot == scene.white_slot {
                Some((2, 2, &scene.white_bytes))
            } else if slot == scene.emerald_slot {
                Some((2, 2, &scene.emerald_bytes))
            } else if slot == scene.coral_slot {
                Some((2, 2, &scene.coral_bytes))
            } else if slot == scene.azure_slot {
                Some((2, 2, &scene.azure_bytes))
            } else {
                None
            }
        },
        &mut cpu,
        W,
        H,
    );
    let exact = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!("stats: {stats:?} cpu_exact_pixels={exact}/{}", W * H);
    assert_eq!(stats.mask_count, 4);
    assert_eq!(stats.active_mask_channels, (1 << 0) | (1 << 3) | (1 << 7));
    if let Some(out) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out).expect("create PNG");
        let mut enc = png::Encoder::new(file, W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("header");
        w.write_image_data(&pixels).expect("pixels");
        println!("wrote 2D sprite mask PNG to {out}");
    }
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window().expect("window");
        let doc = window.document().expect("document");
        let canvas = doc
            .get_element_by_id("engine-canvas")
            .expect("#engine-canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("HtmlCanvasElement");
        let cw = W * 2;
        let ch = H * 2;
        canvas.set_width(cw);
        canvas.set_height(ch);

        let cfg = engine_gpu::SurfaceConfig {
            width: cw,
            height: ch,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) =
            match GpuDevice::new_for_canvas(canvas.clone(), &cfg, &NegotiationPolicy::default())
                .await
            {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                    return;
                }
            };

        let mut scene = match build_scene(&mut gpu) {
            Ok(s) => s,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        // Verify zero-cost unmasked frame before running 8-channel stencil frame.
        let (_, idle_stats) =
            match scene
                .renderer
                .render_with_masks(&mut gpu, &scene.camera, &[], &[], None)
            {
                Ok(res) => res,
                Err(err) => {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                    return;
                }
            };
        if idle_stats.mask_count != 0 || idle_stats.active_mask_channels != 0 {
            let _ = canvas.set_attribute("data-patina-gpu-error", "non-zero idle mask stats");
            return;
        }

        let (out_tex, stats) = match scene.renderer.render_with_masks(
            &mut gpu,
            &scene.camera,
            &scene.masks,
            &scene.sprites,
            None,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            scene
                .renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, out_tex)
                .expect("present_to_surface");
            gpu.present(frame);
        }

        let mut cpu = vec![0u8; usize::try_from(W * H * 4).unwrap()];
        rasterize_masked_sprites_2d(
            &scene.camera,
            CLEAR_RGBA,
            &scene.masks,
            &scene.sprites,
            |slot| {
                if slot == scene.circle_slot {
                    Some((32, 32, &scene.circle_bytes))
                } else if slot == scene.white_slot {
                    Some((2, 2, &scene.white_bytes))
                } else if slot == scene.emerald_slot {
                    Some((2, 2, &scene.emerald_bytes))
                } else if slot == scene.coral_slot {
                    Some((2, 2, &scene.coral_bytes))
                } else if slot == scene.azure_slot {
                    Some((2, 2, &scene.azure_bytes))
                } else {
                    None
                }
            },
            &mut cpu,
            W,
            H,
        );
        let chk = usize::try_from((45 * W + 30) * 4).unwrap();
        if cpu[chk..chk + 4] != EMERALD_RGBA {
            let _ = canvas.set_attribute(
                "data-patina-gpu-error",
                "wasm32 CPU stencil oracle mismatch",
            );
            return;
        }
        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let stats_json = serde_json::to_string(&stats).unwrap_or_default();
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-2d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        log::info!("{}", gpu.diagnostic_report().adapter_summary_line());
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}
