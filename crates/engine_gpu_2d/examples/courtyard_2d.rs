//! Dual native + browser (`wasm32-unknown-unknown`) lit 2D courtyard proof rendered 100% through
//! `engine_gpu_2d` + `engine_gpu` with zero direct `wgpu` dependency.

use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy};
use engine_gpu_2d::{
    Camera2d, Layer2d, Lighting2dSettings, PointLight2d, Renderer2d, Renderer2dConfig, Sprite2d,
};

const W: u32 = 160;
const H: u32 = 90;

const FLOOR_A: [u8; 4] = [72, 92, 108, 255];
const FLOOR_B: [u8; 4] = [92, 114, 132, 255];
const HERO_CORAL: [u8; 4] = [232, 88, 72, 255];
const RANGER_GREEN: [u8; 4] = [56, 208, 116, 255];
const GUARD_AZURE: [u8; 4] = [64, 152, 240, 255];
const LANTERN_GOLD: [u8; 4] = [255, 210, 80, 180];

fn make_solid(c: [u8; 4]) -> Vec<u8> {
    let mut v = Vec::with_capacity(16);
    for _ in 0..4 {
        v.extend_from_slice(&c);
    }
    v
}

fn make_checker(a: [u8; 4], b: [u8; 4]) -> Vec<u8> {
    let mut v = Vec::with_capacity(16);
    v.extend_from_slice(&a);
    v.extend_from_slice(&b);
    v.extend_from_slice(&b);
    v.extend_from_slice(&a);
    v
}

fn build_scene(
    gpu: &mut GpuDevice,
) -> Result<(Renderer2d, Camera2d, Vec<Sprite2d>, Lighting2dSettings), engine_gpu::GpuError> {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            ..Renderer2dConfig::default()
        },
    )?;

    let tex_floor =
        renderer.register_rgba8_texture(gpu, "floor", 2, 2, &make_checker(FLOOR_A, FLOOR_B))?;
    let tex_hero = renderer.register_rgba8_texture(gpu, "hero", 2, 2, &make_solid(HERO_CORAL))?;
    let tex_ranger =
        renderer.register_rgba8_texture(gpu, "ranger", 2, 2, &make_solid(RANGER_GREEN))?;
    let tex_guard =
        renderer.register_rgba8_texture(gpu, "guard", 2, 2, &make_solid(GUARD_AZURE))?;
    let tex_lantern =
        renderer.register_rgba8_texture(gpu, "lantern", 2, 2, &make_solid(LANTERN_GOLD))?;

    let mut floor = Sprite2d::new(tex_floor, [16.0, 12.0], [128.0, 66.0]);
    floor.layer = Layer2d::GROUND;
    floor.blend = BlendMode::Opaque;

    let mut hero = Sprite2d::new(tex_hero, [44.0, 36.0], [20.0, 24.0]);
    hero.sort_y = 60.0;
    hero.stable_id = 1;

    let mut ranger = Sprite2d::new(tex_ranger, [54.0, 26.0], [20.0, 24.0]);
    ranger.sort_y = 50.0;
    ranger.stable_id = 2;

    let mut guard = Sprite2d::new(tex_guard, [118.0, 32.0], [18.0, 24.0]);
    guard.sort_y = 56.0;
    guard.stable_id = 3;

    let mut glow = Sprite2d::new(tex_lantern, [48.0, 40.0], [10.0, 10.0]);
    glow.layer = Layer2d::FX;
    glow.blend = BlendMode::Additive;
    glow.stable_id = 4;

    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let lighting = Lighting2dSettings {
        ambient_rgb: [0.22, 0.26, 0.36],
        lights: vec![PointLight2d::point(
            [54.0, 46.0],
            52.0,
            1.15,
            [1.0, 0.85, 0.60],
        )],
        occluders: Vec::new(),
    };
    Ok((
        renderer,
        camera,
        vec![floor, hero, ranger, guard, glow],
        lighting,
    ))
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let (mut renderer, camera, sprites, lighting) = build_scene(&mut gpu).expect("build_scene");
    let (tex, stats) = renderer
        .render(&mut gpu, &camera, &sprites, Some(&lighting))
        .expect("render");
    let pixels = gpu.readback_rgba8(tex).expect("readback");
    println!("stats: {stats:?}");
    if let Some(out) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out).expect("create PNG");
        let mut enc = png::Encoder::new(file, W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("header");
        w.write_image_data(&pixels).expect("pixels");
        println!("wrote 2D courtyard PNG to {out}");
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

        let (mut renderer, camera, sprites, lighting) = match build_scene(&mut gpu) {
            Ok(s) => s,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        let (out_tex, stats) = match renderer.render(&mut gpu, &camera, &sprites, Some(&lighting)) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, out_tex)
                .expect("present_to_surface");
            gpu.present(frame);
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
