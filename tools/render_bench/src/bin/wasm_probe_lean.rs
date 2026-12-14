//! Wasm size probe for the lean renderer (hub #2970): what a game that draws sprites with
//! `engine_gpu_2d::Renderer2d` links, the renderer and its device layer, with the same `wgpu`
//! and `wasm-bindgen` glue as the current probe. Built for its size only, never run:
//!
//! ```text
//! cargo build -p render_bench --features lean --bin render-bench-wasm-probe-lean \
//!     --target wasm32-unknown-unknown --profile wasm-release
//! ```

#[cfg(target_family = "wasm")]
fn main() {
    wasm_bindgen_futures::spawn_local(async {
        let _ = draw().await;
    });
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    eprintln!("render-bench-wasm-probe-lean is built for wasm32 only, to measure its size");
}

/// Creates the device and renderer, uploads two images and draws one frame of two sprites.
#[cfg(target_family = "wasm")]
async fn draw() -> Result<(), String> {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::camera::Camera2d;
    use engine_gpu_2d::renderer::{Renderer2d, Renderer2dConfig, Sprite2d};
    use engine_gpu_2d::sort_key::RenderLayer2d;

    let mut gpu = GpuDevice::new_headless(&NegotiationPolicy::default())
        .await
        .map_err(|e| e.to_string())?;
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 320,
            height: 180,
            clear_rgba8: [18, 22, 32, 255],
            include_lighting_feature: false,
            max_sprites_per_frame: 2,
            ..Renderer2dConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut sprites = Vec::new();
    for (i, rgba) in [[200u8, 80, 60, 255], [60, 120, 200, 255]]
        .into_iter()
        .enumerate()
    {
        let slot = renderer
            .register_rgba8_texture(&mut gpu, "probe_image", 16, 16, &rgba.repeat(256))
            .map_err(|e| e.to_string())?;
        let x = if i == 0 { 10.0 } else { 40.0 };
        let mut sprite = Sprite2d::new(slot, [x, 20.0], [16.0, 16.0]);
        sprite.render_layer = Some(RenderLayer2d(0));
        sprite.sort_y = 36.0;
        sprite.stable_id = u64::from(i == 1) + 1;
        sprites.push(sprite);
    }
    let camera = Camera2d {
        center: [160.0, 90.0],
        viewport_px: [320, 180],
        snap_to_texels: true,
    };
    renderer
        .render(&mut gpu, &camera, &sprites, None)
        .map(|_| ())
        .map_err(|e| e.to_string())
}
