//! Wasm size probe for the current renderer (hub #2970): what a game that draws sprites with
//! `engine_render` links, the renderer and its device layer, with the same `wgpu` and
//! `wasm-bindgen` glue as the lean probe. Built for its size only, never run:
//!
//! ```text
//! cargo build -p render_bench --features current --bin render-bench-wasm-probe-current \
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
    eprintln!("render-bench-wasm-probe-current is built for wasm32 only, to measure its size");
}

/// Creates the device and renderer, uploads two images and draws one frame of two sprites.
#[cfg(target_family = "wasm")]
async fn draw() -> Result<(), String> {
    use engine_assets::{AssetServer, ImageAsset};
    use engine_core::{Color, RenderLayer, Resources, ViewportConfig};
    use engine_render::{
        ExternalTarget, ExtractedCamera, ExtractedSprite, ExtractedSprites, ExtractedView,
        GpuContext, RenderSettings, Renderer, SpriteRect, SpriteSortKey,
    };
    use glam::{Mat2, UVec2, Vec2, Vec3};

    let gpu = GpuContext::new_headless(&RenderSettings {
        present_to_window: false,
        ..RenderSettings::default()
    })
    .await
    .map_err(|e| e.to_string())?;
    let size = UVec2::new(320, 180);
    let viewport = ViewportConfig {
        internal_size: size,
        ..ViewportConfig::default()
    };
    let mut assets = AssetServer::new("");
    let sprites = [[200, 80, 60, 255], [60, 120, 200, 255]]
        .into_iter()
        .enumerate()
        .map(|(i, rgba)| {
            let image = assets.insert(ImageAsset::solid(16, 16, rgba));
            let x = if i == 0 { 10.0 } else { 40.0 };
            ExtractedSprite {
                image,
                source_rect: Some(SpriteRect::new(0, 0, 16, 16)),
                flip_x: false,
                flip_y: false,
                tint: Color::WHITE,
                pivot: Vec2::ZERO,
                palette: None,
                translation: Vec3::new(x, 20.0, 0.0),
                linear: Mat2::IDENTITY,
                sort_key: SpriteSortKey::new(RenderLayer(0), None, 36.0),
                stable_id: u64::from(i == 1) + 1,
                mask_interaction: Default::default(),
            }
        })
        .collect();
    let mut res = Resources::new();
    res.insert(assets);
    let mut render_world = Resources::new();
    render_world.insert(ExtractedSprites { sprites });
    render_world.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(160.0, 90.0),
            zoom: 1,
        },
        viewport: viewport.clone(),
    });
    let mut renderer = Renderer::new(gpu, None, &viewport);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("probe_output"),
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
    let stats = renderer.render_to_external(&render_world, &res, &target);
    stats
        .rendered
        .then_some(())
        .ok_or_else(|| "skipped".to_owned())
}
