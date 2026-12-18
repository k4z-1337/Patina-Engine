//! GPU readback test: a 9-slice panel (tiled edges, stretched centre) built by the UI tree and
//! drawn through `engine_render`'s `Ui` phase must produce exact pixels at UI scale 2, on a
//! plain and an sRGB output.
//!
//! Ignored by default because CI may have no GPU. Run with:
//! `ENGINE_GPU_TESTS=1 cargo test -p engine_ui --test gpu_ui`
#![cfg(not(target_family = "wasm"))]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{Color, Resources, ScalingMode, ViewportConfig};
use engine_render::wgpu;
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedUi, ExtractedView, GpuContext, RenderSettings,
    Renderer, UiQuad, read_texture_rgba8,
};
use engine_text::Fonts;
use engine_ui::{Node, UiContext, UiInput, UiSettings, UiTheme, UiTree};
use glam::UVec2;

type Rgba = [u8; 4];

const CLEAR: Rgba = [10, 20, 30, 255];
const LOGICAL: UVec2 = UVec2::new(64, 40);
const SCALE: u32 = 2;

/// 9x9 frame with 3 px borders: four distinct corners, a two-colour pattern along each edge
/// (so tiling is visible) and a three-stripe centre (so stretching is visible).
fn frame_image() -> ImageAsset {
    let corner = [
        [200, 0, 0, 255],
        [0, 200, 0, 255],
        [0, 0, 200, 255],
        [200, 200, 0, 255],
    ];
    let (a, b): (Rgba, Rgba) = ([40, 40, 60, 255], [240, 230, 210, 255]);
    let centre = [
        [250, 245, 230, 255],
        [230, 220, 200, 255],
        [210, 200, 180, 255],
    ];
    let mut rgba8 = Vec::with_capacity(9 * 9 * 4);
    for y in 0..9 {
        for x in 0..9 {
            let c: Rgba = match (x / 3, y / 3) {
                (0, 0) => corner[0],
                (2, 0) => corner[1],
                (0, 2) => corner[2],
                (2, 2) => corner[3],
                (1, 1) => centre[(x - 3) as usize],
                (1, _) => {
                    if (x + y) % 2 == 0 {
                        a
                    } else {
                        b
                    }
                }
                _ => {
                    if (x * 3 + y) % 2 == 0 {
                        a
                    } else {
                        b
                    }
                }
            };
            rgba8.extend_from_slice(&c);
        }
    }
    ImageAsset {
        width: 9,
        height: 9,
        rgba8,
    }
}

/// CPU reference of the UI canvas: nearest sampling at pixel centres, tint, straight-alpha
/// blending over transparent black (premultiplied result), as the GPU does.
fn rasterize(quads: &[UiQuad], assets: &AssetServer, size: UVec2) -> Vec<[f32; 4]> {
    let mut canvas = vec![[0.0f32; 4]; (size.x * size.y) as usize];
    for q in quads {
        let image = assets.get(&q.image).expect("quad image");
        let src = q.source.expect("explicit source");
        for dy in 0..q.size.y {
            for dx in 0..q.size.x {
                let (px, py) = (q.position.x + dx as i32, q.position.y + dy as i32);
                if px < 0 || py < 0 || px >= size.x as i32 || py >= size.y as i32 {
                    continue;
                }
                let sx = src.x + ((dx as f32 + 0.5) * src.width as f32 / q.size.x as f32) as u32;
                let sy = src.y + ((dy as f32 + 0.5) * src.height as f32 / q.size.y as f32) as u32;
                let i = ((sy * image.width + sx) * 4) as usize;
                let t = q.tint.to_array();
                let c: [f32; 4] =
                    std::array::from_fn(|k| f32::from(image.rgba8[i + k]) / 255.0 * t[k]);
                if c[3] <= 0.0 {
                    continue;
                }
                let d = &mut canvas[(py as u32 * size.x + px as u32) as usize];
                for k in 0..3 {
                    d[k] = c[k] * c[3] + d[k] * (1.0 - c[3]);
                }
                d[3] = c[3] + d[3] * (1.0 - c[3]);
            }
        }
    }
    canvas
}

fn expected_output(canvas: &[[f32; 4]], out: UVec2, bgra: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((out.x * out.y * 4) as usize);
    for y in 0..out.y {
        for x in 0..out.x {
            let (ux, uy) = (x / SCALE, y / SCALE);
            let mut c = if ux < LOGICAL.x && uy < LOGICAL.y {
                let p = canvas[(uy * LOGICAL.x + ux) as usize];
                if p[3] > 0.0 {
                    [p[0], p[1], p[2], 1.0].map(|v| (v * 255.0).round() as u8)
                } else {
                    CLEAR
                }
            } else {
                CLEAR
            };
            if bgra {
                c.swap(0, 2);
            }
            bytes.extend_from_slice(&c);
        }
    }
    bytes
}

fn viewport() -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        clear_color: Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]),
        ..ViewportConfig::default()
    }
}

/// Fails closed on the backend CI asked for: a set `PATINA_EXPECT_GPU_BACKEND` must name the
/// adapter wgpu picked, or this readback would pass on the wrong driver.
fn expect_backend(info: &wgpu::AdapterInfo) {
    let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") else {
        return;
    };
    // A set variable always demands a backend; a blank one would otherwise pass anywhere.
    let expected = raw
        .to_str()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            panic!("PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it")
        });
    assert!(
        info.backend.to_str().eq_ignore_ascii_case(expected),
        "PATINA_EXPECT_GPU_BACKEND={expected:?} but wgpu picked {:?} ({}, driver {} {}); set WGPU_BACKEND={} so only that backend is enumerated",
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        expected
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn nine_slice_panel_renders_exact_pixels_in_the_ui_layer() {
    let mut assets = AssetServer::new("");
    let mut theme = UiTheme::from_json(
        r#"{
            "slices": { "frame": { "image": "frame", "rect": [0, 0, 9, 9], "border": 3, "edges": "tile", "center": "stretch" } },
            "panels": { "panel": { "slice": "frame" } }
        }"#,
    )
    .unwrap();
    theme.set_image("frame", assets.insert(frame_image()));
    theme.prepare(&mut assets, None);

    // 20x13 panel at (5, 4): middle runs of 14 x 7 px tile the 3 px edge segments.
    let mut tree = UiTree::new();
    tree.add_root(Node::panel("panel").size_px(20, 13).offset(5, 4));
    let mut canvas = tree.canvas();
    canvas.size = LOGICAL;
    canvas.scale = SCALE;
    tree.set_canvas(canvas);
    let fonts = Fonts::new();
    let settings = UiSettings::default();
    tree.update(
        0.0,
        &UiInput::default(),
        &UiContext {
            theme: &theme,
            fonts: &fonts,
            assets: Some(&assets),
            settings: &settings,
        },
    );
    let quads = tree.draw_list().to_vec();
    // 4 corners + 5 top + 5 bottom + 3 left + 3 right + 1 centre.
    assert_eq!(quads.len(), 21);
    let reference = rasterize(&quads, &assets, LOGICAL);

    // Hand-checked pixels: top-left corner, the tiled top edge repeating every 3 px, and the
    // stretched centre stripes.
    let ui =
        |x: u32, y: u32| reference[(y * LOGICAL.x + x) as usize].map(|v| (v * 255.0).round() as u8);
    assert_eq!(ui(5, 4), [200, 0, 0, 255]);
    assert_eq!(ui(8, 4), ui(11, 4));
    assert_eq!(ui(9, 4), ui(12, 4));
    assert_ne!(ui(8, 4), ui(9, 4));
    assert_eq!(ui(8, 7), [250, 245, 230, 255]); // centre column 0 covers 14 / 3 px
    assert_eq!(ui(21, 7), [210, 200, 180, 255]);
    assert_eq!(ui(4, 4), [0, 0, 0, 0]);

    let gpu = GpuContext::new_headless_blocking(&RenderSettings::default())
        .expect("a GPU adapter is required for ENGINE_GPU_TESTS");
    let info = gpu.adapter.get_info();
    eprintln!("gpu_ui on {:?}", info.backend);
    expect_backend(&info);
    let mut res = Resources::new();
    res.insert(assets);
    let mut render_world = Resources::new();
    render_world.insert(ExtractedView {
        camera: ExtractedCamera {
            position: LOGICAL.as_vec2() * 0.5,
            zoom: 1,
        },
        viewport: viewport(),
    });
    render_world.insert(ExtractedUi {
        quads,
        scale: Some(SCALE),
    });
    let mut renderer = Renderer::new(gpu, None, &viewport());
    let out = LOGICAL * SCALE;
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let texture = renderer
            .gpu()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gpu_ui_output"),
                size: wgpu::Extent3d {
                    width: out.x,
                    height: out.y,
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
            size: out,
            format,
        };
        let stats = renderer.render_to_external(&render_world, &res, &target);
        assert!(stats.rendered);
        assert_eq!(stats.ui.drawn, 21);
        assert_eq!(renderer.ui_target().unwrap().scale, SCALE);
        let actual = read_texture_rgba8(renderer.gpu(), &texture).unwrap();
        let bgra = format == wgpu::TextureFormat::Bgra8UnormSrgb;
        let expected = expected_output(&reference, out, bgra);
        for (i, (a, e)) in actual.chunks(4).zip(expected.chunks(4)).enumerate() {
            let (x, y) = (i as u32 % out.x, i as u32 / out.x);
            assert_eq!(a, e, "{format:?} output pixel ({x}, {y})");
        }
    }
}
