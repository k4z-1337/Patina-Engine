//! GPU readback test: a line of BMFont text with kerning and a 1 px drop shadow, drawn as UI
//! quads through `engine_render`'s `Ui` phase at UI scale 3, must produce exact pixels.
//!
//! Ignored by default because CI may have no GPU. Run with:
//! `ENGINE_GPU_TESTS=1 cargo test -p engine_text --test gpu_text`
#![cfg(not(target_family = "wasm"))]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{Color, Resources, ScalingMode, ViewportConfig};
use engine_render::wgpu;
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedUi, ExtractedView, GpuContext, RenderSettings,
    Renderer, UiQuad, read_texture_rgba8,
};
use engine_text::{BmFont, Font, LayoutOptions, TextDrawStyle, TextShadow};
use glam::{IVec2, UVec2};

type Rgba = [u8; 4];

const CLEAR: Rgba = [10, 20, 30, 255];
const TEXT: Rgba = [250, 200, 100, 255];
const SHADOW: Rgba = [20, 10, 40, 255];
const LOGICAL: UVec2 = UVec2::new(40, 16);
const SCALE: u32 = 3;

const FNT: &str = "info face=\"test\" size=7\n\
common lineHeight=7 base=5 scaleW=8 scaleH=5 pages=1\n\
page id=0 file=\"glyphs.png\"\n\
char id=65 x=0 y=0 width=3 height=5 xoffset=0 yoffset=1 xadvance=4 page=0\n\
char id=66 x=4 y=0 width=3 height=5 xoffset=0 yoffset=1 xadvance=4 page=0\n\
char id=32 x=0 y=0 width=0 height=0 xoffset=0 yoffset=0 xadvance=2 page=0\n\
kerning first=65 second=66 amount=-1\n";

const A: [&str; 5] = [".#.", "#.#", "###", "#.#", "#.#"];
const B: [&str; 5] = ["##.", "#.#", "##.", "#.#", "##."];

/// White glyph pixels on transparent texels (fonts are white so the tint is exact).
fn page() -> ImageAsset {
    let mut rgba8 = vec![0u8; 8 * 5 * 4];
    for (glyph, x0) in [(A, 0usize), (B, 4)] {
        for (y, row) in glyph.iter().enumerate() {
            for (x, c) in row.chars().enumerate() {
                if c == '#' {
                    let i = (y * 8 + x0 + x) * 4;
                    rgba8[i..i + 4].copy_from_slice(&[255; 4]);
                }
            }
        }
    }
    ImageAsset {
        width: 8,
        height: 5,
        rgba8,
    }
}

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

fn rgba(c: Rgba) -> Color {
    Color::from_rgba8(c[0], c[1], c[2], c[3])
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
fn text_line_with_shadow_renders_exact_pixels() {
    let mut assets = AssetServer::new("");
    let metrics = BmFont::parse(FNT).unwrap();
    let font = Font::new(metrics, vec![assets.insert(page())]);
    let layout = font.layout_plain(
        "AB A",
        &LayoutOptions {
            color: rgba(TEXT),
            ..LayoutOptions::default()
        },
    );
    // A at 0, B kerned to 3, space advances 2 from 7, A at 9.
    let xs: Vec<i32> = layout.glyphs.iter().map(|g| g.position.x).collect();
    assert_eq!(xs, vec![0, 3, 9]);
    let style = TextDrawStyle {
        shadow: Some(TextShadow::one_pixel(rgba(SHADOW))),
        scale: 1,
    };
    let mut quads = Vec::new();
    font.push_ui_quads(&layout, IVec2::new(3, 2), &style, None, &mut quads);
    assert_eq!(quads.len(), 6);

    let reference = rasterize(&quads, &assets, LOGICAL);
    let ui =
        |x: u32, y: u32| reference[(y * LOGICAL.x + x) as usize].map(|v| (v * 255.0).round() as u8);
    assert_eq!(ui(4, 3), TEXT); // A's top pixel
    assert_eq!(ui(3, 3), [0; 4]); // a hole in the glyph, no shadow under it
    assert_eq!(ui(4, 8), SHADOW); // under A's bottom-left pixel
    assert_eq!(ui(6, 5), TEXT); // B covers A's shadow: shadows are all drawn first

    let gpu = GpuContext::new_headless_blocking(&RenderSettings::default())
        .expect("a GPU adapter is required for ENGINE_GPU_TESTS");
    let info = gpu.adapter.get_info();
    eprintln!("gpu_text on {:?}", info.backend);
    expect_backend(&info);
    let viewport = ViewportConfig {
        internal_size: LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        clear_color: rgba(CLEAR),
        ..ViewportConfig::default()
    };
    let mut res = Resources::new();
    res.insert(assets);
    let mut render_world = Resources::new();
    render_world.insert(ExtractedView {
        camera: ExtractedCamera {
            position: LOGICAL.as_vec2() * 0.5,
            zoom: 1,
        },
        viewport: viewport.clone(),
    });
    render_world.insert(ExtractedUi {
        quads,
        scale: Some(SCALE),
    });
    let mut renderer = Renderer::new(gpu, None, &viewport);
    let out = LOGICAL * SCALE;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_text_output"),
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
    assert_eq!(stats.ui.drawn, 6);
    let actual = read_texture_rgba8(renderer.gpu(), &texture).unwrap();
    for (i, a) in actual.chunks(4).enumerate() {
        let (x, y) = (i as u32 % out.x, i as u32 / out.x);
        let p = reference[((y / SCALE) * LOGICAL.x + x / SCALE) as usize];
        let want = if p[3] > 0.0 {
            [p[0], p[1], p[2], 1.0].map(|v| (v * 255.0).round() as u8)
        } else {
            CLEAR
        };
        assert_eq!(a, want, "output pixel ({x}, {y})");
    }
}

#[cfg(feature = "modern-text")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn msdf_world_matches_hinted_ui_coverage_and_preserves_counters() {
    use engine_core::{Transform, World};
    use engine_text::modern::{FontStack, ShapeStyle};
    use engine_text::modern_atlas::{GlyphAtlas, GlyphMode, ModernText2d, extract_modern_text2d};
    use glam::Vec2;

    let mut assets = AssetServer::new("");
    let mut fonts = FontStack::new(
        "en",
        &["Patina Demo Latin"],
        [include_bytes!("../../../testdata/fonts/modern/latin.ttf").to_vec()],
    )
    .unwrap();
    let shaped = fonts
        .shape(
            "A",
            ShapeStyle {
                font_size: 48.,
                line_height: 56.,
                ..Default::default()
            },
        )
        .unwrap();
    let mut atlas = GlyphAtlas::new(128, 2).unwrap();
    let distance = atlas
        .prepare(&mut fonts, &shaped, GlyphMode::Msdf, &mut assets)
        .unwrap();
    let hinted = atlas
        .prepare(&mut fonts, &shaped, GlyphMode::Raster, &mut assets)
        .unwrap();
    assert_eq!(distance.glyphs[0].mode, GlyphMode::Msdf);
    assert_eq!(hinted.glyphs[0].mode, GlyphMode::Raster);
    let size = UVec2::new(128, 64);
    let viewport = ViewportConfig {
        internal_size: size,
        clear_color: Color::BLACK,
        ..Default::default()
    };
    let mut render = Resources::new();
    render.insert(ExtractedView {
        camera: ExtractedCamera {
            position: size.as_vec2() * 0.5,
            zoom: 1,
        },
        viewport: viewport.clone(),
    });
    let mut world = World::new();
    world.spawn((
        ModernText2d {
            layout: distance,
            scale: 1.,
            tint: Color::WHITE,
        },
        Transform::from_xy(10., 0.),
    ));
    let mut res = Resources::new();
    res.insert(assets);
    extract_modern_text2d(&world, &res, &mut render);
    let mut quads = Vec::new();
    hinted.push_ui(&mut quads, Vec2::new(74., 0.), 1., Color::WHITE);
    render.insert(ExtractedUi {
        quads,
        scale: Some(1),
    });
    let gpu = GpuContext::new_headless_blocking(&RenderSettings::default()).unwrap();
    let info = gpu.adapter.get_info();
    let backend = info.backend;
    expect_backend(&info);
    let mut renderer = Renderer::new(gpu, None, &viewport);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("modern_text_readback"),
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
        view: texture.create_view(&Default::default()),
        size,
        format,
    };
    assert!(renderer.render_to_external(&render, &res, &target).rendered);
    let rgba = read_texture_rgba8(renderer.gpu(), &texture).unwrap();
    let mut intersection = 0;
    let mut union = 0;
    let mut antialias = 0;
    for y in 0..size.y {
        for x in 0..64 {
            let offset = ((y * size.x + x) * 4) as usize;
            let msdf = rgba[offset];
            let raster = rgba[offset + 64 * 4];
            intersection += u32::from(msdf > 127 && raster > 127);
            union += u32::from(msdf > 127 || raster > 127);
            antialias += u32::from(msdf > 12 && msdf < 244);
        }
    }
    eprintln!(
        "modern text on {backend:?}: intersection {intersection}, union {union}, outline antialias pixels {antialias}"
    );
    assert!(
        intersection > 150 && intersection * 100 > union * 90,
        "world/UI glyph silhouette mismatch"
    );
    assert!(antialias > 24, "unfiltered outline edge");
}
