//! GPU readback suite for the native-resolution post stack (`T-135` M5: `PostTarget`, `PostLights`,
//! `PostBloom`, fused `PostFog` resolve, and `Ui` ordering).
#![cfg(not(target_family = "wasm"))]

use std::collections::HashMap;
use std::time::Instant;

use engine_assets::{AssetEvent, AssetServer, Handle, ImageAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::{
    BloomSettings, ExternalTarget, ExtractedCamera, ExtractedLight, ExtractedLights, ExtractedLook,
    ExtractedSprite, ExtractedSprites, ExtractedUi, ExtractedView, FogSettings, FrameGlobals,
    GpuContext, LightSettings, LookQuality, LookSettings, OutputPlan, PostViewUniform,
    RenderFrameStats, RenderTarget, Renderer, SceneView, SpriteRect, SpriteSortKey, UiQuad,
    VignetteSettings, bloom_anchor, bloom_blur_cpu, bloom_bright_cpu, bloom_level_sizes,
    bloom_sample_cpu, fog_density_cpu, fog_noise_value, light_band, post_logical_px_from_edge,
    post_scene_texel, post_texel_to_pixel, post_texel_to_world, post_visible_rect,
    read_texture_rgba8, sub_pixel_shift, vignette_alpha,
};
use glam::{IVec2, Mat2, UVec2, Vec2, Vec3};

type Rgba = [u8; 4];

const CLEAR: Rgba = [10, 20, 30, 255];
const R: Rgba = [255, 0, 0, 255];
const G: Rgba = [0, 255, 0, 255];
const B: Rgba = [0, 0, 255, 255];
const W: Rgba = [255, 255, 255, 255];
const T: Rgba = [0, 0, 0, 0];
const Y: Rgba = [255, 255, 0, 255];
const MAGENTA: Rgba = [255, 0, 255, 255];
const CYAN: Rgba = [0, 255, 255, 255];
const ORANGE: Rgba = [255, 128, 0, 255];

const LOGICAL_HD: UVec2 = UVec2::new(640, 360);
const CAMERA_HD: Vec2 = Vec2::new(320.5, 180.25);

const TINY_LOGICAL: UVec2 = UVec2::new(64, 36);
const TINY_OUT: UVec2 = UVec2::new(200, 120); // x3 -> 192x108 at (4, 6) with bars

const FORMATS: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Bgra8Unorm,
    wgpu::TextureFormat::Rgba8UnormSrgb,
    wgpu::TextureFormat::Bgra8UnormSrgb,
];

mod common;

fn gpu() -> GpuContext {
    common::gpu()
}

fn image(width: u32, height: u32, texels: &[Rgba]) -> ImageAsset {
    ImageAsset {
        width,
        height,
        rgba8: texels.iter().flatten().copied().collect(),
    }
}

fn sprite(
    image: &Handle<ImageAsset>,
    x: f32,
    y: f32,
    layer: RenderLayer,
    id: u64,
) -> ExtractedSprite {
    ExtractedSprite {
        image: image.clone(),
        source_rect: None,
        flip_x: false,
        flip_y: false,
        tint: Color::WHITE,
        pivot: Vec2::ZERO,
        palette: None,
        translation: Vec3::new(x, y, 0.0),
        linear: Mat2::IDENTITY,
        sort_key: SpriteSortKey::new(layer, None, y),
        stable_id: id,
        mask_interaction: Default::default(),
    }
}

fn viewport_hd() -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL_HD,
        scaling_mode: ScalingMode::Letterbox,
        clear_color: Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]),
        ..ViewportConfig::default()
    }
}

fn tiny_viewport() -> ViewportConfig {
    ViewportConfig {
        internal_size: TINY_LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        clear_color: Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]),
        ..ViewportConfig::default()
    }
}

fn scene(assets: &mut AssetServer) -> (Vec<ExtractedSprite>, HashMap<(u32, u32), Rgba>) {
    let atlas = assets.insert(image(3, 2, &[R, G, B, W, T, Y]));
    let white = assets.insert(image(2, 2, &[W; 4]));
    let magenta = assets.insert(image(2, 2, &[MAGENTA; 4]));
    let cyan = assets.insert(image(2, 2, &[CYAN; 4]));
    let green = assets.insert(image(1, 1, &[G]));

    let whole = sprite(&atlas, 1.0, 1.0, RenderLayer::ACTORS, 1);
    let mut flipped = sprite(&atlas, 9.0, 1.0, RenderLayer::ACTORS, 2);
    flipped.source_rect = Some(SpriteRect::new(1, 0, 2, 2));
    flipped.flip_x = true;
    let mut orange = sprite(&white, 1.0, 5.0, RenderLayer::ACTORS, 3);
    orange.tint = Color::from_rgba8(255, 128, 0, 255);
    let magenta_behind = sprite(&magenta, 2.0, 4.0, RenderLayer::ACTORS, 4);
    let cyan_overhead = sprite(&cyan, 8.0, 5.0, RenderLayer::OVERHEAD, 5);
    let magenta_low_layer = sprite(&magenta, 9.0, 6.0, RenderLayer::ACTORS, 6);
    let in_margin = sprite(&green, -1.0, 0.0, RenderLayer::ACTORS, 7);
    let off_screen = sprite(&green, 1000.0, 1000.0, RenderLayer::ACTORS, 8);

    let sprites = vec![
        orange,
        magenta_behind,
        cyan_overhead,
        magenta_low_layer,
        flipped,
        whole,
        in_margin,
        off_screen,
    ];

    let mut expected = HashMap::new();
    let mut put = |x: u32, y: u32, c: Rgba| {
        expected.insert((x, y), c);
    };
    put(2, 2, R);
    put(3, 2, G);
    put(4, 2, B);
    put(2, 3, W);
    put(4, 3, Y);
    put(8, 2, B);
    put(9, 2, G);
    put(8, 3, Y);
    for (x, y) in [(3, 5), (4, 5), (4, 6)] {
        put(x, y, MAGENTA);
    }
    for (x, y) in [(2, 6), (3, 6), (2, 7), (3, 7)] {
        put(x, y, ORANGE);
    }
    for (x, y) in [(10, 7), (11, 7), (10, 8), (11, 8)] {
        put(x, y, MAGENTA);
    }
    for (x, y) in [(9, 6), (10, 6), (9, 7), (10, 7)] {
        put(x, y, CYAN);
    }
    put(0, 1, G);
    (sprites, expected)
}

fn output_texture(gpu: &GpuContext, size: UVec2, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_post_output"),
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
    })
}

fn pixel(data: &[u8], width: u32, x: u32, y: u32) -> Rgba {
    let i = ((y * width + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

fn assert_same(actual: &[u8], expected: &[u8], width: u32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (a, e)) in actual.chunks(4).zip(expected.chunks(4)).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        assert_eq!(a, e, "{label}: pixel ({x}, {y})");
    }
}

fn render_to(
    renderer: &mut Renderer,
    rw: &Resources,
    res: &Resources,
    size: UVec2,
    format: wgpu::TextureFormat,
) -> (RenderFrameStats, Vec<u8>) {
    let tex = output_texture(renderer.gpu(), size, format);
    let target = RenderTarget::External(ExternalTarget {
        view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size,
        format,
    });
    let stats = renderer.render_frame(rw, res, &target);
    let out = read_texture_rgba8(renderer.gpu(), &tex).expect("output readback");
    (stats, out)
}

fn post_view_for(vp: &ViewportConfig, out_size: UVec2, cam: Vec2, max_dim: u32) -> PostViewUniform {
    let plan = OutputPlan::new(vp, out_size, wgpu::TextureFormat::Rgba8Unorm, max_dim);
    let density = plan.layout.scene_density.max(1);
    let view = SceneView::new(cam, density, plan.layout.scene_size());
    let shift = plan
        .layout
        .texel_upscale()
        .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));
    PostViewUniform::new(&plan.layout, &view, shift, &FrameGlobals::default())
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn look_off_records_todays_frame() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let mut assets = AssetServer::new("");
    let ground = assets.insert(ImageAsset::solid(70, 42, [60, 120, 80, 255]));
    let mut res = Resources::new();
    res.insert(assets);
    let mut rw = Resources::new();
    rw.insert(ExtractedSprites {
        sprites: vec![sprite(&ground, -2.0, -2.0, RenderLayer::GROUND, 1)],
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(32.0, 18.0),
            zoom: 1,
        },
        viewport: vp.clone(),
    });

    let mut renderer = Renderer::new(gpu, None, &vp);
    let (base_stats, base_out) = render_to(
        &mut renderer,
        &rw,
        &res,
        TINY_OUT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert!(renderer.post_target().is_none());
    assert!(!renderer.look_stats().post_target_used);

    // Low + vignette (Medium-tier effect) must still not allocate or use PostTarget.
    rw.insert(ExtractedLook {
        settings: LookSettings {
            quality: LookQuality::Low,
            vignette: VignetteSettings {
                enabled: true,
                color: Color::from_rgba8(16, 22, 34, 255),
                edge_opacity: 42.0 / 255.0,
                width: 40.0,
            },
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });
    let (low_stats, low_out) = render_to(
        &mut renderer,
        &rw,
        &res,
        TINY_OUT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert!(renderer.post_target().is_none());
    assert!(!renderer.look_stats().post_target_used);
    assert_eq!(low_stats.draw_calls, base_stats.draw_calls);
    assert_same(&low_out, &base_out, TINY_OUT.x, "Low + vignette");
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn post_target_identity_matches_direct_composite() {
    let gpu = gpu();
    let vp = viewport_hd();
    let mut assets = AssetServer::new("");
    let (sprites, _) = scene(&mut assets);
    let mut res = Resources::new();
    res.insert(assets);
    let mut rw = Resources::new();
    rw.insert(ExtractedSprites { sprites });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: CAMERA_HD,
            zoom: 1,
        },
        viewport: vp.clone(),
    });

    let mut renderer = Renderer::new(gpu, None, &vp);
    let out_size = UVec2::new(1930, 1090);

    // 1. Integer Letterbox at 1930x1090 across all 4 formats: byte-exact!
    for format in FORMATS {
        rw.remove::<ExtractedLook>();
        let (_, direct) = render_to(&mut renderer, &rw, &res, out_size, format);
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::Off,
                debug_force_post_target: true,
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        let (_, forced) = render_to(&mut renderer, &rw, &res, out_size, format);
        assert!(renderer.look_stats().post_target_used);
        assert_same(
            &forced,
            &direct,
            out_size.x,
            &format!("integer PostTarget identity {format:?}"),
        );
    }

    // 2. Capped Expand at 960x540 (fractional 1.5x): byte-exact on Unorm, <= 1 LSB on *Srgb.
    let frac_vp = ViewportConfig {
        internal_size: LOGICAL_HD,
        scaling_mode: ScalingMode::Expand,
        min_view_size: Some(UVec2::new(568, 320)),
        max_view_size: Some(UVec2::new(880, 400)),
        sharp_upscale_below_scale: Some(2),
        clear_color: Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]),
        ..ViewportConfig::default()
    };
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: CAMERA_HD,
            zoom: 1,
        },
        viewport: frac_vp,
    });
    let small = UVec2::new(960, 540);
    for format in FORMATS {
        rw.remove::<ExtractedLook>();
        let (_, direct) = render_to(&mut renderer, &rw, &res, small, format);
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::Off,
                debug_force_post_target: true,
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        let (_, forced) = render_to(&mut renderer, &rw, &res, small, format);
        let srgb = matches!(
            format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        if !srgb {
            assert_same(
                &forced,
                &direct,
                small.x,
                &format!("fractional Unorm {format:?}"),
            );
        } else {
            for (i, (&a, &b)) in forced.iter().zip(&direct).enumerate() {
                assert!(
                    a.abs_diff(b) <= 1,
                    "fractional Srgb {format:?} byte {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn post_lights_bands_follow_art_texels() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let mut assets = AssetServer::new("");
    let grey = assets.insert(ImageAsset::solid(70, 42, [64, 64, 64, 255]));
    let mut res = Resources::new();
    res.insert(assets);

    let mut renderer = Renderer::new(gpu, None, &vp);
    let max_dim = renderer.gpu().max_texture_dimension();

    for cam in [Vec2::new(32.0, 18.0), Vec2::new(32.5, 18.25)] {
        let mut rw = Resources::new();
        rw.insert(ExtractedSprites {
            sprites: vec![sprite(&grey, -2.0, -2.0, RenderLayer::GROUND, 1)],
        });
        rw.insert(ExtractedView {
            camera: ExtractedCamera {
                position: cam,
                zoom: 1,
            },
            viewport: vp.clone(),
        });
        rw.insert(ExtractedLights {
            lights: vec![ExtractedLight {
                position: Vec2::new(20.5, 18.5), // snaps to (21, 19)
                color: [200.0 / 255.0, 100.0 / 255.0, 0.0, 1.0],
                radius: 12.0,
                bands: 4,
                cone: None,
            }],
        });
        rw.insert(ExtractedLook {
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

        let (_, out) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let post_bytes = read_texture_rgba8(
            renderer.gpu(),
            renderer.post_target().expect("post target").texture(),
        )
        .unwrap();
        assert_same(&out, &post_bytes, TINY_OUT.x, "lights only resolve==post");

        // Same device, format, light and camera. The debug flag forces the general
        // shader. Compare full readbacks in each format's own byte order, bars included.
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ] {
            let (stats, raw) = render_to(&mut renderer, &rw, &res, TINY_OUT, format);
            assert_eq!(renderer.look_stats().lights_drawn, 1);
            rw.get_mut::<ExtractedLook>()
                .unwrap()
                .settings
                .debug_force_post_target = true;
            let (forced_stats, full) = render_to(&mut renderer, &rw, &res, TINY_OUT, format);
            assert_eq!(stats.draw_calls, forced_stats.draw_calls);
            assert_same(&raw, &full, TINY_OUT.x, "raw vs forced lights resolve");

            // Catch a stale pipeline cached by format alone on an effect transition.
            let settings = &mut rw.get_mut::<ExtractedLook>().unwrap().settings;
            settings.debug_force_post_target = false;
            settings.vignette = VignetteSettings {
                enabled: true,
                edge_opacity: 1.0,
                ..VignetteSettings::default()
            };
            let (_, vignette) = render_to(&mut renderer, &rw, &res, TINY_OUT, format);
            assert!(raw != vignette, "missing vignette after raw lights resolve");
            rw.get_mut::<ExtractedLook>().unwrap().settings.vignette = VignetteSettings::default();
            let (_, again) = render_to(&mut renderer, &rw, &res, TINY_OUT, format);
            assert_same(&again, &raw, TINY_OUT.x, "return to raw lights resolve");
        }

        let u = post_view_for(&vp, TINY_OUT, cam, max_dim);
        let mut by_texel: HashMap<IVec2, Rgba> = HashMap::new();
        let mut lit_values: Vec<Rgba> = Vec::new();
        let snapped_center = Vec2::new(21.0, 19.0);

        for y in 0..TINY_OUT.y as i32 {
            for x in 0..TINY_OUT.x as i32 {
                let p = IVec2::new(x, y);
                let got = pixel(&post_bytes, TINY_OUT.x, x as u32, y as u32);
                if post_logical_px_from_edge(&u, p).is_none() {
                    assert_eq!(got, CLEAR, "bar pixel {p:?}");
                    continue;
                }
                let t = post_scene_texel(&u, p).floor().as_ivec2();
                if let Some(&prev) = by_texel.get(&t) {
                    assert_eq!(got, prev, "art block {t:?} not uniform at {p:?}");
                } else {
                    by_texel.insert(t, got);
                }

                let w = post_texel_to_world(&u, t.as_vec2() + Vec2::splat(0.5));
                let dist = w.distance(snapped_center);
                let band = light_band(dist, 12.0, 4);
                let want = [
                    (64 + (200.0 * band).round() as u32).min(255) as u8,
                    (64 + (100.0 * band).round() as u32).min(255) as u8,
                    64,
                    255,
                ];
                if dist > 13.0 {
                    assert_eq!(got, [64, 64, 64, 255], "beyond r+1 at {p:?}");
                } else {
                    for k in 0..3 {
                        assert!(
                            got[k].abs_diff(want[k]) <= 1,
                            "cam={cam:?} {p:?} ch {k}: got {got:?}, want {want:?}"
                        );
                    }
                    if band > 0.0 && !lit_values.contains(&got) {
                        lit_values.push(got);
                    }
                }
            }
        }
        assert_eq!(
            lit_values.len(),
            4,
            "expected 4 distinct lit values: {lit_values:?}"
        );
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn post_bloom_matches_cpu_mirror() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let cam = Vec2::new(32.0, 18.0);
    let mut assets = AssetServer::new("");
    let black = assets.insert(ImageAsset::solid(70, 42, [0, 0, 0, 255]));
    let white = assets.insert(ImageAsset::solid(6, 6, [255, 255, 255, 255]));
    let mut res = Resources::new();
    res.insert(assets);

    let mut rw = Resources::new();
    rw.insert(ExtractedSprites {
        sprites: vec![
            sprite(&black, -2.0, -2.0, RenderLayer::GROUND, 1),
            sprite(&white, 29.0, 15.0, RenderLayer::ACTORS, 2),
        ],
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: cam,
            zoom: 1,
        },
        viewport: vp.clone(),
    });
    rw.insert(ExtractedLook {
        settings: LookSettings {
            quality: LookQuality::High,
            bloom: BloomSettings {
                enabled: true,
                threshold: 0.5,
                intensity: 0.35,
                levels: 3,
                ..BloomSettings::default()
            },
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });

    let mut renderer = Renderer::new(gpu, None, &vp);
    let max_dim = renderer.gpu().max_texture_dimension();
    let (_, out) = render_to(
        &mut renderer,
        &rw,
        &res,
        TINY_OUT,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    assert!(renderer.bloom_level0().is_some());
    let post_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.post_target().unwrap().texture()).unwrap();

    let u = post_view_for(&vp, TINY_OUT, cam, max_dim);
    let (vis_lo, vis_hi) = post_visible_rect(&u);
    let scene_sz = renderer.scene_target().size();
    let sizes = bloom_level_sizes(scene_sz, 1, 3);
    let view = SceneView::new(cam, 1, TINY_LOGICAL);
    let anchor = bloom_anchor(view.target_origin_texels(), 1, 3);
    let l0 = bloom_bright_cpu(sizes[0], 1, anchor, 0.5, |t| {
        let p = post_texel_to_pixel(&u, t.as_vec2() + Vec2::splat(0.5))
            .floor()
            .as_ivec2();
        if p.cmplt(vis_lo).any() || p.cmpge(vis_hi).any() {
            return None;
        }
        let px = pixel(&post_bytes, TINY_OUT.x, p.x as u32, p.y as u32);
        Some([
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
        ])
    });
    let glow = bloom_blur_cpu(&l0, &sizes, 2.0, 0.5625, true);

    for y in 0..TINY_OUT.y as i32 {
        for x in 0..TINY_OUT.x as i32 {
            let p = IVec2::new(x, y);
            let got = pixel(&out, TINY_OUT.x, x as u32, y as u32);
            if post_logical_px_from_edge(&u, p).is_none() {
                assert_eq!(got, CLEAR, "bar pixel {p:?}");
                continue;
            }
            let base = pixel(&post_bytes, TINY_OUT.x, x as u32, y as u32);
            let s = post_scene_texel(&u, p);
            let l = s + anchor.as_vec2();
            let g = bloom_sample_cpu(&glow, sizes[0], l);
            for k in 0..3 {
                let want = ((f32::from(base[k]) / 255.0 + g[k] * 0.35).clamp(0.0, 1.0) * 255.0)
                    .round() as u8;
                assert!(
                    got[k].abs_diff(want) <= 2,
                    "bloom {p:?} ch {k}: got {got:?}, want {want}"
                );
                let added = got[k].saturating_sub(base[k]);
                assert!(added <= 90, "added glow {added} > 90 at {p:?}");
            }

            // Logical distance from the 6x6 white block at world (29..35, 15..21):
            let w = post_texel_to_world(&u, s.floor());
            let dx = (29.0 - w.x).max(0.0).max(w.x - 35.0);
            let dy = (15.0 - w.y).max(0.0).max(w.y - 21.0);
            if dx > 19.0 || dy > 19.0 {
                assert_eq!(
                    got,
                    [0, 0, 0, 255],
                    "glow leaked beyond 19 logical px at {p:?} (w={w:?})"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn post_bloom_is_anchored_to_world_texels() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let mut assets = AssetServer::new("");
    let black = assets.insert(ImageAsset::solid(120, 80, [0, 0, 0, 255]));
    let white = assets.insert(ImageAsset::solid(6, 6, [255, 255, 255, 255]));
    let mut res = Resources::new();
    res.insert(assets);

    let mut renderer = Renderer::new(gpu, None, &vp);
    let render_cam = |renderer: &mut Renderer, cam: Vec2| -> Vec<u8> {
        let mut rw = Resources::new();
        rw.insert(ExtractedSprites {
            sprites: vec![
                sprite(&black, -20.0, -20.0, RenderLayer::GROUND, 1),
                sprite(&white, 29.0, 15.0, RenderLayer::ACTORS, 2),
            ],
        });
        rw.insert(ExtractedView {
            camera: ExtractedCamera {
                position: cam,
                zoom: 1,
            },
            viewport: vp.clone(),
        });
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::High,
                bloom: BloomSettings {
                    enabled: true,
                    threshold: 0.5,
                    intensity: 0.35,
                    levels: 3,
                    ..BloomSettings::default()
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        render_to(
            renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        )
        .1
    };

    let base_cam = Vec2::new(32.0, 18.0);
    let base_out = render_cam(&mut renderer, base_cam);

    // Whole-texel camera moves of (1, 0), (3, 0), (4, 1) shift the glow on screen by -3 * delta_cam!
    for delta in [IVec2::new(1, 0), IVec2::new(3, 0), IVec2::new(4, 1)] {
        let moved_out = render_cam(&mut renderer, base_cam + delta.as_vec2());
        for wy in 8..28i32 {
            for wx in 20..44i32 {
                for sub_y in 0..3 {
                    for sub_x in 0..3 {
                        let p0 = IVec2::new(4 + wx * 3 + sub_x, 6 + wy * 3 + sub_y);
                        let pm = p0 - delta * 3;
                        let a = pixel(&base_out, TINY_OUT.x, p0.x as u32, p0.y as u32);
                        let b = pixel(&moved_out, TINY_OUT.x, pm.x as u32, pm.y as u32);
                        assert!(
                            a[0].abs_diff(b[0]) <= 1,
                            "delta={delta:?} world=({wx},{wy}) sub=({sub_x},{sub_y}): {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }

    // Sub-texel camera move (32.5, 18.25) -> shift = (2, 1) at x3: shifts output glow by -shift!
    let sub_out = render_cam(&mut renderer, Vec2::new(32.5, 18.25));
    let shift = IVec2::new(2, 1);
    for y in 20..95i32 {
        for x in 30..165i32 {
            let a = pixel(&base_out, TINY_OUT.x, x as u32, y as u32);
            let b = pixel(
                &sub_out,
                TINY_OUT.x,
                (x - shift.x) as u32,
                (y - shift.y) as u32,
            );
            assert!(
                a[0].abs_diff(b[0]) <= 1,
                "sub-texel shift at ({x},{y}): {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn post_fog_and_vignette_match_mirror() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let cam = Vec2::new(32.0, 18.0);
    let mut assets = AssetServer::new("");
    let white = assets.insert(ImageAsset::solid(70, 42, [255, 255, 255, 255]));
    let noise_img = fog_noise_value(16, 4, 11);
    let noise_h = assets.insert(noise_img.clone());
    let mut res = Resources::new();
    res.insert(assets);

    let mut renderer = Renderer::new(gpu, None, &vp);
    let max_dim = renderer.gpu().max_texture_dimension();
    let u = post_view_for(&vp, TINY_OUT, cam, max_dim);

    let base_rw = || {
        let mut rw = Resources::new();
        rw.insert(ExtractedSprites {
            sprites: vec![sprite(&white, -2.0, -2.0, RenderLayer::GROUND, 1)],
        });
        rw.insert(ExtractedView {
            camera: ExtractedCamera {
                position: cam,
                zoom: 1,
            },
            viewport: vp.clone(),
        });
        rw
    };

    // 1. Vignette only:
    {
        let mut rw = base_rw();
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::Medium,
                vignette: VignetteSettings {
                    enabled: true,
                    color: Color::from_rgba8(16, 22, 34, 255),
                    edge_opacity: 42.0 / 255.0,
                    width: 40.0,
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        let (_, out) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        // White edge pixel at (4, 60) -> ~(216, 217, 219):
        let edge_px = pixel(&out, TINY_OUT.x, 4, 60);
        for (got, want) in edge_px[..3].iter().zip([216u8, 217, 219]) {
            assert!(got.abs_diff(want) <= 1, "edge_px={edge_px:?}");
        }
        let vc = [16.0 / 255.0, 22.0 / 255.0, 34.0 / 255.0];
        for y in 0..TINY_OUT.y as i32 {
            for x in 0..TINY_OUT.x as i32 {
                let p = IVec2::new(x, y);
                let got = pixel(&out, TINY_OUT.x, x as u32, y as u32);
                let Some(edge) = post_logical_px_from_edge(&u, p) else {
                    assert_eq!(got, CLEAR);
                    continue;
                };
                let av = vignette_alpha(42.0 / 255.0, 40.0, edge);
                for k in 0..3 {
                    let want = ((1.0 * (1.0 - av) + vc[k] * av) * 255.0).round() as u8;
                    assert!(
                        got[k].abs_diff(want) <= 1,
                        "vignette {p:?}: {got:?} vs {want}"
                    );
                }
            }
        }
    }

    // 2. Flat fog (0.25, (200, 210, 230)):
    {
        let mut rw = base_rw();
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::Medium,
                fog: FogSettings {
                    enabled: true,
                    color: Color::from_rgba8(200, 210, 230, 255),
                    opacity: 0.25,
                    noise: None,
                    ..FogSettings::default()
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        let (_, out) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let want_rgb = [200u8, 210, 230]
            .map(|c| ((1.0 * 0.75 + (f32::from(c) / 255.0) * 0.25) * 255.0).round() as u8);
        for y in 0..TINY_OUT.y as i32 {
            for x in 0..TINY_OUT.x as i32 {
                let p = IVec2::new(x, y);
                let got = pixel(&out, TINY_OUT.x, x as u32, y as u32);
                if post_logical_px_from_edge(&u, p).is_none() {
                    assert_eq!(got, CLEAR);
                } else {
                    for k in 0..3 {
                        assert!(got[k].abs_diff(want_rgb[k]) <= 1);
                    }
                }
            }
        }
    }

    // Authored opacity survives an EnvironmentPlugin-only game. Installing the
    // simulator selects weather-scaled opacity, including a completely clear day.
    {
        use engine_core::{Atmosphere, Environment, WeatherState, World};

        let mut rw = base_rw();
        let mut settings = LookSettings {
            quality: LookQuality::Medium,
            ..Default::default()
        };
        settings.fog.enabled = true;
        settings.fog.opacity = 0.5;
        settings.fog.color = Color::BLACK;
        res.insert(settings);
        res.insert(Environment::default());
        for (density, expected) in [(None, 128u8), (Some(0.0), 255), (Some(0.5), 191)] {
            if let Some(density) = density {
                let mut weather = WeatherState::CLEAR;
                weather.fog_density = density;
                weather.fog_tint = Some([0, 255, 0]);
                res.get_mut::<Environment>().unwrap().set_weather(weather);
                res.insert(Atmosphere::stationary(weather));
            }
            engine_render::extract_look(&World::new(), &res, &mut rw);
            let (_, out) = render_to(
                &mut renderer,
                &rw,
                &res,
                TINY_OUT,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let p = pixel(&out, TINY_OUT.x, 30, 60);
            assert!(p[0].abs_diff(expected) <= 1, "{density:?} {p:?}");
            assert!(p[1].abs_diff(if density.is_some() { 255 } else { expected }) <= 1);
            assert_eq!(res.get::<LookSettings>().unwrap().fog.opacity, 0.5);
        }
    }

    // 3. Noise fog + constant per art block + reduced_motion freeze + Modified re-upload:
    {
        let mut rw = base_rw();
        let fog_look = |reduced_motion: bool, delta: f32| ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::Medium,
                fog: FogSettings {
                    enabled: true,
                    color: Color::from_rgba8(180, 200, 220, 255),
                    opacity: 0.4,
                    noise: Some(noise_h.clone()),
                    drift: Vec2::new(8.0, 4.0),
                    noise_world_px: 4.0,
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals {
                delta,
                ..FrameGlobals::default()
            },
            reduced_motion,
        };
        rw.insert(fog_look(false, 0.0));
        let (_, out0) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let fc = [180.0 / 255.0, 200.0 / 255.0, 220.0 / 255.0];
        let mut by_texel: HashMap<IVec2, Rgba> = HashMap::new();
        for y in 0..TINY_OUT.y as i32 {
            for x in 0..TINY_OUT.x as i32 {
                let p = IVec2::new(x, y);
                let got = pixel(&out0, TINY_OUT.x, x as u32, y as u32);
                if post_logical_px_from_edge(&u, p).is_none() {
                    assert_eq!(got, CLEAR);
                    continue;
                }
                let t = post_scene_texel(&u, p).floor().as_ivec2();
                if let Some(&prev) = by_texel.get(&t) {
                    assert_eq!(got, prev, "noise fog block {t:?} not uniform");
                } else {
                    by_texel.insert(t, got);
                }
                let w = post_texel_to_world(&u, t.as_vec2() + Vec2::splat(0.5));
                let af = 0.4 * fog_density_cpu(&noise_img, w, 4.0);
                for k in 0..3 {
                    let want = ((1.0 * (1.0 - af) + fc[k] * af) * 255.0).round() as u8;
                    assert!(
                        got[k].abs_diff(want) <= 1,
                        "noise fog {p:?}: {got:?} vs {want}"
                    );
                }
            }
        }

        // Reduced motion frames with non-zero delta stay byte-identical:
        rw.insert(fog_look(true, 0.5));
        let (_, rm1) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (_, rm2) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_same(&rm1, &out0, TINY_OUT.x, "reduced_motion frame 1");
        assert_same(&rm2, &rm1, TINY_OUT.x, "reduced_motion frame 2");

        // Re-uploading the noise asset via AssetEvent::Modified updates the rendered fog:
        if let Some(img) = res.get_mut::<AssetServer>().unwrap().get_mut(&noise_h) {
            img.rgba8.fill(0);
        }
        res.events_mut::<AssetEvent<ImageAsset>>()
            .send(AssetEvent::Modified(noise_h.clone()));
        let (_, zero_fog) = render_to(
            &mut renderer,
            &rw,
            &res,
            TINY_OUT,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_eq!(pixel(&zero_fog, TINY_OUT.x, 50, 50), [255, 255, 255, 255]);
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn ui_is_composited_after_the_post_stack() {
    let gpu = gpu();
    let vp = tiny_viewport();
    let mut assets = AssetServer::new("");
    let ground = assets.insert(ImageAsset::solid(70, 42, [80, 120, 90, 255]));
    let ui_color: Rgba = [250, 40, 120, 255];
    let ui_img = assets.insert(ImageAsset::solid(4, 4, ui_color));
    let mut res = Resources::new();
    res.insert(assets);

    let mut rw = Resources::new();
    rw.insert(ExtractedSprites {
        sprites: vec![sprite(&ground, -2.0, -2.0, RenderLayer::GROUND, 1)],
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(32.0, 18.0),
            zoom: 1,
        },
        viewport: vp.clone(),
    });
    rw.insert(ExtractedLook {
        settings: LookSettings {
            quality: LookQuality::High,
            fog: FogSettings {
                enabled: true,
                color: Color::from_rgba8(20, 30, 50, 255),
                opacity: 0.6,
                ..FogSettings::default()
            },
            vignette: VignetteSettings {
                enabled: true,
                color: Color::BLACK,
                edge_opacity: 0.8,
                width: 40.0,
            },
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });
    rw.insert(ExtractedUi {
        scale: Some(3),
        quads: vec![UiQuad::new(
            ui_img,
            SpriteRect::new(0, 0, 4, 4),
            IVec2::new(2, 2),
        )],
    });

    let mut renderer = Renderer::new(gpu, None, &vp);
    let (_, out) = render_to(
        &mut renderer,
        &rw,
        &res,
        TINY_OUT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    // UI quad at UI px (2..6, 2..6) at scale 3 covers physical pixels (6..18, 6..18).
    for y in 6..18 {
        for x in 6..18 {
            assert_eq!(
                pixel(&out, TINY_OUT.x, x, y),
                ui_color,
                "UI pixel ({x}, {y}) must bypass post stack"
            );
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn post_stack_cost() {
    let gpu = gpu();
    let vp = viewport_hd();
    let mut assets = AssetServer::new("");
    let ground = assets.insert(ImageAsset::solid(650, 370, [90, 140, 80, 255]));
    let noise = assets.insert(fog_noise_value(64, 8, 1));
    let mut res = Resources::new();
    res.insert(assets);

    let mut renderer = Renderer::new(gpu, None, &vp);
    for out_size in [UVec2::new(3840, 2160), UVec2::new(1280, 800)] {
        let tex = output_texture(
            renderer.gpu(),
            out_size,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let target = RenderTarget::External(ExternalTarget {
            view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
            size: out_size,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
        });
        for quality in [LookQuality::Off, LookQuality::Medium, LookQuality::High] {
            let mut rw = Resources::new();
            rw.insert(ExtractedSprites {
                sprites: vec![sprite(&ground, -2.0, -2.0, RenderLayer::GROUND, 1)],
            });
            rw.insert(ExtractedView {
                camera: ExtractedCamera {
                    position: CAMERA_HD,
                    zoom: 1,
                },
                viewport: vp.clone(),
            });
            rw.insert(ExtractedLights {
                lights: vec![ExtractedLight {
                    position: Vec2::new(320.0, 180.0),
                    color: [1.0, 0.8, 0.5, 1.0],
                    radius: 96.0,
                    bands: 4,
                    cone: None,
                }],
            });
            rw.insert(ExtractedLook {
                settings: LookSettings {
                    quality,
                    lights: LightSettings {
                        enabled: true,
                        intensity: 0.8,
                    },
                    bloom: BloomSettings {
                        enabled: true,
                        threshold: 0.5,
                        intensity: 0.35,
                        levels: 3,
                        ..BloomSettings::default()
                    },
                    fog: FogSettings {
                        enabled: true,
                        opacity: 0.2,
                        noise: Some(noise.clone()),
                        ..FogSettings::default()
                    },
                    vignette: VignetteSettings {
                        enabled: true,
                        color: Color::from_rgba8(16, 22, 34, 255),
                        edge_opacity: 42.0 / 255.0,
                        width: 40.0,
                    },
                    ..LookSettings::default()
                },
                globals: FrameGlobals::default(),
                reduced_motion: false,
            });

            // Warm up:
            renderer.render_frame(&rw, &res, &target);
            let _ = renderer
                .gpu()
                .device
                .poll(wgpu::PollType::wait_indefinitely());

            let t0 = Instant::now();
            for _ in 0..120 {
                renderer.render_frame(&rw, &res, &target);
                let _ = renderer
                    .gpu()
                    .device
                    .poll(wgpu::PollType::wait_indefinitely());
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 120.0;
            eprintln!(
                "post_stack_cost {}x{} {:?}: {:.3} ms/frame",
                out_size.x, out_size.y, quality, ms
            );
        }
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn programmable_post_stack_and_screen_transitions_preserve_aperture() {
    use engine_render::{
        GroundFocus, PostContact, PostEffects, RegisteredPostPass, RenderPhase, ScreenTransition,
        TransitionDirection, TransitionKind,
    };
    use std::time::Duration;
    let vp = tiny_viewport();
    let mut res = Resources::new();
    let mut rw = Resources::new();
    let mut assets = AssetServer::new("");
    let ground = assets.insert(ImageAsset::solid(70, 42, [100, 120, 140, 255]));
    let stripe = assets.insert(ImageAsset::solid(1, 36, W));
    rw.insert(ExtractedSprites {
        sprites: vec![
            sprite(&ground, -2., -2., RenderLayer::GROUND, 1),
            sprite(&stripe, 32., 0., RenderLayer::ACTORS, 2),
        ],
    });
    res.insert(assets);
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(32., 18.),
            zoom: 1,
        },
        viewport: vp.clone(),
    });
    let mut r = Renderer::new(gpu(), None, &vp);
    let frame = |r: &mut Renderer, res: &Resources| {
        render_to(r, &rw, res, TINY_OUT, wgpu::TextureFormat::Rgba8Unorm).1
    };
    let sample = |bytes: &[u8], x, y| pixel(bytes, TINY_OUT.x, x, y);
    let base = frame(&mut r, &res);
    let set = |kind, color| {
        let mut t = ScreenTransition::new(
            kind,
            color,
            TransitionDirection::Cover,
            Duration::from_secs(1),
        );
        t.advance(Duration::from_millis(500));
        t
    };
    res.insert(set(TransitionKind::Fade, Color::BLACK));
    let fade = frame(&mut r, &res);
    assert_eq!(sample(&fade, 30, 50), [50, 60, 70, 255]);
    assert_eq!(sample(&fade, 0, 0), CLEAR);
    res.insert(set(TransitionKind::Wipe, Color::BLACK));
    let wipe = frame(&mut r, &res);
    assert_eq!(sample(&wipe, 30, 50), [0, 0, 0, 255]);
    assert_eq!(sample(&wipe, 155, 50), sample(&base, 155, 50));
    res.insert(set(
        TransitionKind::Mosaic { block_px: 8 },
        Color::TRANSPARENT,
    ));
    let mosaic = frame(&mut r, &res);
    assert_ne!(sample(&mosaic, 101, 21), sample(&base, 101, 21));
    assert_eq!(sample(&mosaic, 0, 0), CLEAR);

    let shader = "@fragment fn fs_custom(i: FullscreenOut) -> @location(0) vec4<f32> { let p=source_pixel(vec2<i32>(i.clip_position.xy)); return vec4(p.b,p.g,effect.values.y,p.a); }";
    pollster::block_on(r.register_post_shader("swap", shader)).unwrap();
    assert!(pollster::block_on(r.register_post_shader("swap", "invalid shader")).is_err());
    res.insert(set(TransitionKind::Custom("swap".into()), Color::WHITE));
    let out = frame(&mut r, &res);
    assert_eq!(sample(&out, 30, 50), [140, 120, 128, 255]);
    // Recover the last validated registration, never the rejected edit.
    r.gpu().device.destroy();
    r.gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert!(r.is_device_lost());
    pollster::block_on(r.recreate_device(&engine_render::RenderSettings::default(), &vp)).unwrap();
    assert!(
        frame(&mut r, &res) == out,
        "lost the registered post shader"
    );
    res.insert(engine_core::EffectPreferences {
        flash: false,
        ..Default::default()
    });
    res.insert(set(TransitionKind::Flash, Color::WHITE));
    assert_eq!(frame(&mut r, &res), base);
    res.remove::<engine_core::EffectPreferences>();
    let make_flash = || {
        ScreenTransition::new(
            TransitionKind::Flash,
            Color::WHITE,
            TransitionDirection::Reveal,
            Duration::from_secs(1),
        )
    };
    res.insert(make_flash());
    assert_eq!(sample(&frame(&mut r, &res), 30, 50), W);
    res.remove::<ScreenTransition>();

    let mut effects = PostEffects {
        contacts: vec![PostContact {
            center: Vec2::splat(0.5),
            radius: Vec2::splat(0.20),
        }],
        contact_color: Color::BLACK,
        ..Default::default()
    };
    effects.focus = Some(GroundFocus {
        center_y: 0.5,
        half_width: 0.1,
        max_radius_px: 15.,
    });
    res.insert(effects);
    let native = frame(&mut r, &res);
    assert_eq!(sample(&native, 0, 0), CLEAR);
    assert!(sample(&native, 101, 60)[0] < 4);
    assert_eq!(sample(&native, 30, 60), sample(&base, 30, 60));
    assert!(sample(&native, 101, 15)[0] < 250);
    let passes = &mut res.get_mut::<PostEffects>().unwrap().passes;
    for (phase, weight) in [
        (RenderPhase::PostLights, 0.25),
        (RenderPhase::PostFog, 0.75),
    ] {
        passes.insert(
            phase,
            RegisteredPostPass {
                shader: "swap".into(),
                color: Color::WHITE,
                parameters: [0., weight, 0., 0.],
            },
        );
    }
    let native = frame(&mut r, &res);
    assert_eq!(sample(&native, 30, 60), [64, 120, 191, 255]);
    assert_eq!(sample(&native, 0, 0), CLEAR);
}

#[cfg(feature = "materials")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn warmed_material_samples_texture_and_keeps_previous_shader_after_bad_edit() {
    use engine_render::{
        PostEffects,
        material::{MaterialDef, MaterialLibrary, Parameter, TextureDef},
    };
    use std::collections::BTreeMap;
    let vp = tiny_viewport();
    let mut res = Resources::new();
    let mut rw = Resources::new();
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(32., 18.),
            zoom: 1,
        },
        viewport: vp.clone(),
    });
    let mut bank = MaterialLibrary::default();
    let mut def: MaterialDef = serde_json::from_str(include_str!(
        "../../../testdata/materials/damage.material.json"
    ))
    .unwrap();
    def.textures.push(TextureDef {
        name: "palette".into(),
        path: "colors.png".into(),
    });
    let shader = "fn material_fragment(p:vec2<i32>,uv:vec2<f32>,base:vec4<f32>)->vec4<f32>{ return vec4(tex_palette(p).rg,param_strength(),1.0); }";
    let image = ImageAsset::solid(1, 1, [211, 27, 8, 255]);
    bank.queue(def.clone(), shader.into(), vec![image.clone()])
        .unwrap();
    res.insert(bank);
    let mut r = Renderer::new(gpu(), None, &vp);
    let frame = |r: &mut Renderer, res: &Resources| {
        render_to(r, &rw, res, TINY_OUT, wgpu::TextureFormat::Rgba8Unorm).1
    };
    frame(&mut r, &res);
    let bank = res.get::<MaterialLibrary>().unwrap();
    assert!(bank.ready("damage"), "{:?}", bank.error("damage"));
    let (phase, pass) = bank
        .pass(
            "damage",
            &BTreeMap::from([("strength".into(), Parameter::Float(0.5))]),
        )
        .unwrap();
    res.insert(PostEffects {
        passes: [(phase, pass)].into(),
        ..Default::default()
    });
    let valid = frame(&mut r, &res);
    assert_eq!(pixel(&valid, TINY_OUT.x, 30, 50), [211, 27, 128, 255]);
    assert_eq!(pixel(&valid, TINY_OUT.x, 0, 0), CLEAR);
    let bank = res.get_mut::<MaterialLibrary>().unwrap();
    bank.queue(def.clone(), shader.into(), vec![image.clone()])
        .unwrap();
    frame(&mut r, &res);
    assert_eq!(res.get::<MaterialLibrary>().unwrap().compile_count(), 1);
    res.get_mut::<MaterialLibrary>()
        .unwrap()
        .queue(def, "\ninvalid".into(), vec![image])
        .unwrap();
    assert_eq!(frame(&mut r, &res), valid);
    assert!(
        res.get::<MaterialLibrary>()
            .unwrap()
            .error("damage")
            .unwrap()
            .contains("damage.wgsl:2")
    );
}

#[cfg(feature = "materials")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn scene_material_entity_loads_applies_overrides_and_detaches_when_hidden() {
    use engine_assets::AssetPlugin;
    use engine_core::{App, AppConfig, Visibility};
    use engine_render::material::{MaterialInstance2d, MaterialLibrary, MaterialPlugin, Parameter};
    let mut app = App::new(AppConfig::default());
    app.add_plugin(AssetPlugin {
        base_dir: concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/materials").into(),
    })
    .add_plugin(MaterialPlugin);
    let effect = app.world.spawn((MaterialInstance2d {
        material: "damage.material.json".into(),
        overrides: [("strength".into(), Parameter::Float(1.0))].into(),
    },));
    let vp = tiny_viewport();
    let mut r = Renderer::new(gpu(), None, &vp);
    let mut rw = Resources::new();
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(32., 18.),
            zoom: 1,
        },
        viewport: vp,
    });
    let mut sample = |app: &App| {
        pixel(
            &render_to(
                &mut r,
                &rw,
                &app.resources,
                TINY_OUT,
                wgpu::TextureFormat::Rgba8Unorm,
            )
            .1,
            TINY_OUT.x,
            30,
            50,
        )
    };
    let raw = sample(&app);
    for _ in 0..5 {
        app.tick_frame_with_dt(std::time::Duration::from_millis(16));
        sample(&app);
    }
    assert!(
        app.resources
            .get::<MaterialLibrary>()
            .unwrap()
            .ready("damage")
    );
    assert_eq!(&sample(&app)[..3], &[255, 64, 13]);
    app.world.insert_one(effect, Visibility::HIDDEN).unwrap();
    app.tick_frame_with_dt(std::time::Duration::from_millis(16));
    assert_eq!(sample(&app), raw);
}

#[cfg(feature = "materials")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs GPU readback")]
fn surface_material_isolated_frames_use_palette_row_uv_hook_and_stable_painter_order() {
    use engine_render::material::{
        ExtractedSurfaces, MaterialDef, MaterialLibrary, Parameter, SurfaceBudget,
    };
    let vp = tiny_viewport();
    let mut rw = Resources::new();
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: TINY_LOGICAL.as_vec2() * 0.5,
            zoom: 1,
        },
        viewport: vp.clone(),
    });
    let mut server = AssetServer::new("");
    let image = server.insert(image(4, 1, &[R, W, G, B]));
    let index = server.insert(ImageAsset {
        width: 2,
        height: 1,
        rgba8: vec![0, 0, 0, 255, 1, 0, 0, 255],
    });
    let palette = server.insert(engine_assets::PaletteAsset {
        colors_per_row: 2,
        row_count: 2,
        rgba8: [B, R, G, W].into_iter().flatten().collect(),
    });
    let first = |x, id| {
        let mut s = sprite(&image, x, 4., RenderLayer::ACTORS, id);
        s.source_rect = Some(SpriteRect::new(0, 0, 2, 1));
        s
    };
    let mut neighbor = first(12., 3);
    neighbor.source_rect = Some(SpriteRect::new(2, 0, 2, 1));
    let mut indexed = sprite(&index, 16., 4., RenderLayer::ACTORS, 4);
    indexed.palette = Some(engine_render::SpritePalette::new(palette, 1));
    rw.insert(ExtractedSprites {
        sprites: vec![
            first(4., 1),
            first(8., 2),
            neighbor,
            indexed,
            first(20., 5),
            first(20., 6),
        ],
    });
    let mut lib = MaterialLibrary::default();
    let def: MaterialDef = serde_json::from_str(include_str!(
        "../../../testdata/materials/ink.material.json"
    ))
    .unwrap();
    let hook = include_str!("../../../testdata/materials/ink.wgsl");
    lib.queue(def.clone(), hook.into(), vec![]).unwrap();
    let mut res = Resources::new();
    res.insert(server);
    res.insert(lib);
    let mut r = Renderer::new(gpu(), None, &vp);
    let frame = |r: &mut Renderer, rw: &Resources, res: &Resources| {
        render_to(r, rw, res, TINY_LOGICAL, wgpu::TextureFormat::Rgba8Unorm).1
    };
    let baseline = frame(&mut r, &rw, &res);
    let lib = res.get::<MaterialLibrary>().unwrap();
    let binding = lib
        .surface(
            "ink",
            &[
                ("color".into(), Parameter::Vec4([0.5, 1., 0.25, 1.])),
                ("mirror".into(), Parameter::Float(1.)),
            ]
            .into(),
        )
        .unwrap();
    let mut selected = ExtractedSurfaces::default();
    selected.bind(0..1, &binding);
    selected.bind(2..5, &binding);
    rw.insert(selected);
    let result = frame(&mut r, &rw, &res);
    for (x, expected) in [
        (4, [128, 255, 64, 255]),
        (5, [128, 0, 0, 255]),
        (8, R),
        (9, W),
        (12, [0, 0, 64, 255]),
        (13, G),
        (16, [128, 255, 64, 255]),
        (17, G),
        (20, R),
        (21, W),
    ] {
        assert_eq!(pixel(&result, TINY_LOGICAL.x, x, 4), expected, "x={x}");
    }
    assert_eq!(frame(&mut r, &rw, &res), result);
    assert_eq!(res.get::<MaterialLibrary>().unwrap().compile_count(), 1);

    let mut look = ExtractedLook {
        settings: LookSettings::default(),
        globals: FrameGlobals::default(),
        reduced_motion: false,
    };
    look.settings.lighting.enabled = true;
    rw.insert(look.clone());
    rw.insert(engine_render::ExtractedLighting {
        rig_is_reference: true,
        ..Default::default()
    });
    assert_eq!(frame(&mut r, &rw, &res), result);
    assert_eq!(
        r.look_stats().active.lighting,
        engine_render::LightingTier::Lit
    );

    look.settings.lighting.enabled = false;
    look.settings.shadows.enabled = true;
    rw.insert(look);
    rw.insert(engine_render::ExtractedShadowCasters {
        casters: vec![engine_render::ExtractedShadowCaster {
            sprite: 0,
            caster: engine_render::ShadowCaster::contact_only(),
        }],
    });
    frame(&mut r, &rw, &res);
    assert_eq!(r.look_stats().shadow_casters, 1);
    let mask = engine_render::read_texture_r8(r.gpu(), r.shadow_mask().unwrap()).unwrap();
    assert!(mask.iter().any(|x| *x != 0));
    rw.remove::<ExtractedLook>();
    res.get_mut::<MaterialLibrary>()
        .unwrap()
        .queue(def.clone(), "invalid token".into(), vec![])
        .unwrap();
    assert_eq!(frame(&mut r, &rw, &res), result);
    assert!(res.get::<MaterialLibrary>().unwrap().error("ink").is_some());
    let count = r.sprite_batcher().cached_image_count();
    assert_eq!(count, 4, "two original uploads and two generated pages");
    res.insert(SurfaceBudget(0));
    assert_eq!(frame(&mut r, &rw, &res), baseline);
    assert_eq!(
        r.sprite_batcher().cached_image_count(),
        2,
        "generated handles retired"
    );
    res.remove::<SurfaceBudget>();
    res.get_mut::<MaterialLibrary>()
        .unwrap()
        .queue(def, hook.into(), vec![])
        .unwrap();
    assert_eq!(
        frame(&mut r, &rw, &res),
        result,
        "the corrected revision never flashes raw source"
    );
    let repaired = res.get::<MaterialLibrary>().unwrap();
    assert!(repaired.error("ink").is_none());
    assert_eq!(repaired.compile_count(), 3);
    let replacement = repaired.surface("ink", &Default::default()).unwrap();
    let mut bound = ExtractedSurfaces::default();
    bound.bind(0..1, &replacement);
    rw.insert(bound);
    frame(&mut r, &rw, &res);
    assert_eq!(r.sprite_batcher().cached_image_count(), 3);
    let gigantic = res.get_mut::<AssetServer>().unwrap().insert(ImageAsset {
        width: u32::MAX,
        height: u32::MAX,
        rgba8: Vec::new(),
    });
    rw.get_mut::<ExtractedSprites>().unwrap().sprites[0].image = gigantic;
    frame(&mut r, &rw, &res);
    assert_eq!(r.sprite_batcher().cached_image_count(), 2);
}
