//! GPU readbacks for the zoom render path (camera ADR-0009 §10, T-137 P1b-1): zoom block
//! goldens with the unzoomed-aperture scissor, bar bytes, the post lights scissor, the vignette
//! width, the UI, the scene-size cache (with the textures it frees, where the backend reports
//! its allocations), sub-pixel goldens and the `IntegerCrop` zoom clamp at a level edge.
//!
//! Frames come from hand-built `RenderWorld`s, where `ExtractedViewZoom` is the zoom input, and
//! are read back from external targets. Ignored unless `ENGINE_GPU_TESTS=1` (see `build.rs`);
//! the GPU CI job runs them on lavapipe (Vulkan) and llvmpipe (GL).
#![cfg(not(target_family = "wasm"))]

use std::collections::BTreeMap;
use std::time::Instant;

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_camera::{
    BoundsExtents, BoundsTransition, CameraCommand, CameraMotionPrefs, CameraRig, CameraRigConfig,
    CameraTarget, QuantizeConfig, RigInput, StampedCommand, ZoomConfig, ZoomMode, ZoomRequest,
    ZoomStop,
};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::{
    BloomSettings, CompositePass, CompositeUniform, ExternalTarget, ExtractedCamera,
    ExtractedLight, ExtractedLights, ExtractedLook, ExtractedShadowCaster, ExtractedShadowCasters,
    ExtractedSprite, ExtractedSprites, ExtractedUi, ExtractedView, ExtractedViewZoom, FogSettings,
    FrameGlobals, GpuContext, GradeSettings, LightSettings, LookQuality, LookSettings, OutputPlan,
    PostViewUniform, RenderFrameStats, RenderTarget, Renderer, SceneTarget, SceneView,
    ShadowCaster, ShadowSettings, SpriteRect, SpriteSortKey, UiQuad, ViewportLayout,
    VignetteSettings, camera_view_info_for_mode, composite_source_texel, grade_lut_identity,
    post_logical_px_from_edge, read_texture_rgba8, sub_pixel_shift, vignette_alpha,
    vignette_width_for_zoom,
};
use glam::{IVec2, Mat2, UVec2, Vec2, Vec3};

type Rgba = [u8; 4];

/// The bar colour. The ground pattern never produces it (every ground texel has r >= 64), and
/// its channels exercise the sRGB round trip.
const BAR: Rgba = [12, 37, 91, 255];
const SRGB: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const UNORM: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

mod common;

fn gpu() -> GpuContext {
    common::gpu()
}

/// A second context on the same device (a fresh renderer with no cache history).
fn share(gpu: &GpuContext) -> GpuContext {
    GpuContext {
        instance: gpu.instance.clone(),
        adapter: gpu.adapter.clone(),
        device: gpu.device.clone(),
        queue: gpu.queue.clone(),
    }
}

fn bar_color() -> Color {
    Color::from_rgba8(BAR[0], BAR[1], BAR[2], BAR[3])
}

/// Generic `Expand` config: 640×360, min 568×320, max 880×400, sharp bilinear below scale 2.
fn expand(density: u32) -> ViewportConfig {
    ViewportConfig {
        internal_size: UVec2::new(640, 360),
        scaling_mode: ScalingMode::Expand,
        min_view_size: Some(UVec2::new(568, 320)),
        max_view_size: Some(UVec2::new(880, 400)),
        sharp_upscale_below_scale: Some(2),
        scene_density: density,
        clear_color: bar_color(),
        ..ViewportConfig::default()
    }
}

fn letterbox(internal: UVec2, density: u32) -> ViewportConfig {
    ViewportConfig {
        internal_size: internal,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: density,
        clear_color: bar_color(),
        ..ViewportConfig::default()
    }
}

/// 1100×700 world px whose neighbouring texels all differ (a hash per texel, r >= 64).
fn ground_image() -> ImageAsset {
    let (w, h) = (1100u32, 700u32);
    let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77))
                .wrapping_mul(0xC2B2_AE3D);
            rgba8.extend_from_slice(&[
                64 + (v >> 8) as u8 % 192,
                (v >> 16) as u8,
                (v >> 24) as u8,
                255,
            ]);
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8,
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

/// The asset and render worlds of a frame: the ground (`flat` colour, else the hash pattern)
/// at (-20, -20), three shadow-casting posts, and the camera at `camera`.
fn scene(cfg: &ViewportConfig, camera: Vec2, flat: Option<Rgba>) -> (Resources, Resources) {
    let mut assets = AssetServer::new("");
    let ground = assets.insert(match flat {
        Some(c) => ImageAsset::solid(1100, 700, c),
        None => ground_image(),
    });
    let post = assets.insert(ImageAsset::solid(6, 20, [230, 210, 120, 255]));
    let mut sprites = vec![sprite(&ground, -20.0, -20.0, RenderLayer::GROUND, 1)];
    for (i, x) in [300.0f32, 480.0, 640.0].into_iter().enumerate() {
        sprites.push(sprite(&post, x, 300.0, RenderLayer::ACTORS, 2 + i as u64));
    }
    let mut res = Resources::new();
    res.insert(assets);
    let mut rw = Resources::new();
    rw.insert(ExtractedSprites { sprites });
    rw.insert(ExtractedShadowCasters {
        casters: (1..4)
            .map(|i| ExtractedShadowCaster {
                sprite: i,
                caster: ShadowCaster::new(0.35),
            })
            .collect(),
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: camera,
            zoom: 1,
        },
        viewport: cfg.clone(),
    });
    (res, rw)
}

fn set_zoom(rw: &mut Resources, steps: u32) {
    if steps == 0 {
        rw.remove::<ExtractedViewZoom>();
    } else {
        rw.insert(ExtractedViewZoom {
            steps,
            max_ratio_milli: None,
        });
    }
}

/// Bloom, fog and vignette (`grade`: also shadows and an identity LUT grade, which needs `res`).
fn look(res: &mut Resources, grade: bool) -> ExtractedLook {
    let mut settings = LookSettings {
        quality: LookQuality::High,
        bloom: BloomSettings {
            enabled: true,
            threshold: 0.6,
            intensity: 0.5,
            ..BloomSettings::default()
        },
        fog: FogSettings {
            enabled: true,
            color: Color::from_rgba8(200, 210, 230, 255),
            opacity: 0.2,
            ..FogSettings::default()
        },
        vignette: VignetteSettings {
            enabled: true,
            color: Color::from_rgba8(16, 22, 34, 255),
            edge_opacity: 0.4,
            width: 40.0,
        },
        ..LookSettings::default()
    };
    if grade {
        let lut = res
            .get_mut::<AssetServer>()
            .expect("assets")
            .insert(grade_lut_identity(17));
        settings.grade = GradeSettings {
            enabled: true,
            lut: Some(lut),
            ..GradeSettings::default()
        };
        settings.shadows = ShadowSettings {
            enabled: true,
            ..ShadowSettings::default()
        };
    }
    ExtractedLook {
        settings,
        globals: FrameGlobals::default(),
        reduced_motion: false,
    }
}

fn output_texture(gpu: &GpuContext, size: UVec2, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("zoom_test_output"),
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

fn render(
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
    assert!(stats.rendered);
    let out = read_texture_rgba8(renderer.gpu(), &tex).expect("output readback");
    (stats, out)
}

fn pixel(data: &[u8], width: u32, x: u32, y: u32) -> Rgba {
    let i = ((y * width + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

fn assert_same(actual: &[u8], expected: &[u8], width: u32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    if let Some(i) = actual
        .chunks(4)
        .zip(expected.chunks(4))
        .position(|(a, e)| a != e)
    {
        let (x, y) = (i as u32 % width, i as u32 / width);
        panic!(
            "{label}: first differing pixel ({x}, {y}): {:?} vs {:?}",
            &actual[i * 4..i * 4 + 4],
            &expected[i * 4..i * 4 + 4]
        );
    }
}

fn inside(rect: (IVec2, IVec2), p: IVec2) -> bool {
    p.cmpge(rect.0).all() && p.cmplt(rect.1).all()
}

/// The frame the composite must draw: the scene readback `scene` (`scene_width` texels wide)
/// sampled per `composite_source_texel(layout, shift, p)` inside `base`'s visible rect, the bar
/// colour everywhere else.
fn expected_frame(
    scene: &[u8],
    scene_width: u32,
    layout: &ViewportLayout,
    base: &ViewportLayout,
    shift: IVec2,
) -> Vec<u8> {
    let size = layout.surface_size;
    let visible = base.visible_rect();
    let mut out = Vec::with_capacity((size.x * size.y * 4) as usize);
    for y in 0..size.y as i32 {
        for x in 0..size.x as i32 {
            let p = IVec2::new(x, y);
            let mut c = if inside(visible, p) {
                let t = composite_source_texel(layout, shift, p).expect("zoomed aperture");
                pixel(scene, scene_width, t.x as u32, t.y as u32)
            } else {
                BAR
            };
            c[3] = 255;
            out.extend_from_slice(&c);
        }
    }
    out
}

/// The scene target's pixels after a frame.
fn scene_pixels(renderer: &Renderer) -> (Vec<u8>, u32) {
    let target = renderer.scene_target();
    let data = read_texture_rgba8(renderer.gpu(), target.color_texture()).expect("scene readback");
    (data, target.size().x)
}

/// Live textures by label once the device is idle, where the backend reports its allocations
/// (always on Vulkan; `None` on GL, where the driver allocates).
fn live_textures(gpu: &GpuContext) -> Option<BTreeMap<String, usize>> {
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let report = gpu.device.generate_allocator_report();
    if gpu.adapter.get_info().backend == wgpu::Backend::Vulkan {
        assert!(report.is_some(), "Vulkan reports its allocations");
    }
    let mut live = BTreeMap::new();
    for a in report?.allocations {
        *live.entry(a.name).or_insert(0) += 1;
    }
    Some(live)
}

/// Live textures labelled `label` (see [`live_textures`]).
fn live_count(live: &BTreeMap<String, usize>, label: &str) -> usize {
    live.get(label).copied().unwrap_or(0)
}

/// Every output pixel of a zoomed frame against `composite_source_texel`, with bars, at
/// 1920×1080 D 2 (`S'` 4) and 1600×900 D 1 (`S'` 3). At 1600×900 the zoomed aperture overflows
/// the unzoomed one by row 850: it is the bar colour in the frame, and the scene in an
/// unscissored zoomed composite of the same scene target.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn zoom_block_goldens_with_the_unzoomed_aperture_scissor() {
    let mut renderer = Renderer::new(gpu(), None, &expand(1));
    let camera = Vec2::new(512.3, 320.6);
    for (size, density, s2) in [
        (UVec2::new(1920, 1080), 2u32, 4u32),
        (UVec2::new(1600, 900), 1, 3),
    ] {
        let cfg = expand(density);
        let (res, mut rw) = scene(&cfg, camera, None);
        set_zoom(&mut rw, 1);
        let (stats, out) = render(&mut renderer, &rw, &res, size, SRGB);
        let max_dim = renderer.gpu().max_texture_dimension();
        let base = OutputPlan::new(&cfg, size, SRGB, max_dim).layout;
        let zoomed = base.zoomed(1);
        let label = format!("{size} D {density}");
        assert_eq!(
            (stats.scale, stats.zoom_steps, stats.logical_size),
            (s2, 1, zoomed.logical_size),
            "{label}"
        );
        let ts = s2 / density;
        assert_eq!(zoomed.texel_upscale(), Some(ts), "{label}");
        let view = SceneView::new(camera, density, zoomed.scene_size());
        let shift = sub_pixel_shift(view.snap.frac, ts);
        assert_eq!(stats.shift, shift, "{label}");
        assert_eq!(
            renderer.scene_target().size(),
            zoomed.scene_target_size(),
            "{label}"
        );
        let (scene, scene_width) = scene_pixels(&renderer);
        let expected = expected_frame(&scene, scene_width, &zoomed, &base, shift);
        assert_same(&out, &expected, size.x, &label);
        if size != UVec2::new(1600, 900) {
            continue;
        }
        assert_eq!(base.visible_rect().1.y, 850);
        assert_eq!(zoomed.visible_rect().1.y, 851);
        for x in 0..size.x {
            assert_eq!(pixel(&out, size.x, x, 850), BAR, "row 850 x {x}");
        }
        // The same zoomed composite without the scissor shows the scene on row 850.
        let gpu = renderer.gpu();
        let mut pass = CompositePass::new(&gpu.device, SRGB);
        let uniform = CompositeUniform::new(&zoomed, shift, true, bar_color())
            .with_sub_texel_frac(view.snap.frac);
        let plan = OutputPlan {
            layout: zoomed,
            srgb_output: true,
        };
        pass.prepare(
            &gpu.device,
            &gpu.queue,
            renderer.scene_target(),
            &uniform,
            plan.clear_color(bar_color()),
        );
        let tex = output_texture(gpu, size, SRGB);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        pass.encode(
            &mut encoder,
            &tex.create_view(&wgpu::TextureViewDescriptor::default()),
        );
        gpu.queue.submit(std::iter::once(encoder.finish()));
        let unscissored = read_texture_rgba8(gpu, &tex).expect("readback");
        for x in 0..size.x {
            let p = IVec2::new(x as i32, 850);
            let t = composite_source_texel(&zoomed, shift, p).expect("zoomed aperture");
            let mut want = pixel(&scene, scene_width, t.x as u32, t.y as u32);
            want[3] = 255;
            let got = pixel(&unscissored, size.x, x, 850);
            assert_eq!(got, want, "unscissored row 850 x {x}");
            assert_ne!(got, BAR, "unscissored row 850 x {x}");
        }
        // Everywhere else the unscissored composite matches the frame.
        for y in (0..size.y).filter(|&y| y != 850).step_by(7) {
            for x in (0..size.x).step_by(5) {
                assert_eq!(
                    pixel(&unscissored, size.x, x, y),
                    pixel(&out, size.x, x, y),
                    "({x}, {y})"
                );
            }
        }
    }
}

/// A zoomed frame's bar bytes equal the unzoomed frame's (and the bar colour), for sRGB and
/// non-sRGB outputs, with the look stack off and on (where the bars come from the resolve
/// clear), on two layouts whose zoomed aperture overflows on screen: `Expand` 1600×900 (row
/// 850) and `Letterbox` 1366×768 (column 1323). Also with a translucent clear colour: the
/// composite writes its bars opaque, so the zoomed clears are opaque too.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn zoomed_bars_equal_unzoomed_bars() {
    let mut renderer = Renderer::new(gpu(), None, &expand(1));
    for (layout_cfg, size) in [
        (expand(1), UVec2::new(1600, 900)),
        (letterbox(UVec2::new(640, 360), 1), UVec2::new(1366, 768)),
    ] {
        for alpha in [255u8, 128] {
            let cfg = ViewportConfig {
                clear_color: Color::from_rgba8(BAR[0], BAR[1], BAR[2], alpha),
                ..layout_cfg.clone()
            };
            for format in [UNORM, SRGB] {
                for with_look in [false, true] {
                    let label = format!("{size} {format:?} look {with_look} clear alpha {alpha}");
                    let (mut res, mut rw) = scene(&cfg, Vec2::new(512.3, 320.6), None);
                    if with_look {
                        let l = look(&mut res, true);
                        rw.insert(l);
                    }
                    let (plain_stats, plain) = render(&mut renderer, &rw, &res, size, format);
                    set_zoom(&mut rw, 1);
                    let (stats, zoomed) = render(&mut renderer, &rw, &res, size, format);
                    assert_eq!(
                        (plain_stats.zoom_steps, stats.zoom_steps),
                        (0, 1),
                        "{label}"
                    );
                    assert_eq!(renderer.look_stats().post_target_used, with_look, "{label}");
                    let base = OutputPlan::new(&cfg, size, format, 8192).layout;
                    let visible = base.visible_rect();
                    let band = base.zoomed(1).visible_rect();
                    let (mut bars, mut overflow, mut changed) = (0, 0, false);
                    for y in 0..size.y {
                        for x in 0..size.x {
                            let p = IVec2::new(x as i32, y as i32);
                            let (a, b) =
                                (pixel(&plain, size.x, x, y), pixel(&zoomed, size.x, x, y));
                            if inside(visible, p) {
                                changed |= a != b;
                                continue;
                            }
                            assert_eq!(b, a, "{label}: bar ({x}, {y})");
                            assert_eq!(a, BAR, "{label}: bar ({x}, {y})");
                            bars += 1;
                            overflow += i32::from(inside(band, p));
                        }
                    }
                    assert!(
                        bars > 0 && overflow > 0 && changed,
                        "{label}: {bars} {overflow}"
                    );
                }
            }
        }
    }
}

/// The post lights are scissored to the unzoomed aperture while zoomed. At 1600×900 D 1 (`S'`
/// 3) a light straddling the bottom edge lights the aperture's last row (849) but not the
/// overflow row 850 of the post target, which keeps the raw bar colour: the bloom reads the
/// post target across the zoomed aperture, so light drawn into row 850 would spread into the
/// picture (and only row 850 itself is hidden by the resolve scissor).
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn zoomed_lights_stay_inside_the_unzoomed_aperture() {
    let cfg = expand(1);
    let size = UVec2::new(1600, 900);
    let ground: Rgba = [30, 30, 30, 255];
    let mut renderer = Renderer::new(gpu(), None, &cfg);
    // Camera y fractions 0 and 0.5: the bottom edge on a world px boundary and mid-px.
    for fy in [0.0f32, 0.5] {
        let camera = Vec2::new(512.0, 320.0 + fy);
        let (res, mut rw) = scene(&cfg, camera, Some(ground));
        rw.remove::<ExtractedShadowCasters>();
        rw.insert(ExtractedSprites {
            sprites: rw.get::<ExtractedSprites>().unwrap().sprites[..1].to_vec(),
        });
        rw.insert(ExtractedLook {
            settings: LookSettings {
                quality: LookQuality::High,
                lights: LightSettings {
                    enabled: true,
                    intensity: 1.0,
                },
                bloom: BloomSettings {
                    enabled: true,
                    threshold: 0.25,
                    intensity: 1.0,
                    ..BloomSettings::default()
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals::default(),
            reduced_motion: false,
        });
        // The zoomed view is 534×267 logical px: its bottom edge lies 133.5 world px below
        // the camera, inside the light.
        rw.insert(ExtractedLights {
            lights: vec![ExtractedLight {
                position: camera + Vec2::new(0.0, 135.0),
                color: [0.6, 0.6, 0.6, 1.0],
                radius: 10.0,
                bands: 1,
                cone: None,
            }],
        });
        set_zoom(&mut rw, 1);
        let (stats, out) = render(&mut renderer, &rw, &res, size, UNORM);
        let label = format!("camera y fraction {fy}");
        assert_eq!((stats.zoom_steps, stats.scale), (1, 3), "{label}");
        assert_eq!(renderer.look_stats().lights_drawn, 1, "{label}");
        let post = read_texture_rgba8(
            renderer.gpu(),
            renderer.post_target().expect("post target").texture(),
        )
        .expect("post target readback");
        let lit = pixel(&post, size.x, 800, 849);
        assert!(lit[0] >= ground[0] + 60, "{label}: row 849 lit: {lit:?}");
        for x in 0..size.x {
            assert_eq!(
                pixel(&post, size.x, x, 850),
                BAR,
                "{label}: post target row 850 x {x}"
            );
            assert_eq!(pixel(&out, size.x, x, 850), BAR, "{label}: row 850 x {x}");
        }
    }
}

/// The vignette keeps its on-screen width under a zoom step: the zoomed frame's middle row and
/// column match the CPU ramp at width `40 · S / S'` (within one 8-bit step), and the ramp ends
/// within `S'` px of the unzoomed frame's.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn zoomed_vignette_matches_the_cpu_ramp() {
    let ground: Rgba = [180, 200, 160, 255];
    let cfg = expand(1);
    let size = UVec2::new(1920, 1080);
    let camera = Vec2::new(512.0, 320.0);
    let (opacity, width) = (0.5f32, 40.0f32);
    let (res, mut rw) = scene(&cfg, camera, Some(ground));
    rw.remove::<ExtractedShadowCasters>();
    rw.insert(ExtractedSprites {
        sprites: rw.get::<ExtractedSprites>().unwrap().sprites[..1].to_vec(),
    });
    rw.insert(ExtractedLook {
        settings: LookSettings {
            quality: LookQuality::High,
            vignette: VignetteSettings {
                enabled: true,
                color: Color::BLACK,
                edge_opacity: opacity,
                width,
            },
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });
    let mut renderer = Renderer::new(gpu(), None, &cfg);
    let base = OutputPlan::new(&cfg, size, UNORM, 8192).layout;
    let mut ends = Vec::new();
    for steps in [0u32, 1] {
        set_zoom(&mut rw, steps);
        let (stats, out) = render(&mut renderer, &rw, &res, size, UNORM);
        let layout = base.zoomed(steps);
        assert_eq!(stats.scale, layout.scale);
        let w = vignette_width_for_zoom(width, base.scale, layout.scale);
        let view = SceneView::new(camera, 1, layout.scene_size());
        let shift = sub_pixel_shift(view.snap.frac, layout.texel_upscale().unwrap());
        let u = PostViewUniform::new(&layout, &view, shift, &FrameGlobals::default());
        let mid = IVec2::new(960, 540);
        let mut end = None;
        for axis in 0..2 {
            for t in 0..mid[axis] {
                let mut p = mid;
                p[axis] = t;
                let edge = post_logical_px_from_edge(&u, p).expect("visible");
                let a = vignette_alpha(opacity, w, edge);
                let got = pixel(&out, size.x, p.x as u32, p.y as u32);
                for c in 0..3 {
                    let want = (f32::from(ground[c]) * (1.0 - a)).round();
                    assert!(
                        (f32::from(got[c]) - want).abs() <= 1.0,
                        "steps {steps} {p}: {got:?} vs {want} (alpha {a})"
                    );
                }
                if axis == 0 && end.is_none() && got == ground {
                    end = Some(t);
                }
            }
        }
        assert_eq!(w, if steps == 0 { 40.0 } else { 30.0 });
        ends.push(end.expect("the ramp ends"));
    }
    assert!(
        (ends[1] - ends[0]).abs() <= 4,
        "ramp ends {ends:?} (S' 4, S 3)"
    );
}

/// The UI never zooms: its fallback scale stays the unzoomed layout's and its pixels are the
/// same in a zoomed frame, with the look stack off and on.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn ui_is_unchanged_under_zoom() {
    let cfg = expand(1);
    let size = UVec2::new(1920, 1080);
    let ui_color: Rgba = [250, 40, 120, 255];
    let mut renderer = Renderer::new(gpu(), None, &cfg);
    for with_look in [false, true] {
        let (mut res, mut rw) = scene(&cfg, Vec2::new(512.3, 320.6), None);
        if with_look {
            let l = look(&mut res, false);
            rw.insert(l);
        }
        let ui_img = res
            .get_mut::<AssetServer>()
            .unwrap()
            .insert(ImageAsset::solid(4, 4, ui_color));
        rw.insert(ExtractedUi {
            scale: None,
            quads: vec![UiQuad::new(
                ui_img,
                SpriteRect::new(0, 0, 4, 4),
                IVec2::new(10, 10),
            )],
        });
        let (_, plain) = render(&mut renderer, &rw, &res, size, SRGB);
        let ui_plain = renderer.ui_target();
        set_zoom(&mut rw, 1);
        let (stats, zoomed) = render(&mut renderer, &rw, &res, size, SRGB);
        assert_eq!(stats.zoom_steps, 1);
        assert_eq!(renderer.ui_target(), ui_plain, "look {with_look}");
        let ui = ui_plain.expect("a UI frame");
        assert_eq!((ui.scale, stats.scale), (3, 4));
        // UI px 10..14 at scale 3: physical 30..42.
        for y in 30..42 {
            for x in 30..42 {
                assert_eq!(pixel(&zoomed, size.x, x, y), ui_color, "({x}, {y})");
                assert_eq!(pixel(&plain, size.x, x, y), ui_color, "({x}, {y})");
            }
        }
        assert_ne!(plain, zoomed, "the world zoomed");
    }
}

/// The scene-size cache: two never-seen zoom sizes in a row draw exactly what
/// `composite_source_texel` says (a stale bind group would sample the previous slot), every
/// first visit equals a fresh renderer's frame, a revisit allocates nothing and draws the same
/// bytes, a fourth zoom size replaces the least recently used zoom slot, and a change of the
/// unzoomed size evicts every slot. The first visit to a size is timed (printed).
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn zoom_scene_cache_slots() {
    // 160×90 letterboxed at 960×540: S 6 at D 1, zoom steps S' 7, 8, 9, 10.
    let cfg = letterbox(UVec2::new(160, 90), 1);
    let size = UVec2::new(960, 540);
    let camera = Vec2::new(480.4, 300.7);
    let gpu = gpu();

    // Look off: the composite output against `composite_source_texel`.
    {
        let mut renderer = Renderer::new(share(&gpu), None, &cfg);
        let (res, mut rw) = scene(&cfg, camera, None);
        let base = OutputPlan::new(&cfg, size, SRGB, 8192).layout;
        assert_eq!(base.scale, 6);
        for steps in [0u32, 1, 2] {
            set_zoom(&mut rw, steps);
            let (stats, out) = render(&mut renderer, &rw, &res, size, SRGB);
            let layout = base.zoomed(steps);
            assert_eq!(stats.scale, 6 + steps);
            let (scene, scene_width) = scene_pixels(&renderer);
            assert_eq!(scene_width, layout.scene_target_size().x);
            let view = SceneView::new(camera, 1, layout.scene_size());
            let shift = sub_pixel_shift(view.snap.frac, layout.scale);
            let expected = expected_frame(&scene, scene_width, &layout, &base, shift);
            assert_same(&out, &expected, size.x, &format!("look off, steps {steps}"));
        }
        let cache = renderer.scene_cache_stats();
        assert_eq!(cache.current, 2);
        assert_eq!(
            cache.slots,
            [
                Some(base.scene_size()),
                Some(base.zoomed(1).scene_size()),
                Some(base.zoomed(2).scene_size()),
                None
            ]
        );
    }

    // Look on (shadows, grade, bloom, fog, vignette): every pass with scene-sized resources.
    let make_with = |cfg: &ViewportConfig, steps: u32, size: UVec2| {
        let (mut res, mut rw) = scene(cfg, camera, None);
        let l = look(&mut res, true);
        rw.insert(l);
        set_zoom(&mut rw, steps);
        let mut renderer = Renderer::new(share(&gpu), None, cfg);
        render(&mut renderer, &rw, &res, size, SRGB).1
    };
    let make = |steps: u32, size: UVec2| make_with(&cfg, steps, size);
    let mut renderer = Renderer::new(share(&gpu), None, &cfg);
    let (mut res, mut rw) = scene(&cfg, camera, None);
    let l = look(&mut res, true);
    rw.insert(l);
    let base = OutputPlan::new(&cfg, size, SRGB, 8192).layout;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut allocations = renderer.scene_cache_stats().allocations;
    // First visits: the base size and three zoom sizes, each a new slot.
    for steps in 0u32..4 {
        set_zoom(&mut rw, steps);
        let t0 = Instant::now();
        let (stats, out) = render(&mut renderer, &rw, &res, size, SRGB);
        let first = t0.elapsed();
        let cache = renderer.scene_cache_stats();
        let added = cache.allocations - allocations;
        allocations = cache.allocations;
        assert!(stats.zoom_steps == steps && cache.current == steps as usize);
        assert!(renderer.look_stats().post_target_used && renderer.look_stats().graded);
        assert!(added > 0, "steps {steps}: a first visit allocates");
        assert_same(
            &out,
            &make(steps, size),
            size.x,
            &format!("first visit {steps}"),
        );
        // The same size again right away allocates nothing.
        let t1 = Instant::now();
        let (_, again) = render(&mut renderer, &rw, &res, size, SRGB);
        let revisit = t1.elapsed();
        assert_eq!(renderer.scene_cache_stats().allocations, allocations);
        assert_same(&again, &out, size.x, &format!("repeat {steps}"));
        eprintln!(
            "scene cache: first visit to S' {} took {:.2} ms ({added} slot allocations), a \
             revisit {:.2} ms (render + readback, {:?})",
            base.zoomed(steps).scale,
            first.as_secs_f64() * 1000.0,
            revisit.as_secs_f64() * 1000.0,
            renderer.gpu().adapter.get_info().backend,
        );
        frames.push(out);
    }
    let cache = renderer.scene_cache_stats();
    assert_eq!(
        cache.slots,
        std::array::from_fn(|i| Some(base.zoomed(i as u32).scene_size()))
    );
    // Four slots keep four sets of scene-sized textures (one bloom chain each) and share the
    // one post target.
    let levels = renderer.look_stats().bloom_levels as usize;
    assert!(levels > 0);
    let live_sets = |renderer: &Renderer| {
        live_textures(renderer.gpu()).map(|live| {
            let counts = [
                "scene_target_color",
                "scene_target_depth",
                "grade_scratch",
                "shadow_mask",
                "bloom_level",
                "post_target",
            ]
            .map(|label| live_count(&live, label));
            (counts, live)
        })
    };
    if let Some((counts, live)) = live_sets(&renderer) {
        assert_eq!(counts, [4, 4, 4, 4, 4 * levels, 1], "four slots: {live:?}");
    }
    // Revisits in another order: no allocation, the same bytes.
    for steps in [1u32, 2, 0, 3, 1] {
        set_zoom(&mut rw, steps);
        let (_, out) = render(&mut renderer, &rw, &res, size, SRGB);
        assert_eq!(
            renderer.scene_cache_stats().allocations,
            allocations,
            "revisit {steps}"
        );
        assert_same(
            &out,
            &frames[steps as usize],
            size.x,
            &format!("revisit {steps}"),
        );
    }
    // A fourth zoom size replaces the least recently used zoom slot (S' 8, steps 2).
    set_zoom(&mut rw, 4);
    let (_, out) = render(&mut renderer, &rw, &res, size, SRGB);
    assert_same(&out, &make(4, size), size.x, "fourth zoom size");
    let cache = renderer.scene_cache_stats();
    assert!(cache.allocations > allocations);
    assert_eq!(cache.slots[0], Some(base.scene_size()));
    assert!(cache.slots.contains(&Some(base.zoomed(4).scene_size())));
    assert!(!cache.slots.contains(&Some(base.zoomed(2).scene_size())));
    for steps in [1u32, 3] {
        assert!(cache.slots.contains(&Some(base.zoomed(steps).scene_size())));
    }
    allocations = cache.allocations;
    set_zoom(&mut rw, 2);
    let (_, out) = render(&mut renderer, &rw, &res, size, SRGB);
    assert!(
        renderer.scene_cache_stats().allocations > allocations,
        "evicted, so new"
    );
    assert_same(&out, &frames[2], size.x, "steps 2 after its eviction");
    // A new unzoomed scene size (a 160×120 view at 1280×720: S 6) evicts every slot, as an
    // `Expand` resize does.
    let cfg2 = letterbox(UVec2::new(160, 120), 1);
    let size2 = UVec2::new(1280, 720);
    let mut view = rw.get::<ExtractedView>().unwrap().clone();
    view.viewport = cfg2.clone();
    rw.insert(view);
    set_zoom(&mut rw, 0);
    let (_, out) = render(&mut renderer, &rw, &res, size2, SRGB);
    let base2 = OutputPlan::new(&cfg2, size2, SRGB, 8192).layout;
    assert_eq!((base2.scale, base2.scene_size()), (6, UVec2::new(160, 120)));
    assert_eq!(
        renderer.scene_cache_stats().slots,
        [Some(base2.scene_size()), None, None, None]
    );
    // The evicted slots' textures are freed with them (composite bind groups, grade scratch,
    // shadow masks, bloom chains and resolve bind groups included): one set stays alive.
    if let Some((counts, live)) = live_sets(&renderer) {
        assert_eq!(
            counts,
            [1, 1, 1, 1, levels, 1],
            "after the base change: {live:?}"
        );
    }
    assert_same(&out, &make_with(&cfg2, 0, size2), size2.x, "new base size");
    set_zoom(&mut rw, 1);
    let (_, out) = render(&mut renderer, &rw, &res, size2, SRGB);
    assert_same(
        &out,
        &make_with(&cfg2, 1, size2),
        size2.x,
        "new base size, zoomed",
    );
    assert_eq!(
        renderer.scene_cache_stats().slots,
        [
            Some(base2.scene_size()),
            Some(base2.zoomed(1).scene_size()),
            None,
            None
        ]
    );
    // A surface resize that keeps the unzoomed scene size (`Letterbox`, `S` still 6) keeps
    // both slots but reallocates the post target: the zoom slot's resolve bind group, which
    // read the old one, is dropped with it (one post target stays alive) and rebuilt on the
    // next visit.
    let size3 = UVec2::new(1286, 726);
    let base3 = OutputPlan::new(&cfg2, size3, SRGB, 8192).layout;
    assert_eq!(
        (base3.scene_size(), base3.zoomed(1).scene_size()),
        (base2.scene_size(), base2.zoomed(1).scene_size())
    );
    allocations = renderer.scene_cache_stats().allocations;
    set_zoom(&mut rw, 0);
    let (_, out) = render(&mut renderer, &rw, &res, size3, SRGB);
    assert_eq!(
        renderer.scene_cache_stats().slots,
        [
            Some(base2.scene_size()),
            Some(base2.zoomed(1).scene_size()),
            None,
            None
        ]
    );
    if let Some((counts, live)) = live_sets(&renderer) {
        assert_eq!(counts[5], 1, "post targets after the resize: {live:?}");
    }
    assert_same(&out, &make_with(&cfg2, 0, size3), size3.x, "resized, base");
    set_zoom(&mut rw, 1);
    let (_, out) = render(&mut renderer, &rw, &res, size3, SRGB);
    assert_same(
        &out,
        &make_with(&cfg2, 1, size3),
        size3.x,
        "resized, zoomed",
    );
    assert!(renderer.scene_cache_stats().allocations > allocations);

    // First-visit timing at 1920×1080 (`Expand`, the look stack on): the CPU time of
    // `render_frame` (allocations, uploads, encoding) and the time to a finished readback.
    for density in [1u32, 2] {
        let cfg = expand(density);
        let size = UVec2::new(1920, 1080);
        let (mut res, mut rw) = scene(&cfg, Vec2::new(512.3, 320.6), None);
        let l = look(&mut res, true);
        rw.insert(l);
        let mut renderer = Renderer::new(share(&gpu), None, &cfg);
        render(&mut renderer, &rw, &res, size, SRGB);
        for (what, steps) in [("first visit", 1u32), ("back to S", 0), ("revisit", 1)] {
            set_zoom(&mut rw, steps);
            let tex = output_texture(renderer.gpu(), size, SRGB);
            let target = RenderTarget::External(ExternalTarget {
                view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
                size,
                format: SRGB,
            });
            let before = renderer.scene_cache_stats().allocations;
            let t0 = Instant::now();
            let stats = renderer.render_frame(&rw, &res, &target);
            let cpu = t0.elapsed();
            read_texture_rgba8(renderer.gpu(), &tex).expect("readback");
            let total = t0.elapsed();
            let (cpu, total) = (cpu.as_secs_f64() * 1000.0, total.as_secs_f64() * 1000.0);
            let added = renderer.scene_cache_stats().allocations - before;
            let scale = stats.scale;
            eprintln!(
                "scene cache 1920x1080 D {density}, {what} (S' {scale}): render_frame {cpu:.2} ms CPU, {total:.2} ms to readback, {added} slot allocations"
            );
        }
    }
}

/// The public `CompositePass` keeps one bind group, for the scene target it was last prepared
/// with: a caller that resizes its own `SceneTarget` frees the old texture, as before the
/// renderer's scene cache (which keeps one bind group per cached slot).
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn public_composite_pass_frees_replaced_scene_targets() {
    let gpu = gpu();
    let mut scene = SceneTarget::new(&gpu.device, UVec2::new(160, 90));
    let mut pass = CompositePass::new(&gpu.device, SRGB);
    for size in [
        UVec2::new(160, 90),
        UVec2::new(170, 95),
        UVec2::new(180, 100),
        UVec2::new(190, 105),
    ] {
        scene.ensure_size(&gpu.device, size);
        let layout = ViewportLayout::compute(&letterbox(size, 1), size * 4);
        let plan = OutputPlan {
            layout,
            srgb_output: true,
        };
        let uniform = CompositeUniform::new(&layout, IVec2::ZERO, true, bar_color());
        pass.prepare(
            &gpu.device,
            &gpu.queue,
            &scene,
            &uniform,
            plan.clear_color(bar_color()),
        );
        let tex = output_texture(&gpu, size * 4, SRGB);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        pass.encode(
            &mut encoder,
            &tex.create_view(&wgpu::TextureViewDescriptor::default()),
        );
        gpu.queue.submit(std::iter::once(encoder.finish()));
        if let Some(live) = live_textures(&gpu) {
            assert_eq!(
                live_count(&live, "scene_target_color"),
                1,
                "after the resize to {size}: {live:?}"
            );
        }
    }
}

/// Sub-pixel goldens at 1920×1080 on every exact path: D 1 unzoomed (`S` 3), D 1 zoomed (`S'`
/// 4) and D 2 zoomed (`S'` 4, texel upscale 2; the unzoomed D 2 frame is the sharp-bilinear
/// path), each at several camera fractions: every output pixel against
/// `composite_source_texel` with the shift `round(frac · ts)`.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn sub_pixel_goldens_1920x1080() {
    let size = UVec2::new(1920, 1080);
    let mut renderer = Renderer::new(gpu(), None, &letterbox(UVec2::new(640, 360), 1));
    let fracs = [
        Vec2::ZERO,
        Vec2::new(0.25, 0.5),
        Vec2::new(0.5, 0.75),
        Vec2::new(0.75, 1.0 / 3.0),
        Vec2::new(1.0 / 3.0, 0.125),
    ];
    for (density, steps) in [(1u32, 0u32), (1, 1), (2, 1)] {
        let cfg = letterbox(UVec2::new(640, 360), density);
        let base = OutputPlan::new(&cfg, size, SRGB, 8192).layout;
        let layout = base.zoomed(steps);
        let ts = layout.texel_upscale().expect("an exact path");
        let mut shifts = Vec::new();
        for f in fracs {
            // World px whose texel position `camera · n` has the fraction `f` (the scene view
            // subtracts a whole number of texels, `floor(N / 2)`).
            let n = density as f32;
            let camera = (Vec2::new(500.0, 300.0) * n + f) / n;
            let (res, mut rw) = scene(&cfg, camera, None);
            set_zoom(&mut rw, steps);
            let (stats, out) = render(&mut renderer, &rw, &res, size, SRGB);
            let view = SceneView::new(camera, density, layout.scene_size());
            let shift = sub_pixel_shift(view.snap.frac, ts);
            let label = format!("D {density} steps {steps} frac {:?}", view.snap.frac);
            assert_eq!((stats.scale, stats.shift), (layout.scale, shift), "{label}");
            assert!((view.snap.frac - f).abs().max_element() < 1e-3, "{label}");
            let (scene, scene_width) = scene_pixels(&renderer);
            let expected = expected_frame(&scene, scene_width, &layout, &base, shift);
            assert_same(&out, &expected, size.x, &label);
            shifts.push(shift);
        }
        shifts.sort_by_key(|s| (s.x, s.y));
        shifts.dedup();
        assert!(
            shifts.len() >= 4,
            "D {density} steps {steps}: shifts {shifts:?}"
        );
    }
}

/// `IntegerCrop` under a zoom step at density 1 with odd internal sizes (camera ADR-0009 §10):
/// a rig framing `camera_view_info_for_mode` of the layout zooms, and its bounds clamp holds the
/// camera at the level's top-left (then bottom-right) corner. The level is drawn at whole world
/// px over the clear colour, which is the outside: no output pixel may show it, at the
/// texel-aligned camera phase and at sub-pixel phases (the bounds edge `delta` world px inside
/// the drawn edge, with a 1/256 px rest quantum, so the camera sits `delta` texels off the
/// grid and the composite shifts by `round(delta · S')`). The corner pixels still show the
/// level's edge texels (at most 2 texels in). 427×243 in 420×240 zooms S 1 to S' 2 (max ratio
/// 2) on both axes; 641×361 in 2800×800 zooms S 5 to S' 7 (max ratio 1.5). Both once showed a
/// whole physical px column (and row) of the outside at the top-left corner, at the aligned
/// phase and at the small `delta`, when the crop view's zoomed texels and the zoomed scene's
/// had different parities (their `floor(N/2)` centres half a texel apart). 321×181 in 1596×896
/// (S 5 to S' 7) needs the same parity step on both axes with a crop view that cuts no axis
/// (the whole layout), so the step cannot hinge on the crop view cutting an axis.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn integer_crop_zoom_never_shows_the_outside_of_the_level() {
    const INSIDE: Rgba = [40, 160, 90, 255];
    const OUTSIDE: Rgba = [250, 20, 200, 255];
    let level = UVec2::new(1600, 1000);
    let mut renderer = Renderer::new(gpu(), None, &letterbox(UVec2::new(640, 360), 1));
    let (mut frames, mut failures) = (0, Vec::new());
    for (internal, size, max_ratio, steps, deltas) in [
        (
            UVec2::new(427, 243),
            UVec2::new(420, 240),
            2.0f32,
            1u32,
            [0.0f32, 0.125, 0.375],
        ),
        (
            UVec2::new(641, 361),
            UVec2::new(2800, 800),
            1.5,
            2,
            [0.0, 0.0625, 0.375],
        ),
        (
            UVec2::new(321, 181),
            UVec2::new(1596, 896),
            1.5,
            2,
            [0.0, 0.0625, 0.375],
        ),
    ] {
        let cfg = ViewportConfig {
            internal_size: internal,
            scaling_mode: ScalingMode::IntegerCrop,
            clear_color: Color::from_rgba8(OUTSIDE[0], OUTSIDE[1], OUTSIDE[2], OUTSIDE[3]),
            ..ViewportConfig::default()
        };
        let layout = ViewportLayout::compute(&cfg, size);
        let view = camera_view_info_for_mode(&layout, ScalingMode::IntegerCrop, 1);
        let zoomed = layout.zoomed(steps);
        let ts = zoomed.texel_upscale().expect("an exact zoomed path");
        let (h_lo, h_hi) = view.zoomed(steps).half_extents(BoundsExtents::Exact);
        let max_ratio_milli = (max_ratio * 1000.0).round() as u32;
        for delta in deltas {
            for top_left in [true, false] {
                let label = format!(
                    "{internal} in {size} S' {} delta {delta} {}",
                    zoomed.scale,
                    if top_left { "top-left" } else { "bottom-right" }
                );
                let mut rig = CameraRig::new(CameraRigConfig {
                    zoom: ZoomConfig {
                        max_ratio,
                        ..ZoomConfig::default()
                    },
                    quantize: QuantizeConfig {
                        rest_quantum_px: Some(1.0 / 256.0),
                        ..QuantizeConfig::default()
                    },
                    ..CameraRigConfig::default()
                });
                rig.command(StampedCommand::now(CameraCommand::SetView(view)));
                rig.command(StampedCommand::now(CameraCommand::SetBounds {
                    rect: Some((Vec2::splat(delta), level.as_vec2() - delta)),
                    transition: BoundsTransition::Cut,
                }));
                rig.command(StampedCommand::now(CameraCommand::Zoom(ZoomRequest {
                    stop: ZoomStop::Steps(steps as u8),
                    mode: ZoomMode::Cut,
                })));
                let goal = if top_left {
                    Vec2::splat(-500.0)
                } else {
                    level.as_vec2() + 500.0
                };
                let targets = [CameraTarget::at_plane(goal)];
                let mut poses = Vec::new();
                for tick in 1..=4 {
                    poses.push(rig.step(&RigInput {
                        tick,
                        targets: &targets,
                        view,
                        prefs: CameraMotionPrefs::FULL,
                    }));
                }
                let pose = poses.pop().expect("a pose");
                assert_eq!(pose.zoom_steps, steps, "{label}");
                let camera = pose.position();
                let clamped = if top_left {
                    Vec2::splat(delta) + h_lo
                } else {
                    level.as_vec2() - delta - h_hi
                };
                assert_eq!(camera, clamped, "{label}: held at the corner");

                let mut assets = AssetServer::new("");
                let ground = assets.insert(ImageAsset::solid(level.x, level.y, INSIDE));
                let mut res = Resources::new();
                res.insert(assets);
                let mut rw = Resources::new();
                rw.insert(ExtractedSprites {
                    sprites: vec![sprite(&ground, 0.0, 0.0, RenderLayer::GROUND, 1)],
                });
                rw.insert(ExtractedView {
                    camera: ExtractedCamera {
                        position: camera,
                        zoom: 1,
                    },
                    viewport: cfg.clone(),
                });
                rw.insert(ExtractedViewZoom {
                    steps: pose.zoom_steps,
                    max_ratio_milli: Some(max_ratio_milli),
                });
                let (stats, out) = render(&mut renderer, &rw, &res, size, UNORM);
                let scene_view = SceneView::new(camera, 1, zoomed.scene_size());
                let shift = sub_pixel_shift(scene_view.snap.frac, ts);
                assert_eq!(
                    (stats.scale, stats.zoom_steps, stats.shift),
                    (zoomed.scale, steps, shift),
                    "{label}"
                );
                frames += 1;
                // Every pixel shows the level; name the screen-edge rows and columns that show
                // the outside whole.
                let outside = |x: u32, y: u32| pixel(&out, size.x, x, y) != INSIDE;
                let bad = (0..size.y)
                    .flat_map(|y| (0..size.x).map(move |x| (x, y)))
                    .filter(|&(x, y)| outside(x, y))
                    .count();
                if bad > 0 {
                    let (last_x, last_y) = (size.x - 1, size.y - 1);
                    let edges: Vec<&str> = [
                        ("column 0", (0..size.y).all(|y| outside(0, y))),
                        ("last column", (0..size.y).all(|y| outside(last_x, y))),
                        ("row 0", (0..size.x).all(|x| outside(x, 0))),
                        ("last row", (0..size.x).all(|x| outside(x, last_y))),
                    ]
                    .into_iter()
                    .filter_map(|(name, whole)| whole.then_some(name))
                    .collect();
                    failures.push(format!(
                        "{label}: camera {camera} (frac {}, shift {shift}): {bad} pixels show the \
                         outside, whole {edges:?}",
                        scene_view.snap.frac
                    ));
                    continue;
                }
                // The corner pixel shows the level's edge texels, so the clamp is what holds.
                let corner = if top_left {
                    IVec2::ZERO
                } else {
                    size.as_ivec2() - IVec2::ONE
                };
                let texel = scene_view.snap.texel_origin - IVec2::ONE
                    + composite_source_texel(&zoomed, shift, corner).expect("covered");
                let inset = if top_left {
                    texel
                } else {
                    level.as_ivec2() - IVec2::ONE - texel
                };
                assert!(
                    inset.cmpge(IVec2::ZERO).all() && inset.cmple(IVec2::splat(2)).all(),
                    "{label}: corner texel {texel}"
                );
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {frames} frames show the outside of the level:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
