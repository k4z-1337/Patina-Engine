//! M7 native camera route. Read the actual external image, keeping the renderer,
//! extraction resources and output alive across changes of camera and post stack.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

mod common;

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, Transform, ViewportConfig, World};
use engine_mesh::{
    Camera3d, Mesh3d, Projection3d, RenderResolution3d, SkyDomeSettings3d, SkyMode3d,
    StandardMaterial3d, box_mesh,
};
use engine_render::mesh3d::{Mesh3dFrameStats, extract_mesh3d};
use engine_render::{
    BloomSettings, ExternalTarget, ExtractedUi, GradeSettings, LookSettings, RenderFrameStats,
    Renderer, SkyLight, Sprite, SpriteRect, UiQuad, extract_lighting, extract_look,
    extract_sprites, extract_view_zoom, grade_lut_from_fn, read_texture_rgba8, wgpu,
};
use glam::{IVec2, UVec2, Vec2, Vec3};

// 64×36 at 2× in a deliberately misproportioned, odd-sized output.
// The 128×72 aperture starts at (8,17). The extra row and column go bottom/right.
const OUTPUT: UVec2 = UVec2::new(145, 107);
const BAR: [u8; 4] = [239, 211, 143, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

fn native(scale_factor: f32, msaa_samples: u32) -> RenderResolution3d {
    RenderResolution3d::Native {
        scale_factor,
        msaa_samples,
    }
}

fn camera(resolution: RenderResolution3d) -> Camera3d {
    Camera3d {
        resolution,
        projection: Projection3d::Orthographic {
            vertical_size: 6.0,
            near: 0.1,
            far: 10.0,
        },
        sky_mode: SkyMode3d::SolidColor(Color::rgb(0.0, 0.0, 1.0)),
        ..Camera3d::default()
    }
}

fn target(renderer: &Renderer, size: UVec2) -> wgpu::Texture {
    renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_3d_m7_out"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
}

struct Fixture {
    adapter: wgpu::AdapterInfo,
    renderer: Renderer,
    world: World,
    res: Resources,
    extracted: Resources,
    out: wgpu::Texture,
}

impl Fixture {
    fn new(assets: AssetServer) -> Self {
        Self::with_gpu(assets, common::gpu_with_info())
    }

    fn with_gpu(
        assets: AssetServer,
        (gpu, adapter): (engine_render::GpuContext, wgpu::AdapterInfo),
    ) -> Self {
        let viewport = ViewportConfig {
            internal_size: UVec2::new(64, 36),
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            sharp_upscale_below_scale: None,
            clear_color: Color::from_rgba8(BAR[0], BAR[1], BAR[2], 73),
            ..ViewportConfig::default()
        };
        let renderer = Renderer::new(gpu, None, &viewport);
        let out = target(&renderer, OUTPUT);
        let mut res = Resources::new();
        res.insert(viewport);
        res.insert(assets);
        Self {
            adapter,
            renderer,
            world: World::new(),
            res,
            extracted: Resources::new(),
            out,
        }
    }

    // Full RGBA readbacks include the asymmetrical bars and off-centre edges.
    // Keep the per-pixel checks active on all devices, even outside the Mesa pin.
    fn golden(&self, label: &str, pixels: &[u8], expected: &str) {
        let actual = common::sha256_hex(pixels);
        let backend = self.adapter.backend;
        if common::resolve_pinned_sha256_policy_from_env(&self.adapter) {
            assert_eq!(actual, expected, "M7 {label} {backend:?}");
            eprintln!("[gpu_3d_m7] STRICT {label} {backend:?} sha256={actual}");
        } else {
            eprintln!(
                "{}",
                common::unpinned_m7_banner(&self.adapter, label, &actual, expected)
            );
        }
    }

    fn draw(&mut self) -> RenderFrameStats {
        extract_look(&self.world, &self.res, &mut self.extracted);
        extract_lighting(&self.world, &self.res, &mut self.extracted);
        extract_sprites(&self.world, &self.res, &mut self.extracted);
        extract_view_zoom(&self.world, &self.res, &mut self.extracted);
        extract_mesh3d(&self.world, &self.res, &mut self.extracted);
        self.renderer.render_to_external(
            &self.extracted,
            &self.res,
            &ExternalTarget {
                view: self
                    .out
                    .create_view(&wgpu::TextureViewDescriptor::default()),
                size: UVec2::new(self.out.width(), self.out.height()),
                format: self.out.format(),
            },
        )
    }

    fn read(&self, texture: &wgpu::Texture) -> Vec<u8> {
        read_texture_rgba8(self.renderer.gpu(), texture).unwrap()
    }

    fn frame(&mut self) -> Vec<u8> {
        let stats = self.draw();
        assert!(
            stats.rendered && stats.native_target_error.is_none(),
            "{stats:?}"
        );
        assert_eq!(stats.output_size, OUTPUT);
        let image = self.read(&self.out);
        for y in 0..OUTPUT.y {
            for x in 0..OUTPUT.x {
                if !(8..136).contains(&x) || !(17..89).contains(&y) {
                    assert_eq!(pixel(&image, x, y), BAR, "bar at ({x},{y})");
                }
            }
        }
        image
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_zoom_keeps_one_native_grade_and_bloom_chain() {
    use engine_render::{Camera2d, CameraZoom};

    let mut assets = AssetServer::new("");
    let lut = assets.insert(grade_lut_from_fn(2, |[r, g, b]| [b, g, r]));
    let mut f = Fixture::new(assets);
    f.world.spawn((camera(native(1.0, 1)), Transform::IDENTITY));
    let overlay = f.world.spawn((
        Camera2d::new(Vec2::ZERO),
        CameraZoom {
            steps: 0,
            max_ratio_milli: None,
        },
    ));
    f.res.insert(LookSettings {
        grade: GradeSettings {
            enabled: true,
            lut: Some(lut),
            ..GradeSettings::default()
        },
        bloom: BloomSettings {
            enabled: true,
            levels: 1,
            threshold: 0.1,
            intensity: 0.25,
            ..BloomSettings::default()
        },
        ..LookSettings::default()
    });
    let reference = f.frame();
    assert_eq!(pixel(&reference, 72, 53), [255, 0, 0, 255]);
    let post = f.renderer.post_target().unwrap().generation();
    let bloom = f.renderer.bloom_level0().unwrap().clone();
    assert_eq!(UVec2::new(bloom.width(), bloom.height()), OUTPUT);
    let mut allocations = f.renderer.scene_cache_stats().allocations;
    // Fill every zoom slot, revisit 1, evict 2 with 4, then request 2 again.
    // No sprites, so the only allocation on a miss is the logical scene target.
    for (steps, misses) in [
        (1, 1),
        (2, 1),
        (3, 1),
        (1, 0),
        (4, 1),
        (3, 0),
        (1, 0),
        (2, 1),
        (0, 0),
    ] {
        f.world.get::<&mut CameraZoom>(overlay).unwrap().steps = steps;
        let frame = f.draw();
        assert!(frame.rendered);
        assert_eq!(frame.zoom_steps, steps);
        let look = f.renderer.look_stats();
        assert!(look.graded && look.bloom_levels == 1);
        assert!(!f.renderer.mesh3d_stats().native_targets_rebuilt);
        assert_eq!(f.renderer.post_target().unwrap().generation(), post);
        allocations += misses;
        assert_eq!(
            f.renderer.scene_cache_stats().allocations,
            allocations,
            "zoom {steps}"
        );
        assert_eq!(f.renderer.bloom_level0(), Some(&bloom));
        assert!(
            f.read(&f.out) == reference,
            "native pixels changed at zoom {steps}"
        );
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_resize_releases_the_bloom_source_even_when_bloom_is_disabled() {
    let mut assets = AssetServer::new("");
    let lut = assets.insert(grade_lut_from_fn(2, |[r, g, b]| [b, g, r]));
    let mut f = Fixture::new(assets);
    f.world.spawn((camera(native(1., 1)), Transform::IDENTITY));
    let look = LookSettings {
        bloom: BloomSettings {
            enabled: true,
            levels: 1,
            threshold: 0.5,
            intensity: 0.25,
            ..BloomSettings::default()
        },
        ..LookSettings::default()
    };
    // Count only host-held bind groups, independent of outstanding GPU work.
    // The fixture owns its own instance. Change only the bars, keeping the
    // same scene, aperture, upscale, render scale and shader paths.
    let bindings = |f: &Fixture| {
        f.renderer
            .gpu()
            .instance
            .generate_report()
            .unwrap()
            .hub
            .bind_groups
            .num_kept_from_user
    };
    let smaller = UVec2::new(139, 95);
    // The first resize drops the bloom input and its level. On the return
    // trip also require the full-size grade scratch binding to go away.
    for (size, graded, released) in [(smaller, false, 2), (OUTPUT, true, 3)] {
        let mut settings = look.clone();
        settings.grade.enabled = graded;
        settings.grade.lut = Some(lut.clone());
        f.res.insert(settings);
        assert!(f.draw().rendered);
        assert_eq!(f.renderer.look_stats().bloom_levels, 1);
        assert_eq!(f.renderer.look_stats().graded, graded);
        f.res.remove::<LookSettings>();
        assert!(f.draw().rendered);
        assert_eq!(f.renderer.look_stats().bloom_levels, 0);
        let cached = bindings(&f);
        let old = f.renderer.post_target().unwrap().generation();

        f.out = target(&f.renderer, size);
        let resized = f.draw();
        assert!(resized.rendered && resized.native_target_error.is_none());
        assert_eq!(resized.output_size, size);
        assert_ne!(old, f.renderer.post_target().unwrap().generation());
        assert_eq!(f.renderer.look_stats().bloom_levels, 0);
        assert_eq!(
            bindings(&f) + released,
            cached,
            "superseded bloom or grade resource still bound"
        );
        assert!(f.renderer.bloom_level0().is_none());
        let dark = f.read(&f.out);
        assert!(f.draw().rendered);
        assert_eq!(f.read(&f.out), dark);
        assert_eq!(bindings(&f) + released, cached);
    }
}

fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
    assert!(x < OUTPUT.x && y < OUTPUT.y);
    let pos = usize::try_from((y * OUTPUT.x + x) * 4).unwrap();
    image[pos..pos + 4].try_into().unwrap()
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_direct_msaa_resolves_every_bar_after_resize_and_reuse() {
    let mut f = Fixture::new(AssetServer::new(""));
    let cam = f.world.spawn((camera(native(1., 1)), Transform::IDENTITY));
    f.out = target(&f.renderer, UVec2::new(139, 95));
    assert!(f.draw().rendered);
    let old = f.renderer.post_target().unwrap().generation();

    // The first frame at this size must resolve the entire attachment.
    // A scaled route would separately clear the bars during resampling.
    f.out = target(&f.renderer, OUTPUT);
    let direct = |f: &mut Fixture| {
        f.world.get::<&mut Camera3d>(cam).unwrap().resolution = native(1., 4);
        let image = f.frame(); // Checks every bar on the output.
        let s = f.renderer.mesh3d_stats();
        let fallback = f.renderer.msaa4_support().fallback_reason();
        assert_eq!(s.requested_samples, 4);
        assert_eq!(s.msaa_fallback, fallback);
        assert_eq!(s.msaa_samples, if fallback.is_some() { 1 } else { 4 });
        assert_eq!(s.native_size, OUTPUT);
        assert!(!s.native_resampled);
        eprintln!(
            "[gpu_3d_m7] direct resolve {:?} requested=4 actual={} fallback={fallback:?}",
            f.adapter.backend, s.msaa_samples
        );
        let post = f.renderer.post_target().unwrap();
        assert!(
            f.read(post.texture()) == image,
            "post and presented pixels differ"
        );
        for y in 17..89 {
            for x in 8..136 {
                assert_eq!(pixel(&image, x, y), BLUE, "aperture at ({x},{y})");
            }
        }
        post.generation()
    };
    let resized = direct(&mut f);
    assert_ne!(resized, old);

    // Write distinct bytes into the same resolve destination. GLES uses a
    // blit at pass end, so a lingering aperture scissor can leave these pink.
    let clear = f.res.get::<ViewportConfig>().unwrap().clear_color;
    f.res.get_mut::<ViewportConfig>().unwrap().clear_color = Color::rgb(1., 0., 1.);
    f.world.get::<&mut Camera3d>(cam).unwrap().resolution = native(1., 1);
    assert!(f.draw().rendered);
    let post = f.renderer.post_target().unwrap();
    assert_eq!(post.generation(), resized);
    let pink = f.read(post.texture());
    assert_eq!(pixel(&pink, 0, 0), [255, 0, 255, 255]);
    assert_eq!(pixel(&pink, OUTPUT.x - 1, OUTPUT.y - 1), [255, 0, 255, 255]);
    f.res.get_mut::<ViewportConfig>().unwrap().clear_color = clear;
    assert_eq!(direct(&mut f), resized);
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_camera_switch_resolves_mesh_and_sky_inside_the_aperture() {
    let mut assets = AssetServer::new("");
    let mesh = assets.insert(box_mesh(Vec3::new(2.0, 2.0, 0.5)));
    let mat = assets.insert(StandardMaterial3d {
        base_color: Color::BLACK,
        unlit: true,
        ..StandardMaterial3d::default()
    });
    let mut f = Fixture::new(assets);
    f.world.spawn((
        Mesh3d::single(mesh, mat),
        Transform::from_xyz(0.0, 0.0, -4.0).with_rotation_2d(std::f32::consts::FRAC_PI_4),
    ));
    f.world.spawn((
        Camera3d {
            sky_mode: SkyMode3d::SolidColor(Color::rgb(1.0, 0.0, 0.0)),
            ..camera(RenderResolution3d::PixelArtSceneTarget)
        },
        Transform::IDENTITY,
    ));
    let priority = f.world.spawn((
        Camera3d {
            active: false,
            order: -1,
            ..camera(native(1.0, 1))
        },
        Transform::IDENTITY,
    ));

    let before = f.frame();
    assert_eq!(pixel(&before, 72, 53), BLACK);
    assert_eq!(pixel(&before, 8, 17), [255, 0, 0, 255]);
    assert_eq!(f.renderer.mesh3d_stats().native_size, UVec2::ZERO);
    let before_scene = f.read(f.renderer.scene_target().color_texture());

    let support = f.renderer.msaa4_support();
    f.world.get::<&mut Camera3d>(priority).unwrap().active = true;
    for (label, scale, samples, size, expected) in [
        (
            "native",
            1.0,
            1,
            OUTPUT,
            "3b73f7d0551f8dbbd07f7df39ee29d42ed76bc45c47c3cb2ffb01b5e42d4e9c0",
        ),
        (
            "msaa4",
            1.0,
            4,
            OUTPUT,
            "d463a4e351c5f0079b34853d7e433347c8d994268567ea9f7ae870920e2f3562",
        ),
        (
            "half",
            0.5,
            4,
            UVec2::new(73, 54),
            "30f210fc528af1bb9c3c0d5514f648efd1dd18eb19bb8b4dc1cb8550b2449b45",
        ),
        (
            "double",
            2.0,
            1,
            UVec2::new(290, 214),
            "2ec3674a2596f5936e592447165857cb4bbe85a69c3e102c1a35e8ea9a667117",
        ),
    ] {
        f.world.get::<&mut Camera3d>(priority).unwrap().resolution = native(scale, samples);
        let image = f.frame();
        f.golden(label, &image, expected);
        let s = f.renderer.mesh3d_stats();
        assert!(s.active && f.renderer.look_stats().post_target_used);
        assert_eq!(s.drawn_submeshes, 1);
        assert_eq!(s.native_size, size);
        assert_eq!(s.native_resampled, size != OUTPUT);
        assert_eq!(s.requested_samples, samples);
        assert_eq!(s.msaa4_support, support);
        let fallback = if samples == 4 {
            support.fallback_reason()
        } else {
            None
        };
        assert_eq!(s.msaa_fallback, fallback);
        assert_eq!(s.msaa_samples, if fallback.is_some() { 1 } else { samples });
        let post = f.renderer.post_target().unwrap();
        assert_eq!(post.size(), OUTPUT);
        assert_eq!(post.texture().sample_count(), 1);
        assert_eq!(pixel(&image, 8, 17), BLUE);
        assert_eq!(pixel(&image, 135, 88), BLUE);
        // The rotated square has a projected half diagonal of 12√2 pixels
        // in BOTH axes. Using the whole output aspect stretches it horizontally.
        for (x, y) in [(60, 53), (84, 53), (72, 41), (72, 65)] {
            assert_eq!(pixel(&image, x, y), BLACK, "interior ({x},{y}) at {scale}");
        }
        for (x, y) in [(52, 53), (92, 53), (72, 33), (72, 73)] {
            assert_eq!(pixel(&image, x, y), BLUE, "exterior ({x},{y}) at {scale}");
        }
        if size == OUTPUT {
            let partial = (17..89)
                .flat_map(|y| (8..136).map(move |x| (x, y)))
                .filter(|&(x, y)| (1..255).contains(&pixel(&image, x, y)[2]))
                .count();
            if s.msaa_samples == 4 {
                assert!(
                    partial >= 32,
                    "only {partial} partially covered edge pixels"
                );
            } else {
                assert_eq!(partial, 0);
                // A 2× nearest-upscaled pixel camera cannot split a horizontal pair.
                assert!(
                    (8..136)
                        .step_by(2)
                        .any(|x| { pixel(&image, x, 54) != pixel(&image, x + 1, 54) }),
                    "native edge still on a 2× grid"
                );
            }
        }
        assert!(
            f.frame() == image,
            "unstable image at {scale}×, {samples} samples"
        );
        assert!(!f.renderer.mesh3d_stats().native_targets_rebuilt);
    }

    f.res.insert(SkyLight {
        sky: Vec3::new(0.10, 0.42, 0.98),
        ground_bounce: Vec3::new(0.08, 0.30, 0.72),
        intensity: 0.95,
    });
    f.res
        .insert(SkyDomeSettings3d::default().with_star_intensity(0.0));
    for samples in [1, 4] {
        *f.world.get::<&mut Camera3d>(priority).unwrap() = Camera3d {
            order: -1,
            resolution: native(1.0, samples),
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            ..Camera3d::default()
        };
        let sky = f.frame();
        assert!(f.renderer.mesh3d_stats().sky_drawn);
        assert_eq!(pixel(&sky, 72, 53), BLACK, "sky overwrote the foreground");
        let horizon = pixel(&sky, 24, 53);
        assert!(horizon[2] >= 175 && horizon[0] <= 120, "{horizon:?}");
    }
    f.res.remove::<SkyDomeSettings3d>();
    f.res.remove::<SkyLight>();
    f.world.get::<&mut Camera3d>(priority).unwrap().active = false;
    assert!(f.frame() == before, "pixel camera did not recover");
    assert!(f.read(f.renderer.scene_target().color_texture()) == before_scene);
    let s = f.renderer.mesh3d_stats();
    assert!(s.active && !s.sky_drawn && !f.renderer.look_stats().post_target_used);
    assert_eq!((s.native_size, s.msaa_samples), (UVec2::ZERO, 1));
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_overlay_then_grade_then_bloom_then_one_pixel_ui() {
    let mut assets = AssetServer::new("");
    let sprite = assets.insert(ImageAsset::solid(8, 8, [255, 0, 0, 128]));
    let ui_color = [109, 19, 221, 255];
    let ui = assets.insert(ImageAsset::solid(1, 1, ui_color));
    // On a two-node cube, min(r,b) at the corners interpolates to r*b.
    // Grading pure red and blue separately would give zero red in the overlap.
    let lut = assets.insert(grade_lut_from_fn(2, |[r, _, b]| [r.min(b), 191, 255 - b]));
    let mut f = Fixture::new(assets);
    f.world.spawn((camera(native(1.5, 4)), Transform::IDENTITY));
    let overlay = f.world.spawn((
        Sprite::new(sprite).with_pivot(Vec2::ZERO),
        Transform::from_xy(-4.0, -4.0),
        RenderLayer::ACTORS,
    ));
    let raw = f.frame();
    assert_eq!(pixel(&raw, 72, 53), [128, 0, 127, 255]);
    assert_eq!(pixel(&raw, 63, 53), BLUE);
    assert_eq!(f.renderer.mesh3d_stats().native_size, UVec2::new(218, 161));

    f.res.insert(LookSettings {
        grade: GradeSettings {
            enabled: true,
            lut: Some(lut),
            ..GradeSettings::default()
        },
        ..LookSettings::default()
    });
    let graded = f.frame();
    assert!(f.renderer.look_stats().graded);
    assert_eq!(pixel(&graded, 72, 53), [64, 191, 128, 255]);
    assert_eq!(pixel(&graded, 63, 53), [0, 191, 0, 255]);

    // Both ungraded colours and the graded backdrop fall below the threshold.
    // The graded overlay and the bright bars exceed it. Only the overlay is eligible.
    f.res.get_mut::<LookSettings>().unwrap().bloom = BloomSettings {
        enabled: true,
        threshold: 0.5,
        intensity: 0.25,
        levels: 1,
        ..BloomSettings::default()
    };
    f.extracted.insert(ExtractedUi {
        quads: vec![UiQuad::new(
            ui,
            SpriteRect::new(0, 0, 1, 1),
            IVec2::new(66, 47),
        )],
        scale: Some(1),
    });
    let lit = f.frame();
    f.golden(
        "overlay_grade_bloom_ui",
        &lit,
        "6726e4d142c561ccfd644decaf2bedc3983556be8ac6daca0d8ddb57ef40a38a",
    );
    assert_eq!(f.renderer.look_stats().bloom_levels, 1);
    let level = f.renderer.bloom_level0().unwrap();
    assert_eq!((level.width(), level.height()), (OUTPUT.x, OUTPUT.y));
    let bright = f.read(level);
    for y in 0..OUTPUT.y {
        for x in 0..OUTPUT.x {
            let expected = if (64..80).contains(&x) && (45..61).contains(&y) {
                [64, 191, 128, 255]
            } else {
                BLACK
            };
            assert_eq!(pixel(&bright, x, y), expected, "bright pass at ({x},{y})");
        }
    }
    assert_eq!(pixel(&lit, 66, 47), ui_color);
    for (x, y) in [(65, 47), (67, 47), (66, 46), (66, 48), (72, 53)] {
        assert_eq!(pixel(&lit, x, y), [80, 239, 160, 255], "glow at ({x},{y})");
    }
    assert_eq!(pixel(&lit, 63, 53), [0, 191, 0, 255]);

    // With only the bars above threshold, even the blurred chain must stay dark.
    f.extracted.remove::<ExtractedUi>();
    let bloom = &mut f.res.get_mut::<LookSettings>().unwrap().bloom;
    bloom.threshold = 0.7;
    bloom.levels = 3;
    assert!(f.frame() == graded, "bright bars leaked into the aperture");
    assert_eq!(f.renderer.look_stats().bloom_levels, 3);
    f.res.remove::<LookSettings>();
    assert!(f.frame() == raw, "stale post effect or UI");
    assert_eq!(f.renderer.look_stats().bloom_levels, 0);
    f.world.despawn(overlay).unwrap();
    assert_eq!(pixel(&f.frame(), 72, 53), BLUE, "stale sprite overlay");
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_native_transition_covers_the_graded_frame_once_and_leaves_ui_and_bars_alone() {
    use engine_render::{ScreenTransition, TransitionDirection, TransitionKind};
    use std::time::Duration;

    let mut assets = AssetServer::new("");
    let sprite = assets.insert(ImageAsset::solid(8, 8, [255, 0, 0, 255]));
    let ui_color = [109, 19, 221, 255];
    let ui = assets.insert(ImageAsset::solid(1, 1, ui_color));
    // Force green to 120 so a transition before the LUT cannot pass. Even
    // values in the graded image and cover make the halfway bytes exact.
    let lut = assets.insert(grade_lut_from_fn(2, |[r, _, b]| {
        [r.min(240), 120, b.min(240)]
    }));
    let mut f = Fixture::new(assets);
    f.world.spawn((camera(native(1., 1)), Transform::IDENTITY));
    f.res.insert(LookSettings {
        grade: GradeSettings {
            enabled: true,
            lut: Some(lut),
            ..GradeSettings::default()
        },
        ..LookSettings::default()
    });
    f.extracted.insert(ExtractedUi {
        quads: vec![UiQuad::new(
            ui,
            SpriteRect::new(0, 0, 1, 1),
            IVec2::new(66, 47),
        )],
        scale: Some(1),
    });
    for overlay in [false, true] {
        if overlay {
            f.world.spawn((
                Sprite::new(sprite.clone()).with_pivot(Vec2::ZERO),
                Transform::from_xy(-4., -4.),
                RenderLayer::ACTORS,
            ));
        }
        let plain = f.frame();
        assert_eq!(pixel(&plain, 8, 17), [0, 120, 240, 255]);
        if overlay {
            assert_eq!(pixel(&plain, 72, 53), [240, 120, 0, 255]);
        }
        let mut fade = ScreenTransition::new(
            TransitionKind::Fade,
            Color::from_rgba8(42, 82, 162, 255),
            TransitionDirection::Cover,
            Duration::from_secs(1),
        );
        fade.advance(Duration::from_millis(500));
        f.res.insert(fade);
        let half = f.frame();
        assert_eq!(pixel(&half, 8, 17), [21, 101, 201, 255]);
        if overlay {
            assert_eq!(pixel(&half, 72, 53), [141, 101, 81, 255]);
        }
        f.res
            .get_mut::<ScreenTransition>()
            .unwrap()
            .advance(Duration::from_millis(500));
        let covered = f.frame(); // Also checks every bar pixel.
        for y in 17..89 {
            for x in 8..136 {
                let expected = if (x, y) == (66, 47) {
                    ui_color
                } else {
                    [42, 82, 162, 255]
                };
                assert_eq!(
                    pixel(&covered, x, y),
                    expected,
                    "cover at ({x},{y}), overlay={overlay}"
                );
            }
        }
        assert!(f.frame() == covered, "completed Cover did not hold");
        f.res.remove::<ScreenTransition>();
        assert!(f.frame() == plain, "transition leaked into next frame");
    }

    // Cover 33 of the 128 aperture pixels starting at x=8. The boundary
    // at x=41 is inside a 2× sprite texel and depends on the bar offset.
    let mut wipe = ScreenTransition::new(
        TransitionKind::Wipe,
        Color::BLACK,
        TransitionDirection::Cover,
        Duration::from_secs(1),
    );
    wipe.advance(Duration::from_nanos(257_812_500)); // 33/128 of a second
    f.res.insert(wipe);
    let wiped = f.frame();
    assert_eq!(pixel(&wiped, 40, 53), BLACK);
    assert_eq!(pixel(&wiped, 41, 53), [0, 120, 240, 255]);
    f.res.remove::<ScreenTransition>();

    let plain = f.frame();
    let flash = || {
        ScreenTransition::new(
            TransitionKind::Flash,
            Color::WHITE,
            TransitionDirection::Reveal,
            Duration::from_secs(1),
        )
    };
    f.res.insert(engine_core::EffectPreferences {
        flash: false,
        ..Default::default()
    });
    f.res.insert(flash());
    assert!(f.frame() == plain);
    f.res.remove::<engine_core::EffectPreferences>();
    f.res.get_mut::<ViewportConfig>().unwrap().reduced_motion = true;
    f.res.insert(flash());
    assert!(f.frame() == plain);
    f.res.get_mut::<ViewportConfig>().unwrap().reduced_motion = false;
    f.res.insert(flash());
    let flashed = f.frame();
    assert_eq!(pixel(&flashed, 8, 17), [255; 4]);
    assert_eq!(pixel(&flashed, 72, 53), [255; 4]);
    assert_eq!(pixel(&flashed, 66, 47), ui_color);
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_scaled_mosaic_and_custom_transitions_use_the_graded_output_grid() {
    use engine_render::{ScreenTransition, TransitionDirection, TransitionKind};
    use std::time::Duration;

    let mut assets = AssetServer::new("");
    let sprite = assets.insert(ImageAsset::solid(8, 8, [255, 0, 0, 255]));
    let mesh = assets.insert(box_mesh(Vec3::splat(1.5)));
    let material = assets.insert(StandardMaterial3d {
        base_color: Color::BLACK,
        unlit: true,
        ..StandardMaterial3d::default()
    });
    // Red and blue have different offsets. Swapping channels before the LUT
    // would give different bytes from swapping the already graded image.
    let lut = assets.insert(grade_lut_from_fn(2, |[r, _, b]| {
        [
            if r == 0 { 18 } else { 206 },
            106,
            if b == 0 { 40 } else { 168 },
        ]
    }));
    let mut f = Fixture::new(assets);
    let cam = f.world.spawn((camera(native(0.5, 4)), Transform::IDENTITY));
    f.world.spawn((
        Mesh3d::single(mesh, material),
        Transform::from_xyz(-2.5, 0., -4.).with_rotation_2d(0.4),
    ));
    f.world.spawn((
        Sprite::new(sprite).with_pivot(Vec2::ZERO),
        Transform::from_xy(-4., -4.),
        RenderLayer::ACTORS,
    ));
    f.res.insert(LookSettings {
        grade: GradeSettings {
            enabled: true,
            lut: Some(lut),
            ..GradeSettings::default()
        },
        ..LookSettings::default()
    });
    let shader = r"
        @fragment fn fs_custom(i: FullscreenOut) -> @location(0) vec4<f32> {
            return source_pixel(vec2<i32>(i.clip_position.xy)).bgra;
        }";
    pollster::block_on(f.renderer.register_post_shader("swap", shader)).unwrap();
    let cover = |kind| {
        ScreenTransition::new(
            kind,
            Color::TRANSPARENT,
            TransitionDirection::Cover,
            Duration::ZERO,
        )
    };

    for (scale, size) in [(0.5, UVec2::new(73, 54)), (1.5, UVec2::new(218, 161))] {
        f.world.get::<&mut Camera3d>(cam).unwrap().resolution = native(scale, 4);
        let plain = f.frame();
        assert!(f.renderer.look_stats().graded);
        assert_eq!(pixel(&plain, 8, 17), [18, 106, 168, 255]); // sky
        assert_eq!(pixel(&plain, 42, 53), [18, 106, 40, 255]); // mesh
        assert_eq!(pixel(&plain, 72, 53), [206, 106, 40, 255]); // sprite

        f.res.insert(cover(TransitionKind::Mosaic { block_px: 9 }));
        let mosaic = f.frame();
        let mosaic_stats = f.renderer.mesh3d_stats();
        // The first red cell starts at 8 + 7*9 relative to the output origin.
        assert_ne!(pixel(&mosaic, 70, 53), pixel(&mosaic, 71, 53));
        assert_ne!(pixel(&mosaic, 71, 61), pixel(&plain, 71, 61));
        f.res.remove::<ScreenTransition>();
        assert!(f.frame() == plain, "stale mosaic at scale {scale}");

        f.res.insert(cover(TransitionKind::Custom("swap".into())));
        let custom = f.frame();
        for s in [mosaic_stats, f.renderer.mesh3d_stats()] {
            let fallback = f.renderer.msaa4_support().fallback_reason();
            assert!(s.active && s.native_resampled && !s.native_targets_rebuilt);
            assert_eq!(s.drawn_submeshes, 1);
            assert_eq!(s.native_size, size);
            assert_eq!(s.requested_samples, 4);
            assert_eq!(s.msaa_fallback, fallback);
            assert_eq!(s.msaa_samples, if fallback.is_some() { 1 } else { 4 });
        }
        let post = f.renderer.post_target().unwrap();
        assert_eq!(post.size(), OUTPUT);
        assert_eq!(post.texture().sample_count(), 1);
        // frame() has already checked every bar. Use the actual resampled
        // pixels as the oracle so this also covers antialiased mesh edges.
        for y in 17..89 {
            for x in 8..136 {
                let anchor = (8 + (x - 8) / 9 * 9, 17 + (y - 17) / 9 * 9);
                assert_eq!(
                    pixel(&mosaic, x, y),
                    pixel(&plain, anchor.0, anchor.1),
                    "mosaic {scale} at {x},{y}"
                );
                let [r, g, b, a] = pixel(&plain, x, y);
                assert_eq!(
                    pixel(&custom, x, y),
                    [b, g, r, a],
                    "custom {scale} at {x},{y}"
                );
            }
        }
        f.res.remove::<ScreenTransition>();
        assert!(f.frame() == plain, "stale custom effect at scale {scale}");
        eprintln!(
            "[gpu_3d_m7] mosaic + custom {:?} scale={scale} requested=4 actual={} fallback={:?}",
            f.adapter.backend, mosaic_stats.msaa_samples, mosaic_stats.msaa_fallback
        );
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_only_explicit_halos_reach_the_native_sprite_overlay() {
    use engine_render::{LightGlow, LookQuality, PointLight2d};

    let mut assets = AssetServer::new("");
    let sprite = assets.insert(ImageAsset::solid(8, 8, [255, 255, 255, 128]));
    let mut f = Fixture::new(assets);
    let mut settings = LookSettings {
        quality: LookQuality::High,
        ..Default::default()
    };
    settings.lighting.enabled = true;
    settings.lights.enabled = true;
    f.res.insert(settings);
    f.world.spawn((camera(native(0.5, 4)), Transform::IDENTITY));
    let lamp = f.world.spawn((
        PointLight2d::new(Color::rgb(1.0, 0.0, 0.0), 12.0),
        Transform::IDENTITY,
        LightGlow::new(1.0, 6.0),
    ));
    let pure = f.frame();
    assert_eq!(f.renderer.look_stats().lights_drawn, 0);
    assert_eq!(pixel(&pure, 72, 53), BLUE);

    let overlay = f.world.spawn((
        Sprite::new(sprite).with_pivot(Vec2::ZERO),
        Transform::from_xy(12.0, -4.0),
        RenderLayer::ACTORS,
    ));
    let with_glow = f.frame();
    assert_eq!(f.renderer.look_stats().lights_drawn, 1);
    assert_eq!(pixel(&with_glow, 72, 53), [255, 0, 255, 255]);
    assert_eq!(pixel(&with_glow, 87, 53), BLUE);
    assert_eq!(pixel(&with_glow, 7, 53), BAR);

    f.world.remove_one::<LightGlow>(lamp).unwrap();
    let ordinary = f.frame();
    assert_eq!(f.renderer.look_stats().lights_drawn, 0);
    assert_eq!(pixel(&ordinary, 72, 53), BLUE);
    assert_eq!(pixel(&ordinary, 100, 53), [128, 128, 255, 255]);
    f.world.despawn(overlay).unwrap();
    assert_eq!(f.frame(), pure);
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_native_refusals_log_once_per_reason_and_keep_current_frame_errors() {
    // This integration binary installs one logger. Capture only the errors
    // emitted directly by this thread so other GPU tests can run alongside.
    thread_local! {
        static ERRORS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    struct Refusals;
    impl log::Log for Refusals {
        fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
            meta.level() == log::Level::Error && meta.target() == "engine_render::renderer"
        }
        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                ERRORS.with_borrow_mut(|errors| errors.push(record.args().to_string()));
            }
        }
        fn flush(&self) {}
    }
    log::set_logger(&Refusals).unwrap();
    log::set_max_level(log::LevelFilter::Error);

    let mut f = Fixture::new(AssetServer::new(""));
    let cam = f.world.spawn((camera(native(1., 1)), Transform::IDENTITY));
    let before = f.frame();
    let refuse = |f: &mut Fixture, scale: f32, samples, code: &str, first: bool| {
        f.world.get::<&mut Camera3d>(cam).unwrap().resolution = native(scale, samples);
        let result = f.draw();
        assert!(!result.rendered);
        assert_eq!(result.draw_calls, 0);
        let err = result.native_target_error.unwrap();
        assert_eq!(err.code, code);
        let RenderResolution3d::Native {
            scale_factor,
            msaa_samples,
        } = err.resolution
        else {
            panic!("native request missing from {err}");
        };
        assert_eq!(scale_factor.to_bits(), scale.to_bits());
        assert_eq!(msaa_samples, samples);
        let messages = ERRORS.with_borrow_mut(std::mem::take);
        if first {
            assert_eq!(messages, [err.to_string()]);
        } else {
            assert!(messages.is_empty(), "repeated refusal: {messages:?}");
        }
    };

    let samples = "msaa_samples_invalid";
    let scale = "native_scale_invalid";
    refuse(&mut f, 1., 2, samples, true);
    refuse(&mut f, 1., 8, samples, false);
    refuse(&mut f, f32::NAN, 1, scale, true);
    refuse(&mut f, f32::NAN, 1, scale, false);
    refuse(&mut f, 1., 2, samples, true);
    assert!(f.read(&f.out) == before);
    f.world.get::<&mut Camera3d>(cam).unwrap().resolution = native(1., 1);
    assert!(f.frame() == before);
    refuse(&mut f, 1., 2, samples, true);
    f.world.get::<&mut Camera3d>(cam).unwrap().active = false;
    assert!(f.draw().rendered);
    f.world.get::<&mut Camera3d>(cam).unwrap().active = true;
    refuse(&mut f, 1., 2, samples, true);
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_refused_shadow_instances_skip_attachment_setup_and_recover() {
    use engine_mesh::MeshInstanceGpu;
    use engine_render::{DirectionalLight, mesh3d::DirectionalShadowSettings3d};

    // The main and shadow draws each fit separately. Together they fill the
    // device buffer at 1024 casters and exceed it by two instances at 1025.
    const LIMIT: u64 = 2048 * MeshInstanceGpu::STRIDE;
    let (mut gpu, adapter) = common::gpu_with_info();
    (gpu.device, gpu.queue) =
        pollster::block_on(gpu.adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("m7_bounded_instances"),
            required_limits: wgpu::Limits {
                max_buffer_size: LIMIT,
                ..wgpu::Limits::downlevel_webgl2_defaults()
            },
            ..Default::default()
        }))
        .unwrap();
    assert_eq!(gpu.device.limits().max_buffer_size, LIMIT);
    let mut assets = AssetServer::new("");
    let caster = (
        Mesh3d::single(
            assets.insert(box_mesh(Vec3::splat(0.1))),
            assets.insert(StandardMaterial3d::default()),
        ),
        Transform::from_xyz(0.0, 0.0, -4.0),
    );
    let mut f = Fixture::with_gpu(assets, (gpu, adapter));
    f.world.spawn((camera(native(0.5, 4)), Transform::IDENTITY));
    let before = f.frame();
    f.world.spawn((DirectionalLight::from_angles(90.0, 45.0),));
    f.res
        .insert(DirectionalShadowSettings3d::one_cascade().with_resolution(256));
    for _ in 0..1024 {
        f.world.spawn(caster.clone());
    }
    let extra = f.world.spawn(caster);
    for _ in 0..2 {
        assert!(!f.draw().rendered);
        let stats = f.renderer.mesh3d_stats();
        let error = stats.limit_error.unwrap();
        assert_eq!(error.resource, "instance_buffer_bytes");
        assert_eq!(error.maximum, LIMIT);
        assert_eq!(error.requested, Some(2050 * MeshInstanceGpu::STRIDE));
        assert!(!stats.active && !stats.native_targets_rebuilt);
        assert_eq!(f.read(&f.out), before);
        assert!(f.renderer.shadow_bind_group_uses_fallback_3d());
        // Also catches allocate-then-drop, invisible in the final resident bytes.
        assert_eq!(f.renderer.shadow_frame_bind_group_generation_3d(), 0);
    }
    f.world.despawn(extra).unwrap();
    for rebuilt in [true, false] {
        assert!(f.draw().rendered);
        let s = f.renderer.mesh3d_stats();
        assert!(s.limit_error.is_none() && s.active);
        assert_eq!(s.drawn_submeshes, 1024);
        assert_eq!(s.shadow_passes, 1);
        assert_eq!(s.native_targets_rebuilt, rebuilt);
        assert_eq!(f.renderer.shadow_frame_bind_group_generation_3d(), 1);
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_oversized_scale_preserves_output_and_recovers_on_resize_or_deactivation() {
    let mut f = Fixture::new(AssetServer::new(""));
    let cam = f.world.spawn((camera(native(1.0, 1)), Transform::IDENTITY));
    // A real, legal, narrow attachment. Only the proposed 2× intermediate is too large.
    let limit = f.renderer.gpu().max_texture_dimension();
    let wide = UVec2::new(limit / 2 + 1, 36);
    f.out = target(&f.renderer, wide);
    assert!(f.draw().rendered);
    assert_eq!(f.renderer.mesh3d_stats().native_size, wide);
    assert!(f.renderer.look_stats().post_target_used);
    let before = f.read(&f.out);
    assert!(before.as_chunks::<4>().0.contains(&BLUE));
    let request = native(2.0, 4);
    {
        let mut c = f.world.get::<&mut Camera3d>(cam).unwrap();
        c.resolution = request;
        c.sky_mode = SkyMode3d::SolidColor(Color::BLACK);
    }
    let refused = f.draw();
    assert!(!refused.rendered);
    assert_eq!(refused.draw_calls, 0);
    let err = refused.native_target_error.unwrap();
    assert_eq!(err.code, "native_target_too_large");
    assert_eq!(
        (err.output, err.max_edge, err.resolution),
        (wide, limit, request)
    );
    assert!(!err.hint.is_empty());
    assert_eq!(f.renderer.mesh3d_stats(), Mesh3dFrameStats::default());
    assert!(!f.renderer.look_stats().post_target_used);
    assert!(
        f.read(&f.out) == before,
        "refusal changed the external target"
    );

    f.out = target(&f.renderer, OUTPUT);
    let recovered = f.frame();
    assert_eq!(pixel(&recovered, 72, 53), BLACK);
    assert_eq!(f.renderer.mesh3d_stats().native_size, OUTPUT * 2);
    assert!(f.renderer.mesh3d_stats().native_targets_rebuilt);

    f.world.get::<&mut Camera3d>(cam).unwrap().active = false;
    let inactive = f.frame();
    assert_eq!(f.renderer.mesh3d_stats(), Mesh3dFrameStats::default());
    assert!(!f.renderer.look_stats().post_target_used);
    assert_eq!(pixel(&inactive, 72, 53), BAR);
    f.world.get::<&mut Camera3d>(cam).unwrap().active = true;
    assert!(f.frame() == recovered);
}

// Keep the renderer, extraction state and external texture alive. The native
// frame must overwrite this same texture before the first returning 2D frame.
fn populated_2d_round_trip(
    f: &mut Fixture,
    world: &mut World,
    res: &mut Resources,
    size: UVec2,
    shift: IVec2,
) -> (Vec<u8>, Vec<u8>) {
    f.out = target(&f.renderer, size);
    let mut switch_world = |f: &mut Fixture| {
        std::mem::swap(&mut f.world, world);
        std::mem::swap(&mut f.res, res);
    };
    let mut capture_2d = |f: &mut Fixture| {
        switch_world(f);
        let stats = f.draw();
        switch_world(f);
        assert!(
            stats.rendered && stats.native_target_error.is_none(),
            "{stats:?}"
        );
        assert_eq!(stats.output_size, size);
        assert_eq!(stats.sprites.drawn, 4);
        assert_eq!(stats.scale, size.x / common::CANONICAL_LOGICAL_SIZE.x);
        assert_eq!(stats.shift, shift);
        assert!(
            f.extracted
                .get::<engine_render::mesh3d::ExtractedScene3d>()
                .is_none()
        );
        assert_eq!(f.renderer.mesh3d_stats(), Mesh3dFrameStats::default());
        assert!(!f.renderer.look_stats().post_target_used);
        (
            f.read(f.renderer.scene_target().color_texture()),
            f.read(&f.out),
        )
    };

    let (scene, output) = capture_2d(f);
    let stats = f.draw();
    assert!(
        stats.rendered && stats.native_target_error.is_none(),
        "{stats:?}"
    );
    let mesh = f.renderer.mesh3d_stats();
    assert!(mesh.active && f.renderer.look_stats().post_target_used);
    assert_eq!(mesh.native_size, size);
    assert_eq!(mesh.drawn_submeshes, 1);
    assert_eq!(stats.sprites.drawn, 0);
    let image = f.read(&f.out);
    let pixels = image.as_chunks::<4>().0;
    assert_eq!(pixels[0], BLUE);
    assert_eq!(
        pixels[pixels.len() / 2 + usize::try_from(size.x / 2).unwrap()],
        BLACK
    );
    assert!(image != output, "native frame left the 2D output intact");

    let (after_scene, after_output) = capture_2d(f);
    assert!(
        scene == after_scene,
        "2D scene changed after native 3D at {size}"
    );
    assert!(
        output == after_output,
        "2D output changed after native 3D at {size}"
    );
    (after_scene, after_output)
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m7_populated_2d_native_3d_round_trip_preserves_five_digests() {
    let mut assets = AssetServer::new("");
    let mesh = assets.insert(box_mesh(Vec3::new(2.0, 2.0, 0.5)));
    let mat = assets.insert(StandardMaterial3d {
        base_color: Color::BLACK,
        unlit: true,
        ..StandardMaterial3d::default()
    });
    let mut f = Fixture::new(assets);
    f.world.spawn((
        Mesh3d::single(mesh, mat),
        Transform::from_xyz(0.0, 0.0, -4.0),
    ));
    f.world.spawn((camera(native(1.0, 1)), Transform::IDENTITY));
    let pinned = common::resolve_pinned_sha256_policy_from_env(&f.adapter);

    let (_, mut world, mut res) = common::build_canonical_2d_fixture();
    let (scene, out) = populated_2d_round_trip(
        &mut f,
        &mut world,
        &mut res,
        common::CANONICAL_OUTPUT_SIZE,
        IVec2::ZERO,
    );
    common::assert_conformant_canonical_2d_frame(&scene, &out);
    let scene_sha = common::sha256_hex(&scene);
    let out_sha = common::sha256_hex(&out);
    if pinned {
        assert_eq!(scene_sha, common::EXPECTED_2D_SCENE_SHA256);
        assert_eq!(out_sha, common::EXPECTED_2D_OUTPUT_SHA256);
        eprintln!(
            "[gpu_3d_m7] STRICT canonical_d1 {:?} scene_sha256={scene_sha} output_sha256={out_sha}",
            f.adapter.backend
        );
    } else {
        eprintln!(
            "{}",
            common::format_unpinned_2d_sha256_skip_banner(
                "gpu_3d_m7",
                &f.adapter,
                true,
                &scene_sha,
                &out_sha,
                "canonical_d1 invariants and native round-trip bytes verified",
            )
        );
    }

    let (_, mut world, mut res) = common::build_fractional_density2_2d_fixture();
    let (scene, integer) = populated_2d_round_trip(
        &mut f,
        &mut world,
        &mut res,
        common::FRAC_D2_INT_OUTPUT_SIZE,
        common::FRAC_D2_EXPECTED_SHIFT,
    );
    let (filtered_scene, filtered) = populated_2d_round_trip(
        &mut f,
        &mut world,
        &mut res,
        common::FRAC_D2_FILT_OUTPUT_SIZE,
        IVec2::ZERO,
    );
    assert!(
        scene == filtered_scene,
        "fractional scene changed with composite size"
    );
    common::assert_conformant_fractional_density2_2d_frame(&scene, &integer, &filtered);
    let scene_sha = common::sha256_hex(&scene);
    let int_sha = common::sha256_hex(&integer);
    let filt_sha = common::sha256_hex(&filtered);
    if pinned {
        assert_eq!(scene_sha, common::EXPECTED_2D_FRAC_D2_SCENE_SHA256);
        assert_eq!(int_sha, common::EXPECTED_2D_FRAC_D2_OUTPUT_SHA256);
        assert_eq!(filt_sha, common::EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256);
        eprintln!(
            "[gpu_3d_m7] STRICT frac_d2 {:?} scene_sha256={scene_sha} output_sha256={int_sha} filt_output_sha256={filt_sha}",
            f.adapter.backend
        );
    } else {
        eprintln!(
            "{}",
            common::format_unpinned_2d_frac_d2_sha256_skip_banner(
                "gpu_3d_m7",
                &f.adapter,
                true,
                (&scene_sha, &int_sha, &filt_sha),
                "frac_d2 invariants and native round-trip bytes verified",
            )
        );
    }
}
