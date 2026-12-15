//! GPU pins for lighting v1 plumbing (ADR-0007 milestone L1): lighting components, resources and
//! settings change no byte of any frame while no lighting pass exists.
//!
//! The suite drives the real extract systems (`extract_look`, `extract_lighting`,
//! `extract_sprites`) from an ECS `World`, so archetype moves caused by the new components are
//! covered too.
#![cfg(not(target_family = "wasm"))]

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{
    Color, Entity, RenderLayer, Resources, ScalingMode, Transform, ViewportConfig, World,
};
use engine_render::{
    Camera2d, DirectionalLight, EmissiveRect, ExitGroup, ExternalTarget, ExtractedLighting,
    ExtractedLitSprites, GpuContext, LightGlow, LightGroup, LightHeight, LightProxy,
    LightReference, LightingFrameStats, LightingTier, LitMode, LitSurface, LookFrameStats,
    LookQuality, LookSettings, PartShape, PointLight2d, ProxyPart, ReceiverMask, RenderFrameStats,
    RenderTarget, Renderer, ShadowCaster, ShadowSettings, SkyLight, SpotLight, Sprite,
    SpriteEmissive, extract_lighting, extract_look, extract_sprites, grade_lut_identity,
    read_texture_rgba8,
};
use glam::{IVec2, UVec2, Vec2, Vec3};

const LOGICAL: UVec2 = UVec2::new(64, 36);
const OUT: UVec2 = UVec2::new(128, 72);
const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

mod common;

fn gpu() -> GpuContext {
    common::gpu()
}

fn viewport() -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: Color::from_rgba8(10, 14, 20, 255),
        ..ViewportConfig::default()
    }
}

/// 17x25 tree: disc `(x - 8)^2 + (y - 8)^2 <= 36` plus trunk `x 7..10, y 14..23`, pivot `(8, 23)`.
fn tree_image() -> ImageAsset {
    let (w, h) = (17i32, 25i32);
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let in_disc = (x - 8) * (x - 8) + (y - 8) * (y - 8) <= 36;
            let in_trunk = (7..10).contains(&x) && (14..23).contains(&y);
            if in_disc || in_trunk {
                let i = ((y * w + x) * 4) as usize;
                let shade = 120 + (x * 7 + y * 3) as u8;
                rgba8[i..i + 4].copy_from_slice(&[shade, 40, 160, 255]);
            }
        }
    }
    ImageAsset {
        width: w as u32,
        height: h as u32,
        rgba8,
    }
}

/// Same size as the tree: red channel 255 on the trunk rows ("wood"), 0 elsewhere.
fn wood_mask() -> ImageAsset {
    let (w, h) = (17u32, 25u32);
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    for y in 14..23 {
        for x in 7..10 {
            let i = ((y * w + x) * 4) as usize;
            rgba8[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8,
    }
}

fn tree_proxy(mask: Handle<ImageAsset>) -> LightProxy {
    LightProxy::new(vec![
        ProxyPart::new(PartShape::Cylinder {
            center: Vec2::new(0.0, -1.5),
            radii: Vec2::new(1.5, 1.0),
            h: [0.0, 9.0],
        })
        .in_exit_group(ExitGroup(1)),
        ProxyPart::new(PartShape::Ellipsoid {
            center: Vec3::new(0.0, -1.0, 15.0),
            radii: Vec3::new(6.0, 4.0, 6.0),
        })
        .carved()
        .in_exit_group(ExitGroup(0)),
        // Receiver-only root flare.
        ProxyPart::new(PartShape::Box {
            min: Vec3::new(-3.0, -2.0, 0.0),
            max: Vec3::new(3.0, 0.0, 1.5),
        })
        .carved()
        .receiver_only()
        .in_exit_group(ExitGroup(1)),
    ])
    .with_normal_strength(0.5)
    .with_receiver_mask(ReceiverMask::new(mask, ExitGroup(1)))
}

/// The scene of every frame: ground, three tree casters and two overlapping point lights. With
/// `lighting`, the same entities also carry every lighting component, and lighting-only entities
/// and resources are added after them (so sprite entity ids match the plain world).
struct Scene {
    world: World,
    res: Resources,
    trees: Vec<Entity>,
}

fn build_scene(lighting: bool) -> Scene {
    let mut assets = AssetServer::new("");
    let ground = assets.insert(ImageAsset::solid(70, 42, [100, 150, 60, 255]));
    let decal = assets.insert(ImageAsset::solid(6, 3, [230, 200, 120, 255]));
    let tree = assets.insert(tree_image());
    let mask = assets.insert(wood_mask());
    let lut = assets.insert(grade_lut_identity(17));

    let mut world = World::new();
    world.spawn((
        Sprite::new(ground),
        Transform::from_xy(-2.0, -2.0),
        RenderLayer::GROUND,
    ));
    let decal_entity = world.spawn((
        Sprite::new(decal),
        Transform::from_xy(20.0, 26.0),
        RenderLayer::GROUND,
    ));
    let mut trees = Vec::new();
    for (x, y) in [(14.0, 24.0), (30.0, 25.0), (48.0, 22.0)] {
        trees.push(world.spawn((
            Sprite::new(tree.clone()).with_pivot(Vec2::new(8.0, 23.0)),
            Transform::from_xy(x, y),
            RenderLayer::ACTORS,
            ShadowCaster::new(0.35),
        )));
    }
    let lights = [
        world.spawn((
            PointLight2d::new(Color::rgb(1.0, 0.93, 0.55), 16.0)
                .with_intensity(0.8)
                .with_bands(4),
            Transform::from_xy(22.0, 15.0),
        )),
        world.spawn((
            PointLight2d::new(Color::rgb(0.5, 0.86, 0.67), 14.0)
                .with_intensity(0.6)
                .with_bands(3),
            Transform::from_xy(28.0, 18.0),
        )),
    ];
    // A spot light glows through `PostLights` as the point lights do, lighting on or off.
    let spot = world.spawn((
        SpotLight::new(Color::WHITE, 20.0, Vec3::new(0.0, 0.6, -0.8)).with_height(8.0),
        Transform::from_xy(40.0, 10.0),
    ));

    let mut res = Resources::new();
    res.insert(viewport());
    res.insert(Camera2d::new(Vec2::new(32.0, 18.0)));

    if lighting {
        for (i, &e) in trees.iter().enumerate() {
            world
                .insert(
                    e,
                    (
                        tree_proxy(mask.clone()),
                        LitSurface::new(LitMode::Proxy).with_readability_floor(0.15),
                        SpriteEmissive::new(vec![EmissiveRect::new(
                            IVec2::new(-2, -12),
                            IVec2::new(2, -9),
                        )])
                        .with_strength(1.5)
                        .with_tint(Color::from_rgba8(255, 190, 110, 255)),
                        LightGroup(100 + i as u32),
                    ),
                )
                .unwrap();
        }
        world
            .insert_one(decal_entity, LitSurface::new(LitMode::Ground))
            .unwrap();
        world
            .insert(lights[0], (LightHeight::screen(5.0), LightGlow::default()))
            .unwrap();
        world
            .insert_one(lights[1], LightHeight::ground(3.0))
            .unwrap();
        let sun = DirectionalLight::from_shadow_screen_angle(14.0, 60.0)
            .with_color(Vec3::new(1.0, 0.98, 0.94));
        let sky = SkyLight::new(Vec3::new(0.41, 0.47, 1.51), Vec3::new(0.25, 0.28, 0.9));
        world.spawn((sun,));
        world.spawn((DirectionalLight::from_shadow_screen_angle(30.0, 50.0)
            .with_intensity(0.25)
            .with_shadows(false),));
        world.insert_one(spot, LightGlow::default()).unwrap();
        res.insert(sky);
        res.insert(LightReference::new(&sun, sky));
    }

    // Kept for the lighting-only grade check below.
    res.insert(GradeLut(lut));
    res.insert(assets);
    Scene { world, res, trees }
}

struct GradeLut(Handle<ImageAsset>);

/// Shadows, grade (identity LUT), lights and vignette on, so the mask, grade, post target and
/// `PostLights` passes all run; lighting at its default (disabled).
fn base_look(scene: &Scene, quality: LookQuality) -> LookSettings {
    let mut s = LookSettings {
        quality,
        shadows: ShadowSettings {
            enabled: true,
            color: Color::from_rgba8(22, 36, 60, 255),
            opacity: 88.0 / 255.0,
            ..ShadowSettings::default()
        },
        ..LookSettings::default()
    };
    s.grade.enabled = true;
    s.grade.lut = Some(scene.res.get::<GradeLut>().unwrap().0.clone());
    s.lights.enabled = true;
    s.vignette.enabled = true;
    s.vignette.edge_opacity = 0.2;
    s
}

struct Frame {
    stats: RenderFrameStats,
    look: LookFrameStats,
    scene: Vec<u8>,
    out: Vec<u8>,
    has_lighting: bool,
    has_lit_sprites: bool,
}

fn render(renderer: &mut Renderer, scene: &mut Scene, look: Option<LookSettings>) -> Frame {
    if let Some(l) = look {
        scene.res.insert(l);
    } else {
        scene.res.remove::<LookSettings>();
    }
    let mut rw = Resources::new();
    extract_look(&scene.world, &scene.res, &mut rw);
    extract_lighting(&scene.world, &scene.res, &mut rw);
    extract_sprites(&scene.world, &scene.res, &mut rw);

    let out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("test_lighting_output"),
            size: wgpu::Extent3d {
                width: OUT.x,
                height: OUT.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target = RenderTarget::External(ExternalTarget {
        view: out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: OUT,
        format: OUT_FORMAT,
    });
    let stats = renderer.render_frame(&rw, &scene.res, &target);
    Frame {
        stats,
        look: renderer.look_stats(),
        scene: read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture())
            .expect("scene readback"),
        out: read_texture_rgba8(renderer.gpu(), &out_tex).expect("output readback"),
        has_lighting: rw.get::<ExtractedLighting>().is_some(),
        has_lit_sprites: rw.get::<ExtractedLitSprites>().is_some(),
    }
}

fn assert_same(actual: &[u8], expected: &[u8], width: u32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (a, e)) in actual.chunks(4).zip(expected.chunks(4)).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        assert_eq!(a, e, "{label}: pixel ({x}, {y})");
    }
}

fn assert_same_frame(renderer: &Renderer, got: &Frame, base: &Frame, label: &str) {
    assert_eq!(
        got.stats.draw_calls, base.stats.draw_calls,
        "{label}: draw_calls"
    );
    assert_eq!(
        got.look.extra_passes, base.look.extra_passes,
        "{label}: extra_passes"
    );
    assert_eq!(
        got.look.shadow_draws, base.look.shadow_draws,
        "{label}: shadow_draws"
    );
    assert_eq!(
        got.look.shadow_casters, base.look.shadow_casters,
        "{label}: shadow_casters"
    );
    assert_eq!(
        got.look.lights_drawn, base.look.lights_drawn,
        "{label}: lights_drawn"
    );
    assert_eq!(
        got.look.post_target_used, base.look.post_target_used,
        "{label}: post_target_used"
    );
    assert_eq!(got.look.graded, base.look.graded, "{label}: graded");
    assert_same(
        &got.scene,
        &base.scene,
        renderer.scene_target().size().x,
        &format!("{label}: scene"),
    );
    assert_same(&got.out, &base.out, OUT.x, &format!("{label}: output"));
}

/// Lighting off (default, quality `Off`, `mode_cap` `Off`, no `LookSettings`) with every lighting
/// component and resource present renders today's bytes and extracts nothing.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn lighting_disabled_with_proxies_present_is_byte_identical() {
    let mut renderer = Renderer::new(gpu(), None, &viewport());
    let mut plain = build_scene(false);
    let mut lit = build_scene(true);
    assert_eq!(plain.trees, lit.trees, "sprite entities must match");

    let default_look = base_look(&plain, LookQuality::High);
    let mut quality_off = base_look(&plain, LookQuality::Off);
    quality_off.lighting.enabled = true;
    let mut capped = base_look(&plain, LookQuality::High);
    capped.lighting.enabled = true;
    capped.lighting.mode_cap = LightingTier::Off;

    let reference = render(&mut renderer, &mut plain, Some(default_look.clone()));
    assert!(reference.look.shadow_draws > 0, "the mask pass must run");
    assert_eq!(
        reference.look.lights_drawn, 3,
        "both point lights and the spot must draw"
    );
    assert!(reference.look.graded && reference.look.post_target_used);

    let configs = [
        ("lighting default", Some(default_look)),
        ("enabled, quality Off", Some(quality_off.clone())),
        ("enabled, mode_cap Off", Some(capped.clone())),
        ("no LookSettings", None),
    ];
    for (label, look) in configs {
        let base = render(&mut renderer, &mut plain, look.clone());
        let got = render(&mut renderer, &mut lit, look);
        assert_same_frame(&renderer, &got, &base, label);
        assert_eq!(got.look.lighting, LightingFrameStats::default(), "{label}");
        assert_eq!(got.look.active.lighting, LightingTier::Off, "{label}");
        assert!(!got.has_lighting && !got.has_lit_sprites, "{label}");
    }

    // mode_cap Off with lighting enabled is exactly the disabled frame.
    let got = render(&mut renderer, &mut lit, Some(capped));
    assert_same_frame(&renderer, &got, &reference, "mode_cap Off vs disabled");
    let quality_off_disabled = {
        let mut l = quality_off.clone();
        l.lighting.enabled = false;
        render(&mut renderer, &mut plain, Some(l))
    };
    let got = render(&mut renderer, &mut lit, Some(quality_off));
    assert_same_frame(
        &renderer,
        &got,
        &quality_off_disabled,
        "quality Off: enabled vs disabled",
    );
    assert_eq!(got.look.extra_passes, 0);
}

/// ProxyMask projects shapes, while Lit shades receivers and only draws glow-marked halos.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn lighting_tiers_select_proxy_mask_and_report_extracted_rig() {
    let mut renderer = Renderer::new(gpu(), None, &viewport());
    let mut plain = build_scene(false);
    let mut lit = build_scene(true);
    let backend = renderer.gpu().adapter.get_info().backend;

    for (quality, tier) in [
        (LookQuality::High, LightingTier::Lit),
        (LookQuality::Medium, LightingTier::Lit),
        (LookQuality::Low, LightingTier::ProxyMask),
    ] {
        let label = format!("{quality:?} on {backend:?}");
        let disabled = base_look(&plain, quality);
        let mut enabled = disabled.clone();
        enabled.lighting.enabled = true;

        let base = render(&mut renderer, &mut plain, Some(disabled));
        let got = render(&mut renderer, &mut lit, Some(enabled));
        if tier == LightingTier::ProxyMask {
            assert_ne!(got.scene, base.scene, "{label}");
            assert!(!got.look.active.silhouettes);
        } else {
            assert_ne!(got.scene, base.scene);
            assert_eq!(got.look.lighting.occlusion_maps, 1);
            assert_eq!(
                got.look.lights_drawn, 2,
                "the point and spot source halos are drawn after grade"
            );
            assert!(!got.look.active.silhouettes);
        }
        assert_eq!(got.look.active.lighting, tier, "{label}");
        assert!(got.has_lighting && got.has_lit_sprites, "{label}");

        let l = got.look.lighting;
        assert_eq!(l.lit_sprites, 4, "{label}: three trees and the decal");
        assert_eq!(l.proxies, 3, "{label}");
        assert_eq!(l.proxy_parts, 9, "{label}");
        assert_eq!(l.receiver_masks, 3, "{label}");
        assert_eq!(l.emissive_sprites, 3, "{label}");
        assert_eq!(l.invalid_proxies, 0, "{label}");
        assert_eq!(l.directional_lights, 2, "{label}");
        assert_eq!(l.shadowed_directional_lights, 1, "{label}");
        assert!(l.has_reference, "{label}");
        assert!(!l.rig_is_reference, "{label}: two directional lights");
        if tier == LightingTier::Lit {
            assert_eq!((l.point_lights, l.glow_lights, l.spot_lights), (2, 2, 1));
        } else {
            assert_eq!((l.point_lights, l.glow_lights, l.spot_lights), (0, 0, 0));
        }
    }
}
