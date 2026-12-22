//! GPU checks for the authored sky and local lights in the real 3D pass.
//! Local lights carry zero radial bands.
//! Compare with directional lights at known linear intensities so both sides
//! undergo the same BRDF, tone mapping, sRGB conversion and quantization.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

use engine_assets::AssetServer;
use engine_core::{
    Color, RenderOrderKey3d, Resources, Transform, ViewportConfig, World,
    world_space::PixelsPerMeter,
};
use engine_mesh::{
    AuthoredCamera3d, AuthoredLight3d, AuthoredProjection3d, AuthoredRenderResources3d, Camera3d,
    Light3d, LightKind3d, Mesh3d, Projection3d, SkyMode3d, StandardMaterial3d, plane,
};
use engine_render::{
    DirectionalLight, ExternalTarget, PointLight2d, RenderTarget, Renderer, SkyLight, SpotLight,
    extract_lighting, extract_look, extract_sprites, extract_view_zoom, light_band,
    mesh3d::{
        ExtractedLocalLightKind3d, ExtractedScene3d, apply_authored_render_resources_3d,
        extract_mesh3d, yup_meters_to_ground_light,
    },
    read_texture_rgba8, wgpu,
};
use glam::{Quat, UVec2, Vec2, Vec3};

mod common;

const SIDE: u32 = 33;
const RADIUS: f32 = 4.0;
const POWER: f32 = 0.5;
const OUTPUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[derive(Debug, Clone, Copy)]
enum Lamp {
    Reference,
    Authored(LightKind3d),
    Legacy { spot: bool, bands: u32 },
}

impl Lamp {
    fn spawn(self, world: &mut World, height: f32, expected: f32) {
        let key = RenderOrderKey3d::root(3);
        match self {
            Self::Reference if expected == 0.0 => {}
            Self::Reference => {
                // +Z in legacy XYH maps to +Y in the 3D light rig.
                world.spawn((
                    key,
                    DirectionalLight::new(Vec3::Z)
                        .with_intensity(POWER * expected)
                        .with_shadows(false),
                ));
            }
            Self::Authored(kind) => {
                let light = Light3d::from_authored(AuthoredLight3d {
                    kind,
                    radius_m: f64::from(RADIUS),
                    intensity: f64::from(POWER),
                    direction: if kind == LightKind3d::Spot {
                        [0., -1., 0.]
                    } else {
                        [0., 1., 0.]
                    },
                    shadows: false,
                    ..Default::default()
                })
                .unwrap();
                let local = kind != LightKind3d::Directional;
                assert_eq!(light.radial_attenuation(height), local.then_some(expected));
                world.spawn((key, Transform::from_xyz(0., height, 0.), light));
            }
            Self::Legacy { spot, bands } => {
                let ppm = PixelsPerMeter::DEFAULT;
                let radius = RADIUS * ppm.as_f32();
                let (tf, h) = yup_meters_to_ground_light(height * Vec3::Y, ppm);
                assert_eq!(light_band(height, RADIUS, bands), expected);
                // Exercise the extractor's own lower bound, even for a raw zero.
                if spot {
                    let mut light =
                        SpotLight::new(Color::WHITE, radius, Vec3::NEG_Z).with_intensity(POWER);
                    light.bands = bands;
                    world.spawn((key, tf, h, light));
                } else {
                    let mut light = PointLight2d::new(Color::WHITE, radius).with_intensity(POWER);
                    light.bands = bands;
                    world.spawn((key, tf, h, light));
                }
            }
        }
    }

    fn check_extraction(self, scene: &ExtractedScene3d, height: f32) {
        assert_eq!(scene.lights.lamp_scale, 1.0);
        assert_eq!(scene.lights.sky, SkyLight::default());
        assert!(!scene.lights.has_reference);
        let (spot, bands) = match self {
            Self::Authored(LightKind3d::Point) => (false, 0),
            Self::Authored(LightKind3d::Spot) => (true, 0),
            Self::Legacy { spot, bands } => (spot, bands.max(1)),
            Self::Reference | Self::Authored(LightKind3d::Directional) => {
                assert!(scene.lights.locals.is_empty());
                return;
            }
        };
        assert!(scene.lights.directionals.is_empty());
        let [local] = scene.lights.locals.as_slice() else {
            panic!("expected one {self:?}")
        };
        assert_eq!(local.position_yup, Vec3::Y * height);
        assert_eq!(local.radius_m, RADIUS);
        assert_eq!(local.bands, bands);
        assert_eq!(local.color_times_intensity, Vec3::splat(POWER));
        match local.kind {
            ExtractedLocalLightKind3d::Point => assert!(!spot),
            ExtractedLocalLightKind3d::Spot {
                direction_yup,
                cos_inner,
                cos_outer,
            } => {
                assert!(spot);
                assert_eq!(direction_yup, Vec3::NEG_Y);
                assert!(cos_outer < cos_inner && cos_inner < 1.0);
            }
        }
    }
}

fn square_target() -> (ViewportConfig, Renderer, wgpu::Texture, RenderTarget) {
    let viewport = ViewportConfig {
        internal_size: UVec2::splat(SIDE),
        scene_density: 1,
        clear_color: Color::BLACK,
        ..Default::default()
    };
    let renderer = Renderer::new(common::gpu(), None, &viewport);
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("authored 3D lighting probes"),
            size: wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTPUT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target = RenderTarget::External(ExternalTarget {
        view: texture.create_view(&Default::default()),
        size: viewport.internal_size,
        format: OUTPUT,
    });
    (viewport, renderer, texture, target)
}

fn extract(world: &World, res: &Resources) -> Resources {
    let mut rw = Resources::new();
    extract_look(world, res, &mut rw);
    extract_lighting(world, res, &mut rw);
    extract_sprites(world, res, &mut rw);
    extract_view_zoom(world, res, &mut rw);
    extract_mesh3d(world, res, &mut rw);
    rw
}

fn centre_pixel(renderer: &Renderer, texture: &wgpu::Texture) -> [u8; 4] {
    let rgba = read_texture_rgba8(renderer.gpu(), texture).unwrap();
    assert_eq!(
        u64::try_from(rgba.len()).unwrap(),
        u64::from(SIDE * SIDE) * 4
    );
    let centre = usize::try_from(SIDE * SIDE / 2).unwrap();
    let pixel = rgba.as_chunks::<4>().0[centre];
    assert_eq!(pixel[3], 255);
    pixel
}

#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
#[test]
fn gpu_authored_wide_orthographic_sky_preserves_zenith_and_nadir() {
    let (viewport, mut renderer, texture, target) = square_target();
    let mut res = Resources::new();
    res.insert(viewport);
    res.insert(AssetServer::new(""));
    apply_authored_render_resources_3d(
        &mut res,
        &AuthoredRenderResources3d::v1(SkyMode3d::ProceduralAtmosphere),
    );

    // These exact rotations point camera -Z along +Y and -Y. All orthographic
    // rays are parallel, so changing the aperture cannot change either colour.
    let mut poles = |vertical_size| {
        let camera = AuthoredCamera3d {
            projection: AuthoredProjection3d::Orthographic,
            vertical_size,
            near: 0.1,
            far: 20_000.,
            ..Default::default()
        }
        .derive_camera()
        .unwrap();
        [
            Quat::from_xyzw(0.5, 0.5, -0.5, 0.5),
            Quat::from_xyzw(-0.5, 0.5, 0.5, 0.5),
        ]
        .map(|rotation| {
            let pose = Transform {
                rotation,
                ..Transform::IDENTITY
            };
            let mut world = World::new();
            world.spawn((RenderOrderKey3d::root(1), pose, camera.clone()));
            let rw = extract(&world, &res);
            renderer.render_frame(&rw, &res, &target);
            let stats = renderer.mesh3d_stats();
            assert!(stats.active && stats.sky_drawn);
            centre_pixel(&renderer, &texture)
        })
    };
    let reference = poles(2.);
    // At 20 km the view-projection determinant is about 5e-13. Substituting
    // the identity inverse here would turn both directions into the horizon.
    let wide = poles(20_000.);
    for [up, down] in [reference, wide] {
        assert!(
            up[2] > down[2].saturating_add(16),
            "zenith {up:?}, nadir {down:?}"
        );
    }
    assert_eq!(wide, reference);
}

#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
#[test]
fn gpu_authored_local_lights_use_linear_falloff_and_legacy_lights_keep_bands() {
    let (viewport, mut renderer, texture, target) = square_target();
    // Odd aperture and an exact unit quaternion permuting the axes put the
    // centre sample at (0,0,0) on the +Y plane. The shader's coincident-light
    // fallback is also +Y. Moving only the lamp keeps N·L and spot cone at 1.
    let camera = Camera3d {
        sky_mode: SkyMode3d::SolidColor(Color::BLACK),
        projection: Projection3d::Orthographic {
            vertical_size: 2.,
            near: 0.1,
            far: 16.,
        },
        ..Default::default()
    };
    let pose = Transform {
        rotation: Quat::from_xyzw(-0.5, 0.5, 0.5, 0.5),
        ..Transform::from_xyz(0., 8., 0.)
    };
    let mut assets = AssetServer::new("");
    let floor = assets.insert(plane(Vec2::splat(2.0)));
    let materials = [
        (
            "PBR",
            assets.insert(StandardMaterial3d::pbr(Color::WHITE, 1.0)),
        ),
        (
            "StylizedBanded",
            assets.insert(StandardMaterial3d::stylized_banded(Color::WHITE, 3, 0., 0.)),
        ),
    ];
    let mut res = Resources::new();
    res.insert(viewport);
    res.insert(assets);
    apply_authored_render_resources_3d(&mut res, &AuthoredRenderResources3d::v1(camera.sky_mode));
    res.insert(SkyLight::default()); // Test only. Remove all ambient irradiance.

    for (name, material) in materials {
        let mesh = Mesh3d::single(floor.clone(), material);
        let mut probe = |lamp: Lamp, height: f32, expected: f32| {
            let mut world = World::new();
            world.spawn((RenderOrderKey3d::root(1), pose, camera.clone()));
            world.spawn((RenderOrderKey3d::root(2), Transform::IDENTITY, mesh.clone()));
            lamp.spawn(&mut world, height, expected);
            let rw = extract(&world, &res);
            let scene = rw.get::<ExtractedScene3d>().unwrap();
            lamp.check_extraction(scene, height);
            renderer.render_frame(&rw, &res, &target);
            let stats = renderer.mesh3d_stats();
            assert!(stats.active);
            assert_eq!(stats.drawn_submeshes, 1);
            assert_eq!(stats.shadow_passes, 0);
            assert_eq!(
                stats.local_lights,
                u32::try_from(scene.lights.locals.len()).unwrap()
            );
            assert_eq!(
                stats.directional_lights,
                u32::try_from(scene.lights.directionals.len()).unwrap()
            );
            centre_pixel(&renderer, &texture)
        };

        let [dark, quarter, half, five_eighths, three_quarters, full] =
            [0., 0.25, 0.5, 0.625, 0.75, 1.].map(|factor| probe(Lamp::Reference, 0., factor));
        assert_eq!(dark, [0, 0, 0, 255]);
        for c in 0..3 {
            let levels = [dark, quarter, half, five_eighths, three_quarters, full].map(|p| p[c]);
            assert!(
                levels.windows(2).all(|w| w[1].saturating_sub(w[0]) > 2),
                "{name}: {levels:?}"
            );
        }
        // The coincident fallback and this nonzero normalized vector take
        // different shader paths. Both distances and factors are exact f32.
        let near_factor = 4095.0 / 4096.0;
        let near = probe(Lamp::Reference, 0., near_factor);
        let mut check = |lamp: Lamp, height, factor, reference: [u8; 4]| {
            let actual = probe(lamp, height, factor);
            // One sRGB code per channel for quantization, exact black at or beyond the radius.
            let tolerance = u8::from(factor != 0.);
            assert!(
                actual
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.abs_diff(b) <= tolerance),
                "{name} {lamp:?} at {height} m, factor {factor}: {actual:?} vs {reference:?}"
            );
        };
        for kind in [LightKind3d::Point, LightKind3d::Spot] {
            for (height, factor, reference) in [
                (0., 1., full),
                (1.0 / 1024.0, near_factor, near),
                (1., 0.75, three_quarters),
                (1.5, 0.625, five_eighths), // Also rejects accidental four-band quantization.
                (3., 0.25, quarter),
                (4., 0., dark),
                (5., 0., dark),
            ] {
                check(Lamp::Authored(kind), height, factor, reference);
            }
        }
        check(Lamp::Authored(LightKind3d::Directional), 5., 1., full);
        for spot in [false, true] {
            for (bands, height, factor, reference) in [
                (0, 3., 1., full),
                (1, 3., 1., full),
                (2, 1., 1., full),
                (2, 3., 0.5, half),
                (2, 5., 0., dark),
            ] {
                check(Lamp::Legacy { spot, bands }, height, factor, reference);
            }
        }
    }
}
