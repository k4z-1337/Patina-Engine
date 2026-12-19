//! Exercise draw order, capped light selection and directional shadows through
//! the real colour pass. Compare independent permutations on the same backend.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

mod common;

use engine_assets::AssetServer;
use engine_core::{
    Color, RenderOrderContract3d, RenderOrderKey3d as Key, Resources, ScalingMode, Transform,
    ViewportConfig, World,
};
use engine_mesh::{
    AlphaMode3d, AuthoredLight3d, Camera3d, Light3d, LightKind3d, Mesh3d, Projection3d,
    RenderResolution3d, SkyMode3d, StandardMaterial3d, box_mesh, plane,
};
use engine_render::{
    ExternalTarget, Renderer, extract_lighting, extract_look, extract_sprites, extract_view_zoom,
    mesh3d::{
        CameraRef3d, DirectionalShadowSettings3d, ExtractionReport3d, Mesh3dFrameStats,
        extract_mesh3d,
    },
    read_texture_rgba8, wgpu,
};
use glam::{Quat, UVec2, Vec2, Vec3};

const SIZE: UVec2 = UVec2::new(256, 192);
const HIGH: u64 = 1 << 63;
const PIXEL: RenderResolution3d = RenderResolution3d::PixelArtSceneTarget;
const NATIVE: RenderResolution3d = RenderResolution3d::Native {
    scale_factor: 1.,
    msaa_samples: 1,
};

// Straight down, 24 pixels/metre. The probes on row 96 see the middle
// of the receiver and stay several pixels clear of triangle silhouettes.
fn scene(resolution: RenderResolution3d) -> World {
    let mut world = World::new();
    world.spawn((
        Key::root(1),
        Camera3d {
            resolution,
            projection: Projection3d::Orthographic {
                vertical_size: 8.,
                near: 0.1,
                far: 16.,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            ..Default::default()
        },
        Transform {
            position: Vec3::Y * 8.,
            rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            scale: Vec3::ONE,
        },
    ));
    world
}

struct Frame {
    stats: Mesh3dFrameStats,
    rgba: Vec<u8>,
}

impl Frame {
    fn pixel(&self, x: u32) -> [u8; 4] {
        assert!(x < SIZE.x);
        // Fixed 256 x 192 image, checked index into four-byte pixels.
        let i = usize::try_from((SIZE.y / 2) * SIZE.x + x).unwrap();
        self.rgba.as_chunks::<4>().0[i]
    }

    fn matches(&self, other: &Self) {
        assert!(
            self.rgba == other.rgba,
            "different output images: {} vs {}",
            common::sha256_hex(&self.rgba),
            common::sha256_hex(&other.rgba)
        );
    }
}

struct Fixture {
    renderer: Renderer,
    res: Resources,
    extracted: Resources,
    out: wgpu::Texture,
}

impl Fixture {
    fn new() -> Self {
        let viewport = ViewportConfig {
            internal_size: SIZE,
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            clear_color: Color::BLACK,
            ..Default::default()
        };
        let renderer = Renderer::new(common::gpu(), None, &viewport);
        let out = renderer
            .gpu()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("authored 3D render order"),
                size: wgpu::Extent3d {
                    width: SIZE.x,
                    height: SIZE.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        let mut res = Resources::new();
        res.insert(viewport);
        res.insert(AssetServer::default());
        res.insert(RenderOrderContract3d);
        Self {
            renderer,
            res,
            extracted: Resources::new(),
            out,
        }
    }

    // Keep a single asset server with this renderer. A new server would
    // recycle handle IDs, hiding a permutation behind stale GPU cache hits.
    fn assets(&mut self) -> &mut AssetServer {
        self.res.get_mut::<AssetServer>().unwrap()
    }

    fn draw(&mut self, world: &World) -> Frame {
        let rw = &mut self.extracted;
        extract_look(world, &self.res, rw);
        extract_lighting(world, &self.res, rw);
        extract_sprites(world, &self.res, rw);
        extract_view_zoom(world, &self.res, rw);
        extract_mesh3d(world, &self.res, rw);
        let frame = self.renderer.render_to_external(
            rw,
            &self.res,
            &ExternalTarget {
                view: self
                    .out
                    .create_view(&wgpu::TextureViewDescriptor::default()),
                size: SIZE,
                format: self.out.format(),
            },
        );
        assert!(
            frame.rendered && frame.native_target_error.is_none(),
            "{frame:?}"
        );
        assert_eq!(frame.output_size, SIZE);
        let stats = self.renderer.mesh3d_stats();
        assert!(stats.active && stats.report.authored, "{stats:?}");
        assert_eq!(stats.limit_error, None);
        assert_eq!(stats.input_error, None);
        assert_eq!(
            stats.report.camera,
            Some(CameraRef3d::Authored(Key::root(1)))
        );
        assert_eq!(Some(&stats.report), rw.get::<ExtractionReport3d>());
        assert_eq!(
            stats.render_order_rejected,
            stats.report.render_order_rejected
        );
        let rgba = read_texture_rgba8(self.renderer.gpu(), &self.out).unwrap();
        Frame { stats, rgba }
    }
}

fn layers(
    f: &mut Fixture,
    resolution: RenderResolution3d,
    reverse_assets: bool,
    reverse_spawn: bool,
    swap: bool,
) -> World {
    let mut world = scene(resolution);
    let mut keys = [
        Key::root(HIGH),
        Key::root(HIGH + 1),
        Key::glb(HIGH + 2, 0, 0),
        Key::glb(HIGH + 2, u32::MAX, 0),
    ];
    if swap {
        keys.swap(0, 1);
        keys.swap(2, 3);
    }
    let mut layers = [
        (keys[0], -2., Color::rgb(1., 0., 0.), AlphaMode3d::Opaque),
        (keys[1], -2., Color::rgb(0., 0., 1.), AlphaMode3d::Opaque),
        (
            keys[2],
            2.,
            Color::rgba(1., 0., 0., 0.5),
            AlphaMode3d::Blend,
        ),
        (
            keys[3],
            2.,
            Color::rgba(0., 0., 1., 0.5),
            AlphaMode3d::Blend,
        ),
    ];
    if reverse_assets {
        layers.reverse();
    }
    let assets = f.assets();
    let mut draws = layers.map(|(key, x, base_color, alpha_mode)| {
        let geometry = assets.insert(plane(Vec2::splat(3.)));
        let material = assets.insert(StandardMaterial3d {
            base_color,
            alpha_mode,
            unlit: true,
            ..Default::default()
        });
        (
            key,
            Transform::from_xyz(x, 0., 0.),
            Mesh3d::single(geometry, material),
        )
    });
    if reverse_spawn != reverse_assets {
        draws.reverse();
    }
    for draw in draws {
        world.spawn(draw);
    }
    world
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn coplanar_and_equal_distance_blended_draws_follow_the_key_not_asset_or_ecs_ids() {
    let mut f = Fixture::new();
    for resolution in [PIXEL, NATIVE] {
        let mut world = layers(&mut f, resolution, false, false, false);
        let reference = f.draw(&world);
        assert_eq!(reference.stats.drawn_submeshes, 4);
        assert_eq!(reference.stats.render_order_rejected, 0);
        assert_eq!(
            reference.stats.native_size,
            if resolution == NATIVE {
                SIZE
            } else {
                UVec2::ZERO
            }
        );
        // Equal depths use LessEqual. Blue is drawn last and covers red
        // on the left. Blending retains both colours on the right.
        assert_eq!(reference.pixel(80), [0, 0, 255, 255]);
        let [red, green, blue, _] = reference.pixel(176);
        assert!(
            red > 40 && blue.saturating_sub(red) > 20 && green == 0,
            "blend {red}, {green}, {blue}"
        );
        for (load, spawn) in [(true, false), (false, true), (true, true)] {
            let permuted = layers(&mut f, resolution, load, spawn, false);
            reference.matches(&f.draw(&permuted));
        }

        let swapped = layers(&mut f, resolution, false, false, true);
        let other = f.draw(&swapped);
        assert_eq!(other.pixel(80), [255, 0, 0, 255]);
        assert_eq!(
            other.pixel(176),
            [blue, green, red, reference.pixel(176)[3]]
        );

        // Add an otherwise opaque green sheet in front without a key.
        // A report alone is insufficient if the sheet still reaches the pass.
        let assets = f.assets();
        let green = Mesh3d::single(
            assets.insert(plane(Vec2::splat(9.))),
            assets.insert(StandardMaterial3d {
                base_color: Color::rgb(0., 1., 0.),
                unlit: true,
                ..Default::default()
            }),
        );
        world.spawn((Transform::from_xyz(0., 1., 0.), green));
        let rejected = f.draw(&world);
        assert_eq!(rejected.stats.render_order_rejected, 1);
        assert_eq!(rejected.stats.drawn_submeshes, 4);
        reference.matches(&rejected);
    }
}

fn stage(f: &mut Fixture) -> World {
    let mut world = scene(PIXEL);
    let assets = f.assets();
    let mut receiver = Mesh3d::single(
        assets.insert(plane(Vec2::splat(9.))),
        assets.insert(StandardMaterial3d::pbr(Color::WHITE, 0.9)),
    );
    receiver.cast_shadows = false;
    world.spawn((Key::root(2), Transform::IDENTITY, receiver));
    world
}

fn point(color: [f64; 4], radius_m: f64) -> Light3d {
    Light3d::from_authored(AuthoredLight3d {
        kind: LightKind3d::Point,
        color,
        radius_m,
        ..Default::default()
    })
    .unwrap()
}

fn lamps(f: &mut Fixture, reverse: bool, swap_tie: bool, blue_height: f32) -> World {
    let mut world = stage(f);
    let mut ids = [HIGH, HIGH + 1];
    if swap_tie {
        ids.reverse();
    }
    let mut lights = vec![
        (
            Key::root(ids[0]),
            Transform::from_xyz(-2., 1., 0.),
            point([1., 0., 0., 1.], 2.),
        ),
        (
            Key::root(ids[1]),
            Transform::from_xyz(2., blue_height, 0.),
            point([0., 0., 1., 1.], 2.),
        ),
    ];
    // The first 31 by distance have larger IDs and never reach the floor.
    // Key-only selection would incorrectly admit both coloured lights.
    let tiny = point([1.; 4], 0.125);
    for i in 0..31_u64 {
        lights.push((
            Key::root(HIGH + 10 + i),
            Transform::from_xyz(0., 3., 0.),
            tiny,
        ));
    }
    // Nearer than the tie, but outside the right edge at x=5 1/3.
    lights.push((Key::root(3), Transform::from_xyz(6., 7., 0.), tiny));
    if reverse {
        lights.reverse();
    }
    for item in lights {
        world.spawn(item);
    }
    world
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn local_lights_cull_then_choose_nearest_with_the_authored_tie_for_slot_32() {
    let mut f = Fixture::new();
    let world = lamps(&mut f, false, false, 1.);
    let red = f.draw(&world);
    let s = red.stats;
    assert_eq!(s.report.eligible_locals, 34);
    assert_eq!(
        (s.local_lights, s.capped_local_lights, s.culled_local_lights),
        (32, 1, 1)
    );
    let left = red.pixel(80);
    // At 1 m from a point light with a 2 m radius the radial factor is
    // about 0.5. A legacy ceiling band of one would produce a much hotter red.
    assert!(
        (155..=205).contains(&left[0]) && left[1] < 5 && left[2] < 5,
        "{left:?}"
    );
    assert_eq!(red.pixel(176), [0, 0, 0, 255]);
    let reversed = lamps(&mut f, true, false, 1.);
    red.matches(&f.draw(&reversed));

    // Only swap the keys. The same tie must now light the blue side.
    let swapped = lamps(&mut f, false, true, 1.);
    let blue = f.draw(&swapped);
    assert_eq!(blue.pixel(80), [0, 0, 0, 255]);
    let right = blue.pixel(176);
    assert!(
        right[2].abs_diff(left[0]) <= 2 && right[0] < 5 && right[1] < 5,
        "{right:?}"
    );

    // Restore the original keys, but move blue closer to the camera. It
    // should win on distance despite its higher key, with a weaker contribution to the floor.
    let nearer = lamps(&mut f, false, false, 1.5);
    let frame = f.draw(&nearer);
    assert_eq!(frame.pixel(80), [0, 0, 0, 255]);
    let faded = frame.pixel(176);
    assert!((105..=155).contains(&faded[2]) && faded[0] < 5, "{faded:?}");
}

fn sun(x: f64, color: [f64; 4], intensity: f64) -> Light3d {
    let d = std::f64::consts::FRAC_1_SQRT_2;
    Light3d::from_authored(AuthoredLight3d {
        direction: [x * d, d, 0.],
        color,
        intensity,
        ..Default::default()
    })
    .unwrap()
}

fn suns(f: &mut Fixture, reverse: bool, swap: bool, fifth: bool) -> World {
    let mut world = stage(f);
    let assets = f.assets();
    let caster = Mesh3d::single(
        assets.insert(box_mesh(Vec3::new(1., 2., 2.))),
        assets.insert(StandardMaterial3d::pbr(Color::WHITE, 0.9)),
    );
    world.spawn((Key::root(3), Transform::from_xyz(0., 1., 0.), caster));
    // Slot 1 is dimmer than the tie. Slots 2 and 3 cast opposite
    // shadows. Slot 5 would wash the receiver blue and win on intensity.
    let mut lights = vec![
        (HIGH, sun(1., [0., 1., 0., 1.], 0.05)),
        (HIGH + 1, sun(1., [1., 0., 0., 1.], 0.45)),
        (HIGH + 2, sun(-1., [1., 0., 0., 1.], 0.45)),
        (HIGH + 3, sun(-1., [0., 1., 0., 1.], 0.05)),
    ];
    if swap {
        lights[1].0 = HIGH + 2;
        lights[2].0 = HIGH + 1;
    }
    if fifth {
        lights.push((u64::MAX, sun(1., [0., 0., 1., 1.], 8.)));
    }
    if reverse {
        lights.reverse();
    }
    for (id, light) in lights {
        world.spawn((Key::root(id), Transform::IDENTITY, light));
    }
    world
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn directional_cap_shadow_tie_and_unplannable_fallback_are_visible_in_the_receiver() {
    let mut f = Fixture::new();
    let world = suns(&mut f, false, false, true);
    let off = f.draw(&world);
    assert_eq!(off.stats.shadow_caster_id, None);
    assert!(!off.stats.shadow_unplannable);
    let config = DirectionalShadowSettings3d::one_cascade()
        .with_resolution(512)
        .with_max_distance(14.);
    f.res.insert(config);
    let frame = f.draw(&world);
    let s = frame.stats;
    assert_eq!(s.report.eligible_directionals, 5);
    assert_eq!((s.directional_lights, s.capped_directional_lights), (4, 1));
    assert_eq!(s.shadow_caster_id, Some(HIGH + 1));
    assert_eq!((s.shadow_passes, s.shadow_caster_draws), (1, 1));
    assert!(!s.shadow_unplannable);

    // At x = ±1.5 m, well inside/outside the caster's projected umbra.
    let west = frame.pixel(92);
    let east = frame.pixel(164);
    assert!(east[0] > 165 && east[1] > 45 && east[2] < 5, "{east:?}");
    assert!(off.pixel(92)[0].saturating_sub(west[0]) > 30, "{west:?}");
    assert_eq!(east, off.pixel(164));
    let reversed = suns(&mut f, true, false, true);
    frame.matches(&f.draw(&reversed));
    let uncapped = suns(&mut f, false, false, false);
    let four = f.draw(&uncapped);
    assert_eq!(four.stats.capped_directional_lights, 0);
    frame.matches(&four);

    let swapped = suns(&mut f, false, true, true);
    let other = f.draw(&swapped);
    assert_eq!(other.stats.shadow_caster_id, Some(HIGH + 1));
    assert!(east[0].saturating_sub(other.pixel(164)[0]) > 30);
    assert_eq!(other.pixel(92), off.pixel(92));

    // A finite shadow range ending exactly at the near plane leaves no
    // plannable depth interval. Camera, projection and receiver stay valid.
    f.res.insert(config.with_max_distance(0.1));
    let fallback = f.draw(&world);
    assert!(fallback.stats.shadow_unplannable);
    assert_eq!(fallback.stats.shadow_caster_id, None);
    assert_eq!(fallback.stats.shadow_passes, 0);
    assert_eq!(fallback.stats.shadow_atlas_bytes, 0);
    assert!(!f.renderer.has_resident_shadow_atlas_3d());
    assert!(f.renderer.shadow_bind_group_uses_fallback_3d());
    off.matches(&fallback);

    f.res.insert(config);
    let recovered = f.draw(&world);
    assert!(!recovered.stats.shadow_unplannable);
    assert_eq!(recovered.stats.shadow_caster_id, Some(HIGH + 1));
    frame.matches(&recovered);
}
