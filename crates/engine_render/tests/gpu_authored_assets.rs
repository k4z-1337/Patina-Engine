//! A warm cache must never authorize missing or invalid authored draws.
//! Keep one renderer and target alive across failures and repairs.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{
    Color, RenderOrderContract3d, RenderOrderKey3d, Resources, Transform, ViewportConfig, World,
};
use engine_mesh::{
    AuthoredRenderResources3d, Camera3d, Mesh3d, MeshAsset, Projection3d, SkyMode3d,
    StandardMaterial3d, box_mesh,
};
use engine_render::{
    ExternalTarget, RenderTarget, Renderer, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom,
    mesh3d::{ExtractedScene3d, apply_authored_render_resources_3d, extract_mesh3d},
    read_texture_rgba8, wgpu,
};
use glam::{UVec2, Vec3};

mod common;

const KEY: RenderOrderKey3d = RenderOrderKey3d::glb(71, 5, 0);
const SIZE: UVec2 = UVec2::new(64, 32);
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

struct Fixture {
    renderer: Renderer,
    texture: wgpu::Texture,
    target: RenderTarget,
    world: World,
    resources: Resources,
}

impl Fixture {
    fn new() -> Self {
        let viewport = ViewportConfig {
            internal_size: SIZE,
            scene_density: 1,
            clear_color: Color::BLACK,
            ..Default::default()
        };
        let renderer = Renderer::new(common::gpu(), None, &viewport);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let texture = renderer
            .gpu()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("authored asset recovery"),
                size: wgpu::Extent3d {
                    width: SIZE.x,
                    height: SIZE.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        let target = RenderTarget::External(ExternalTarget {
            view: texture.create_view(&Default::default()),
            size: SIZE,
            format,
        });
        let mut world = World::new();
        let sky_mode = SkyMode3d::SolidColor(Color::BLACK);
        world.spawn((
            RenderOrderKey3d::root(1),
            Transform::from_xyz(0., 0., 4.),
            Camera3d {
                projection: Projection3d::Orthographic {
                    vertical_size: 2.,
                    near: 0.1,
                    far: 12.,
                },
                sky_mode,
                ..Default::default()
            },
        ));
        let mut resources = Resources::new();
        resources.insert(viewport);
        apply_authored_render_resources_3d(
            &mut resources,
            &AuthoredRenderResources3d::v1(sky_mode),
        );
        resources.insert(AssetServer::new(""));
        Self {
            renderer,
            texture,
            target,
            world,
            resources,
        }
    }

    fn assets(&mut self) -> &mut AssetServer {
        self.resources.get_mut().unwrap()
    }

    fn extract(&self) -> Resources {
        let mut rw = Resources::new();
        extract_look(&self.world, &self.resources, &mut rw);
        extract_lighting(&self.world, &self.resources, &mut rw);
        extract_sprites(&self.world, &self.resources, &mut rw);
        extract_view_zoom(&self.world, &self.resources, &mut rw);
        extract_mesh3d(&self.world, &self.resources, &mut rw);
        assert_eq!(rw.get::<ExtractedScene3d>().unwrap().meshes.len(), 2);
        rw
    }

    fn read(&self) -> Vec<u8> {
        read_texture_rgba8(self.renderer.gpu(), &self.texture).unwrap()
    }

    fn published(&mut self, right: [u8; 4]) {
        let rw = self.extract();
        let frame = self
            .renderer
            .render_frame(&rw, &self.resources, &self.target);
        let stats = self.renderer.mesh3d_stats();
        assert!(stats.input_error.is_none(), "{stats:?}");
        assert!(frame.rendered && stats.active);
        assert_eq!(stats.drawn_submeshes, 2);
        let bytes = self.read();
        let pixel = |x: u32| {
            let index = usize::try_from(SIZE.x * (SIZE.y / 2) + x).unwrap();
            bytes.as_chunks::<4>().0[index]
        };
        assert_eq!(pixel(16), BLUE);
        assert_eq!(pixel(48), right);
    }

    fn refused(&mut self, code: &str) {
        let rw = self.extract();
        self.refused_snapshot(&rw, code);
    }

    fn refused_snapshot(&mut self, rw: &Resources, code: &str) {
        let before = self.read();
        let frame = self
            .renderer
            .render_frame(rw, &self.resources, &self.target);
        assert!(!frame.rendered, "published a partial frame for {code}");
        let stats = self.renderer.mesh3d_stats();
        assert!(!stats.active);
        assert_eq!(stats.drawn_submeshes, 0);
        assert_eq!(stats.draw_calls, 0);
        let error = stats.input_error.expect("authored draw failure");
        assert_eq!(error.key, KEY);
        assert_eq!(error.code, code);
        assert!(!error.expected.is_empty() && !error.fix.is_empty());
        assert!(
            self.read() == before,
            "changed the external target for {code}"
        );
    }
}

fn subject_mesh() -> MeshAsset {
    let mut mesh = box_mesh(Vec3::ONE);
    mesh.submeshes[0].material_slot = 1;
    mesh
}

fn textured(image: &Handle<ImageAsset>) -> StandardMaterial3d {
    StandardMaterial3d {
        unlit: true,
        base_color_texture: Some(image.clone()),
        ..Default::default()
    }
}

#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
#[test]
fn gpu_authored_assets_refuse_partial_frames_and_recover_before_the_event_pump() {
    let mut fixture = Fixture::new();
    let assets = fixture.assets();
    let blue = assets.insert(StandardMaterial3d {
        unlit: true,
        base_color: Color::rgb(0., 0., 1.),
        ..Default::default()
    });
    let valid = Mesh3d::single(assets.insert(box_mesh(Vec3::ONE)), blue.clone());
    let image = assets.insert(ImageAsset::solid(2, 2, RED));
    let material = assets.insert(textured(&image));
    let mesh = assets.insert(subject_mesh());
    let mut subject = Mesh3d::single(mesh.clone(), blue);
    subject.materials.push(material.clone());
    fixture.world.spawn((
        RenderOrderKey3d::root(2),
        Transform::from_xyz(-1., 0., 0.),
        valid,
    ));
    let entity = fixture
        .world
        .spawn((KEY, Transform::from_xyz(1., 0., 0.), subject));
    fixture.published(RED);

    // No AssetServer::pump here. A revision change must invalidate a cached
    // texture and its bind group even when the handle has not changed.
    fixture.assets().get_mut(&image).unwrap().rgba8.truncate(15);
    fixture.refused("material_unavailable");
    *fixture.assets().get_mut(&image).unwrap() = ImageAsset::solid(2, 2, GREEN);
    fixture.published(GREEN);

    assert!(fixture.assets().unload(image.id()));
    fixture.refused("material_unavailable");
    let replacement = fixture.assets().insert(ImageAsset::solid(2, 2, RED));
    *fixture.assets().get_mut(&material).unwrap() = textured(&replacement);
    fixture.published(RED);

    // Even secondary dependencies of a material with a valid albedo must
    // resolve. The material handle stays resident throughout this sequence.
    for slot in 0..4 {
        let mut broken = textured(&replacement);
        let map = match slot {
            0 => &mut broken.normal_texture,
            1 => &mut broken.metallic_roughness_texture,
            2 => &mut broken.occlusion_texture,
            _ => &mut broken.emissive_texture,
        };
        *map = Some(image.clone());
        *fixture.assets().get_mut(&material).unwrap() = broken;
        fixture.refused("material_unavailable");
    }
    *fixture.assets().get_mut(&material).unwrap() = textured(&replacement);
    fixture.published(RED);

    assert!(fixture.assets().unload(material.id()));
    fixture.refused("material_unavailable");
    let restored = fixture.assets().insert(textured(&replacement));
    fixture.world.get::<&mut Mesh3d>(entity).unwrap().materials[1] = restored.clone();
    fixture.published(RED);

    // Slot 0 is blue and valid. An authored mesh cannot substitute it for
    // slot 1. The same draw still uses the legacy fallback when unmarked.
    fixture
        .world
        .get::<&mut Mesh3d>(entity)
        .unwrap()
        .materials
        .truncate(1);
    fixture.refused("material_slot_missing");
    let marker = fixture.resources.remove::<RenderOrderContract3d>().unwrap();
    fixture.published(BLUE);
    fixture.resources.insert(marker);
    fixture.refused("material_slot_missing");
    fixture
        .world
        .get::<&mut Mesh3d>(entity)
        .unwrap()
        .materials
        .push(restored);
    fixture.published(RED);

    fixture.assets().get_mut(&mesh).unwrap().submeshes[0].index_count = 5;
    fixture.refused("mesh_unavailable");
    *fixture.assets().get_mut(&mesh).unwrap() = subject_mesh();
    fixture.published(RED);
    assert!(fixture.assets().unload(mesh.id()));
    fixture.refused("mesh_unavailable");
    let repaired = fixture.assets().insert(subject_mesh());
    fixture.world.get::<&mut Mesh3d>(entity).unwrap().mesh = repaired;
    fixture.published(RED);

    // Exercise the upload boundary separately from transform validation.
    let mut rw = fixture.extract();
    let draw = rw
        .get_mut::<ExtractedScene3d>()
        .unwrap()
        .meshes
        .iter_mut()
        .find(|item| item.order_key == KEY)
        .unwrap();
    draw.instance.tint_rgba[0] = f32::NAN;
    fixture.refused_snapshot(&rw, "nonfinite_draw");
    fixture.published(RED);
}

// Each project creates its handles in the same order. No event pump runs
// between projects. Raw IDs and revisions alone cannot distinguish them.
fn project(
    assets: &mut AssetServer,
    shape: MeshAsset,
    color: [u8; 4],
) -> ([Mesh3d; 2], Handle<ImageAsset>) {
    let left = Mesh3d::single(
        assets.insert(box_mesh(Vec3::ONE)),
        assets.insert(StandardMaterial3d {
            base_color: Color::rgb(0., 0., 1.),
            unlit: true,
            ..Default::default()
        }),
    );
    let image = assets.insert(ImageAsset::solid(2, 2, color));
    let right = Mesh3d::single(assets.insert(shape), assets.insert(textured(&image)));
    ([left, right], image)
}

fn collide<T: engine_assets::Asset>(
    a: &AssetServer,
    first: &Handle<T>,
    b: &AssetServer,
    second: &Handle<T>,
) {
    assert_eq!(first.id().raw(), second.id().raw());
    assert_eq!(a.revision(first), Some(1));
    assert_eq!(b.revision(second), Some(1));
}

impl Fixture {
    fn spawn_pair(&mut self, [left, right]: [Mesh3d; 2]) -> [engine_core::Entity; 2] {
        [
            self.world.spawn((
                RenderOrderKey3d::root(2),
                Transform::from_xyz(-1., 0., 0.),
                left,
            )),
            self.world
                .spawn((KEY, Transform::from_xyz(1., 0., 0.), right)),
        ]
    }

    fn switch(
        &mut self,
        pair: [engine_core::Entity; 2],
        server: AssetServer,
        draws: &[Mesh3d; 2],
    ) -> AssetServer {
        for (entity, mesh) in pair.into_iter().zip(draws) {
            *self.world.get::<&mut Mesh3d>(entity).unwrap() = mesh.clone();
        }
        self.resources.insert(server).unwrap()
    }

    fn right_edge(&self) -> [u8; 4] {
        // 16 pixels/metre. Pixel 58 is outside the red 1 m box, inside
        // the green 1.5 m box. Both have their centre at pixel 48.
        let i = usize::try_from(SIZE.x * (SIZE.y / 2) + 58).unwrap();
        self.read().as_chunks::<4>().0[i]
    }
}

#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
#[test]
fn gpu_authored_assets_keep_resident_and_rejected_entries_local_to_the_server() {
    let mut f = Fixture::new();
    let (a, red) = project(f.assets(), box_mesh(Vec3::ONE), RED);
    let mut b_server = AssetServer::new("");
    let (b, green) = project(&mut b_server, box_mesh(Vec3::new(1.5, 1., 1.)), GREEN);
    collide(f.assets(), &a[1].mesh, &b_server, &b[1].mesh);
    collide(
        f.assets(),
        &a[1].materials[0],
        &b_server,
        &b[1].materials[0],
    );
    collide(f.assets(), &red, &b_server, &green);
    let pair = f.spawn_pair(a.clone());
    f.published(RED);
    let first = f.read();
    assert_eq!(f.right_edge(), [0, 0, 0, 255]);

    let a_server = f.switch(pair, b_server, &b);
    f.published(GREEN);
    assert_eq!(f.right_edge(), GREEN);
    let b_server = f.switch(pair, a_server, &a);
    f.published(RED);
    assert!(f.read() == first);

    // An invalid mesh with the same ID and revision must be checked despite
    // A's warm upload. Its negative cache entry must not suppress valid B.
    let mut malformed = box_mesh(Vec3::ONE);
    malformed.submeshes[0].index_count = 5;
    let mut bad_server = AssetServer::new("");
    let (bad, _) = project(&mut bad_server, malformed, RED);
    collide(f.assets(), &a[1].mesh, &bad_server, &bad[1].mesh);
    let _a_server = f.switch(pair, bad_server, &bad);
    f.refused("mesh_unavailable");
    f.refused("mesh_unavailable");
    f.switch(pair, b_server, &b);
    f.published(GREEN);
    assert_eq!(f.right_edge(), GREEN);

    // Keep the right mesh, material and image resident in B. Change
    // one handle at a time to its numeric twin from A.
    f.world.get::<&mut Mesh3d>(pair[1]).unwrap().mesh = a[1].mesh.clone();
    f.refused("mesh_unavailable");
    *f.world.get::<&mut Mesh3d>(pair[1]).unwrap() = b[1].clone();
    f.published(GREEN);

    f.world.get::<&mut Mesh3d>(pair[1]).unwrap().materials = a[1].materials.clone();
    f.refused("material_unavailable");
    *f.world.get::<&mut Mesh3d>(pair[1]).unwrap() = b[1].clone();
    f.published(GREEN);

    let foreign_texture = f.assets().insert(textured(&red));
    f.world.get::<&mut Mesh3d>(pair[1]).unwrap().materials[0] = foreign_texture;
    f.refused("material_unavailable");
    *f.world.get::<&mut Mesh3d>(pair[1]).unwrap() = b[1].clone();
    f.published(GREEN);
}

#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
#[test]
fn gpu_authored_headless_surface_miss_clears_last_external_frame_statistics() {
    let mut f = Fixture::new();
    let (meshes, _) = project(f.assets(), box_mesh(Vec3::ONE), RED);
    f.spawn_pair(meshes);
    f.published(RED);
    let prior = f.read();
    let rw = f.extract();
    // This renderer has a real device and external target, but no surface.
    let frame = f
        .renderer
        .render_frame(&rw, &f.resources, &RenderTarget::Surface);
    assert!(!frame.rendered);
    assert_eq!(
        f.renderer.mesh3d_stats(),
        engine_render::mesh3d::Mesh3dFrameStats::default()
    );
    assert!(f.read() == prior);
    f.published(RED);
}
