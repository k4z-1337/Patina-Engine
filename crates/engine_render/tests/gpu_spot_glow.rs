//! GPU readback: spot lights in the additive `PostLights` glow match the CPU mirror
//! (`light_glow`) texel by texel, their cones bound the light, and a point light drawn beside
//! them glows exactly as it does alone.
#![cfg(not(target_family = "wasm"))]

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedLight, ExtractedLights, ExtractedLook,
    ExtractedSprite, ExtractedSprites, ExtractedView, FrameGlobals, LightCone, LightSettings,
    LookQuality, LookSettings, OutputPlan, PostViewUniform, RenderTarget, Renderer, SceneView,
    SpriteSortKey, light_glow, post_logical_px_from_edge, post_scene_texel, post_texel_to_world,
    read_texture_rgba8, sub_pixel_shift,
};
use glam::{IVec2, Mat2, UVec2, Vec2, Vec3};

mod common;

const CLEAR: [u8; 4] = [10, 20, 30, 255];
const LOGICAL: UVec2 = UVec2::new(64, 36);
const OUT: UVec2 = UVec2::new(200, 120);
const GREY: u8 = 64;

fn viewport() -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        clear_color: Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]),
        ..ViewportConfig::default()
    }
}

fn ground(image: &Handle<ImageAsset>) -> ExtractedSprite {
    ExtractedSprite {
        image: image.clone(),
        source_rect: None,
        flip_x: false,
        flip_y: false,
        tint: Color::WHITE,
        pivot: Vec2::ZERO,
        palette: None,
        translation: Vec3::new(-2.0, -2.0, 0.0),
        linear: Mat2::IDENTITY,
        sort_key: SpriteSortKey::new(RenderLayer::GROUND, None, -2.0),
        stable_id: 1,
        mask_interaction: Default::default(),
    }
}

fn cone(height: f32, axis: Vec3, inner_deg: f32, outer_deg: f32) -> LightCone {
    LightCone {
        height,
        axis: axis.normalize(),
        cos_inner: inner_deg.to_radians().cos(),
        cos_outer: outer_deg.to_radians().cos(),
    }
}

/// A red spot on the ground at (12, 18) aimed along +X, a green one 10 px above (48, 18)
/// aimed straight down, and a blue point light at (32, 6).
fn lights() -> Vec<ExtractedLight> {
    vec![
        ExtractedLight {
            position: Vec2::new(12.0, 18.0),
            color: [0.8, 0.0, 0.0, 1.0],
            radius: 30.0,
            bands: 4,
            cone: Some(cone(0.0, Vec3::X, 15.0, 25.0)),
        },
        ExtractedLight {
            position: Vec2::new(48.0, 18.0),
            color: [0.0, 0.8, 0.0, 1.0],
            radius: 40.0,
            bands: 4,
            cone: Some(cone(10.0, Vec3::NEG_Z, 20.0, 30.0)),
        },
        ExtractedLight {
            position: Vec2::new(32.0, 6.0),
            color: [0.0, 0.0, 0.8, 1.0],
            radius: 6.0,
            bands: 4,
            cone: None,
        },
    ]
}

fn render(
    renderer: &mut Renderer,
    res: &Resources,
    cam: Vec2,
    lights: Vec<ExtractedLight>,
    grey: &Handle<ImageAsset>,
) -> Vec<u8> {
    let vp = viewport();
    let mut rw = Resources::new();
    rw.insert(ExtractedSprites {
        sprites: vec![ground(grey)],
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: cam,
            zoom: 1,
        },
        viewport: vp,
    });
    rw.insert(ExtractedLights { lights });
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
    let tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("spot_glow_output"),
            size: wgpu::Extent3d {
                width: OUT.x,
                height: OUT.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target = RenderTarget::External(ExternalTarget {
        view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: OUT,
        format: wgpu::TextureFormat::Rgba8Unorm,
    });
    renderer.render_frame(&rw, res, &target);
    read_texture_rgba8(renderer.gpu(), &tex).expect("output readback")
}

fn post_view(cam: Vec2, max_dim: u32) -> PostViewUniform {
    let plan = OutputPlan::new(&viewport(), OUT, wgpu::TextureFormat::Rgba8Unorm, max_dim);
    let density = plan.layout.scene_density.max(1);
    let view = SceneView::new(cam, density, plan.layout.scene_size());
    let shift = plan
        .layout
        .texel_upscale()
        .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));
    PostViewUniform::new(&plan.layout, &view, shift, &FrameGlobals::default())
}

fn pixel(data: &[u8], x: i32, y: i32) -> [u8; 4] {
    let i = usize::try_from((y * OUT.x as i32 + x) * 4).unwrap();
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn spot_glow_follows_its_cone_and_leaves_point_lights_unchanged() {
    let mut assets = AssetServer::new("");
    let grey = assets.insert(ImageAsset::solid(70, 42, [GREY, GREY, GREY, 255]));
    let mut res = Resources::new();
    res.insert(assets);
    let mut renderer = Renderer::new(common::gpu(), None, &viewport());
    let max_dim = renderer.gpu().max_texture_dimension();
    let lit = lights();

    for cam in [Vec2::new(32.0, 18.0), Vec2::new(32.5, 18.25)] {
        let both = render(&mut renderer, &res, cam, lit.clone(), &grey);
        let point_alone = render(&mut renderer, &res, cam, vec![lit[2]], &grey);
        let u = post_view(cam, max_dim);
        let (mut red, mut green, mut behind, mut wide) = (0, 0, 0, 0);
        for y in 0..OUT.y as i32 {
            for x in 0..OUT.x as i32 {
                let p = IVec2::new(x, y);
                let got = pixel(&both, x, y);
                if post_logical_px_from_edge(&u, p).is_none() {
                    assert_eq!(got, CLEAR, "bar pixel {p:?}");
                    continue;
                }
                let t = post_scene_texel(&u, p).floor();
                let w = post_texel_to_world(&u, t + Vec2::splat(0.5));
                let glow: Vec<f32> = lit.iter().map(|l| light_glow(w, l)).collect();
                let want = [
                    GREY as f32 + 255.0 * 0.8 * glow[0],
                    GREY as f32 + 255.0 * 0.8 * glow[1],
                    GREY as f32 + 255.0 * 0.8 * glow[2],
                ];
                for k in 0..3 {
                    assert!(
                        (f32::from(got[k]) - want[k].min(255.0)).abs() <= 1.5,
                        "cam={cam:?} {p:?} world {w:?} ch {k}: got {got:?}, want {want:?}"
                    );
                }
                // The point light's blue is the same with the spots beside it.
                assert_eq!(got[2], pixel(&point_alone, x, y)[2], "point light at {p:?}");
                // The +X spot lights nothing behind it, nor across its axis.
                if w.x < 12.0 {
                    assert_eq!(got[0], GREY, "behind the +X spot at {w:?}");
                    behind += 1;
                }
                red += usize::from(got[0] > GREY);
                // The downward spot reaches no farther on the ground than its 30° half-angle
                // allows from 10 px up (10 tan 30° ≈ 5.8 px), though its radius is 40.
                let reach = w.distance(Vec2::new(48.0, 18.0));
                if reach > 10.0 * 30f32.to_radians().tan() + 0.01 {
                    assert_eq!(got[1], GREY, "outside the downward cone at {w:?}");
                    wide += usize::from(reach < 40.0);
                }
                green += usize::from(got[1] > GREY);
            }
        }
        assert!(
            red > 100 && green > 50,
            "both spots light: red {red}, green {green}"
        );
        assert!(behind > 100 && wide > 100, "behind {behind}, wide {wide}");
    }
}
