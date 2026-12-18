//! Phase 2 3D Milestone `M2` (`Route A2` First Light) CPU & GPU verification suite (`ADR-0010`):
//!
//! 1. Cross-crate `SceneView::view_proj_oblique` vs `engine_mesh::oblique_view_proj_xyh`
//!    `f32::to_bits()` exact equality pin.
//! 2. `extract_mesh3d` zero-3D / inactive-camera absence & active-camera `(order, Entity)` tie-break.
//! 3. Vulkan & GL 2D byte-identity off-pin (`--features mesh3d` enabled, no active `Camera3d`,
//!    conformant-rasterizer texel/overlap/margin-ring pins + same-driver 3D->2D round-trip
//!    byte-identity on every backend; checked-in 64-hex `SHA-256` `STRICT` on the pinned
//!    reference rasterizer (`common::PINNED_REFERENCE`) Vulkan + GL and centralized `SKIP`
//!    banner elsewhere).
//! 4. `Route A2` (`PixelArtSceneTarget`) GPU `Depth24Plus` order-independent Z-occlusion,
//!    inner `(1, 1)` `W*D × H*D` viewport / `1 px` untouched margin ring, `FrontFace::Cw`
//!    mirrored-winding mesh draw, and `World2d` default-`Camera2d` 2D overlay coexistence
//!    property pins (thresholds, no image hash).
//! 5. Side-by-side `ShadingModel3d::Pbr` vs `ShadingModel3d::StylizedBanded` (`ADR-0007` §2
//!    `Band_s(wrap(N·L))` + `E_ref(+Y)` ratio) GPU lighting property pins (thresholds, no image
//!    hash).
//! 6. Dawn-to-dusk (`WorldClock`-driven showcase sun arc) 6-hour contact-sheet PNG proof.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::world_space::PixelsPerMeter;
use engine_core::{
    Color, RenderLayer, Resources, ScalingMode, Transform, ViewportConfig, Visibility, World,
    WorldClock, WorldTime,
};
use engine_mesh::{
    Camera3d, Mesh3d, OrbitFlyCameraController, Projection3d, RenderResolution3d, SkyMode3d,
    StandardMaterial3d, box_mesh, cylinder, oblique_view_proj_xyh, oblique_view_proj_yup_meters,
    plane, torus, uv_sphere,
};
use engine_render::mesh3d::{ExtractedScene3d, Mesh3dFrameStats, extract_mesh3d};
use engine_render::{
    Camera2d, DirectionalLight, ExternalTarget, LightReference, LookQuality, LookSettings,
    PointLight2d, RenderFrameStats, RenderTarget, Renderer, SceneView, ShadowCaster,
    ShadowSettings, SkyLight, Sprite, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom, grade_lut_identity, read_texture_rgba8, wgpu,
};
use glam::{IVec2, Quat, UVec2, Vec2, Vec3, Vec4};

const LOGICAL_SMALL: UVec2 = UVec2::new(64, 36);
const OUT_SMALL: UVec2 = UVec2::new(128, 72);
const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

mod common;

use common::{
    EXPECTED_2D_OUTPUT_SHA256, EXPECTED_2D_SCENE_SHA256, assert_conformant_canonical_2d_frame,
    build_canonical_2d_fixture, check_expected_backend, enforce_pinned_sha256_policy,
    format_unpinned_2d_sha256_skip_banner, gpu, gpu_with_info, is_pinned_reference_llvmpipe,
    resolve_expected_backend, resolve_pinned_sha256_policy_from_env, sample_adapter_info,
    sha256_hex,
};

fn small_viewport(clear: Color) -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL_SMALL,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: clear,
        ..ViewportConfig::default()
    }
}

fn render_external(
    renderer: &mut Renderer,
    world: &World,
    res: &Resources,
    out_size: UVec2,
    run_mesh3d_extract: bool,
) -> (RenderFrameStats, Mesh3dFrameStats, Vec<u8>, Vec<u8>, bool) {
    let mut rw = Resources::new();
    extract_look(world, res, &mut rw);
    extract_lighting(world, res, &mut rw);
    extract_sprites(world, res, &mut rw);
    extract_view_zoom(world, res, &mut rw);
    if run_mesh3d_extract {
        extract_mesh3d(world, res, &mut rw);
    }
    let has_scene3d = rw.get::<ExtractedScene3d>().is_some();

    let out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_3d_m2_out"),
            size: wgpu::Extent3d {
                width: out_size.x,
                height: out_size.y,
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
        size: out_size,
        format: OUT_FORMAT,
    });
    let stats = renderer.render_frame(&rw, res, &target);
    let stats_3d = renderer.mesh3d_stats();
    let scene_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
    let out_bytes = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();
    (stats, stats_3d, scene_bytes, out_bytes, has_scene3d)
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn luma_srgb(px: [u8; 4]) -> f32 {
    0.2126 * (px[0] as f32 / 255.0)
        + 0.7152 * (px[1] as f32 / 255.0)
        + 0.0722 * (px[2] as f32 / 255.0)
}

// ---------------------------------------------------------------------------
// 1. Pure CPU Cross-Crate Oblique Projection & Extract Pins (Always Run)
// ---------------------------------------------------------------------------

#[test]
fn cross_crate_oblique_view_proj_matches_bit_for_bit() {
    let cameras = [
        Vec2::ZERO,
        Vec2::new(320.5, 180.25),
        Vec2::new(-127.875, -63.125),
        Vec2::new(1024.333, -512.75),
        Vec2::new(-0.0001, -0.9999),
        Vec2::new(42.0, 99.5),
    ];
    let zooms = [1u32, 2, 3, 4, 6];
    let sizes = [
        UVec2::new(64, 36),
        UVec2::new(320, 180),
        UVec2::new(640, 360),
        UVec2::new(880, 400),
    ];

    for cam in cameras {
        for zoom in zooms {
            for size in sizes {
                let render_mat = SceneView::new(cam, zoom, size).view_proj_oblique();
                let mesh_mat = oblique_view_proj_xyh(cam, zoom, size);
                assert_eq!(
                    render_mat.to_cols_array().map(f32::to_bits),
                    mesh_mat.to_cols_array().map(f32::to_bits),
                    "mismatch at cam={cam:?}, zoom={zoom}, size={size:?}:\n  render={render_mat:?}\n  mesh={mesh_mat:?}"
                );

                for ppm_raw in [16u32, 32u32] {
                    let ppm = PixelsPerMeter::new(ppm_raw).expect("power-of-two ppm");
                    let yup_mat = oblique_view_proj_yup_meters(cam, zoom, size, ppm);
                    for p_yup in [
                        Vec3::new(0.0, 0.0, 0.0),
                        Vec3::new(3.5, 2.25, -4.75),
                        Vec3::new(-6.0, 1.5, 8.125),
                    ] {
                        let clip_from_yup = yup_mat * p_yup.extend(1.0);
                        let s = ppm.as_f32();
                        let p_xyh = Vec4::new(p_yup.x * s, p_yup.z * s, p_yup.y * s, 1.0);
                        let clip_from_render = render_mat * p_xyh;
                        assert!(
                            (clip_from_yup - clip_from_render).abs().max_element() <= 1e-6,
                            "Y-up -> XYH oblique mismatch at p={p_yup:?}, ppm={ppm_raw}: \
                             {clip_from_yup:?} vs {clip_from_render:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn extract_mesh3d_is_absent_without_active_camera3d_and_orders_deterministically() {
    let mut world = World::new();
    let mut assets = AssetServer::new("");
    let cube = assets.insert(box_mesh(Vec3::ONE));
    let mat = assets.insert(StandardMaterial3d::default());
    let mut res = Resources::new();
    res.insert(assets);
    let mut rw = Resources::new();

    // No Camera3d at all -> None.
    world.spawn((
        Mesh3d::single(cube.clone(), mat.clone()),
        Transform::IDENTITY,
    ));
    extract_mesh3d(&world, &res, &mut rw);
    assert!(rw.get::<ExtractedScene3d>().is_none());

    // Inactive Camera3d -> still None.
    let cam_hi = world.spawn((
        Camera3d {
            active: false,
            order: 5,
            exposure: 1.25,
            ..Camera3d::default()
        },
        Transform::from_xyz(0.0, 2.0, 5.0),
    ));
    extract_mesh3d(&world, &res, &mut rw);
    assert!(rw.get::<ExtractedScene3d>().is_none());

    // Activate cam_hi, plus a hidden lower-order camera -> cam_hi wins because hidden is skipped.
    world.get::<&mut Camera3d>(cam_hi).unwrap().active = true;
    let cam_lo_hidden = world.spawn((
        Camera3d {
            active: true,
            order: -1,
            exposure: 0.75,
            ..Camera3d::default()
        },
        Transform::from_xyz(1.0, 3.0, 6.0),
        Visibility::HIDDEN,
    ));
    extract_mesh3d(&world, &res, &mut rw);
    assert_eq!(
        rw.get::<ExtractedScene3d>().unwrap().camera.entity_bits,
        cam_hi.to_bits().get()
    );

    // Unhide cam_lo_hidden -> lower `order` (-1 < 5) wins!
    world.get::<&mut Visibility>(cam_lo_hidden).unwrap().visible = true;
    extract_mesh3d(&world, &res, &mut rw);
    assert_eq!(
        rw.get::<ExtractedScene3d>().unwrap().camera.entity_bits,
        cam_lo_hidden.to_bits().get()
    );

    // Deactivate both -> stale `ExtractedScene3d` is removed cleanly.
    world.get::<&mut Camera3d>(cam_hi).unwrap().active = false;
    world.get::<&mut Camera3d>(cam_lo_hidden).unwrap().active = false;
    extract_mesh3d(&world, &res, &mut rw);
    assert!(rw.get::<ExtractedScene3d>().is_none());
}

#[test]
fn cpu_fail_closed_backend_and_pinned_llvmpipe_guard_self_test() {
    assert!(check_expected_backend(wgpu::Backend::Vulkan, "lavapipe", None, None).is_err());
    assert_eq!(
        check_expected_backend(wgpu::Backend::Vulkan, "lavapipe", None, Some("vulkan")).unwrap(),
        wgpu::Backend::Vulkan
    );
    assert_eq!(
        check_expected_backend(wgpu::Backend::Gl, "llvmpipe", Some("gl"), Some("vulkan")).unwrap(),
        wgpu::Backend::Gl
    );
    for alias in ["vk", "gles", "opengl"] {
        assert!(resolve_expected_backend(Some(alias), None).is_err());
    }

    let real_homebase_vk = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2, 256 bits)",
        "llvmpipe",
        "Mesa 26.2.4-1ubuntu1~26.04.1 (LLVM 22.1.2)",
        wgpu::Backend::Vulkan,
    );
    let real_homebase_gl = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2, 256 bits)",
        "",
        "4.6 (Core Profile) Mesa 26.2.4-1ubuntu1~26.04.1",
        wgpu::Backend::Gl,
    );
    assert!(is_pinned_reference_llvmpipe(&real_homebase_vk));
    assert!(is_pinned_reference_llvmpipe(&real_homebase_gl));
    assert!(enforce_pinned_sha256_policy(&real_homebase_vk, Some("1")).unwrap());

    for (name, driver_info) in [
        (
            "llvmpipe (LLVM 20.1.2, 256 bits)",
            "Mesa 25.2.8-0ubuntu0.24.04.1 (LLVM 20.1.2)",
        ),
        (
            "llvmpipe (LLVM 21.1.8, 256 bits)",
            "Mesa 26.0.8-1ubuntu0.3 (LLVM 21.1.8)",
        ),
        (
            "llvmpipe (LLVM 22.1.20, 256 bits)",
            "Mesa 26.2.4 (LLVM 22.1.20)",
        ),
        (
            "llvmpipe (LLVM 22.1.2.1, 256 bits)",
            "Mesa 26.2.4 (LLVM 22.1.2.1)",
        ),
    ] {
        let unpinned = sample_adapter_info(name, "llvmpipe", driver_info, wgpu::Backend::Vulkan);
        assert!(!is_pinned_reference_llvmpipe(&unpinned));
        assert!(enforce_pinned_sha256_policy(&unpinned, Some("1")).is_err());
    }

    let unpinned_ci = sample_adapter_info(
        "llvmpipe (LLVM 20.1.2, 256 bits)",
        "llvmpipe",
        "Mesa 25.2.8-0ubuntu0.24.04.1 (LLVM 20.1.2)",
        wgpu::Backend::Vulkan,
    );
    let banner_true = format_unpinned_2d_sha256_skip_banner(
        "gpu_3d_m2",
        &unpinned_ci,
        true,
        EXPECTED_2D_SCENE_SHA256,
        EXPECTED_2D_OUTPUT_SHA256,
        "conformant texel/overlap/margin-ring pins + round-trip 2D byte-identity verified",
    );
    assert!(banner_true.contains("digest_matches_pinned=true"));
    let banner_false = format_unpinned_2d_sha256_skip_banner(
        "gpu_3d_m2",
        &unpinned_ci,
        true,
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        EXPECTED_2D_OUTPUT_SHA256,
        "conformant texel/overlap/margin-ring pins + round-trip 2D byte-identity verified",
    );
    assert!(banner_false.contains("digest_matches_pinned=false"));
}

#[test]
fn cpu_directional_light_yup_matches_world_space_to_bits_at_cardinal_azimuths() {
    for azimuth_deg in [0.0f32, 90.0, 180.0, 270.0] {
        for elevation_deg in [15.0f32, 35.0, 60.0] {
            for scale in [1.0f32, 2.75] {
                let base_light = DirectionalLight::from_angles(azimuth_deg, elevation_deg);
                let dir = base_light.direction * scale;

                let mut world = World::new();
                world.spawn((Camera3d::default(), Transform::from_xyz(0.0, 2.0, 5.0)));
                world.spawn((DirectionalLight {
                    direction: dir,
                    ..base_light
                },));

                let res = Resources::new();
                let mut rw = Resources::new();
                extract_mesh3d(&world, &res, &mut rw);
                let scene = rw
                    .get::<ExtractedScene3d>()
                    .expect("active Camera3d extracts scene");
                assert_eq!(scene.lights.directionals.len(), 1);

                let got = scene.lights.directionals[0].direction_yup;
                let expected = engine_core::world_space::xyh_to_yup(dir).normalize();
                assert_eq!(
                    got.to_array().map(f32::to_bits),
                    expected.to_array().map(f32::to_bits),
                    "direction_yup to_bits mismatch at azimuth={azimuth_deg} deg, elevation={elevation_deg} deg, scale={scale}: got={got:?}, expected={expected:?}"
                );
            }
        }
    }
}

#[test]
fn cpu_stylized_e_ref_up_matches_adr0007_cpu_shade_e_ref_to_bits() {
    use engine_render::lighting::cpu::UP;
    use engine_render::lighting::cpu::shade::{CpuDirectional, CpuReference, CpuSky, e_ref};

    for (azimuth_deg, elevation_deg, wrap_w, sun_bands, sun_intensity, sky_intensity) in [
        (0.0f32, 42.0f32, 0.35f32, 3u32, 1.0f32, 1.0f32),
        (90.0, 25.0, 0.5, 4, 0.85, 0.65),
        (180.0, 58.0, 0.2, 2, 1.35, 0.9),
        (270.0, 12.0, 0.65, 5, 0.6, 0.45),
    ] {
        let ref_sun = DirectionalLight::from_angles(azimuth_deg, elevation_deg);
        let sun_color = Vec3::new(0.96, 0.91, 0.83);
        let sky = SkyLight {
            sky: Vec3::new(0.38, 0.46, 0.68),
            ground_bounce: Vec3::new(0.19, 0.17, 0.14),
            intensity: sky_intensity,
        };
        let light_ref = LightReference {
            sun_direction: ref_sun.direction * 1.5,
            sun_color,
            sun_intensity,
            sky,
        };
        let mut look = LookSettings::default();
        look.lighting.wrap = wrap_w;
        look.lighting.sun_bands = sun_bands;
        look.lighting.exposure = 1.15;
        look.lighting.max_gain = 3.5;

        let mut world = World::new();
        world.spawn((Camera3d::default(), Transform::from_xyz(0.0, 2.0, 5.0)));
        let mut res = Resources::new();
        res.insert(light_ref);
        res.insert(look);

        let mut rw = Resources::new();
        extract_mesh3d(&world, &res, &mut rw);
        let extracted = rw
            .get::<ExtractedScene3d>()
            .expect("active Camera3d extracts scene");

        let unit_dir = light_ref.sun_direction.try_normalize().unwrap_or(Vec3::Z);
        let cpu_ref = CpuReference {
            lights: vec![CpuDirectional {
                l: unit_dir.to_array(),
                d: [0.0, 0.0],
                ci: (sun_color * sun_intensity).to_array(),
            }],
            sky: CpuSky {
                sky: (sky.sky * sky.intensity).to_array(),
                bounce: (sky.ground_bounce * sky.intensity).to_array(),
            },
        };
        let cpu_shade_e_ref = e_ref(&cpu_ref, UP, wrap_w, sun_bands);
        assert_eq!(
            extracted
                .lights
                .stylized_e_ref_up
                .to_array()
                .map(f32::to_bits),
            cpu_shade_e_ref.map(f32::to_bits),
            "stylized_e_ref_up to_bits mismatch at az={azimuth_deg}, el={elevation_deg}, wrap={wrap_w}, bands={sun_bands}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Vulkan & GL 2D Byte-Identity Off-Pin & Cross-Build SHA-256 Match
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn mesh3d_off_pin_2d_frame_is_byte_identical() {
    let clear = Color::from_rgba8(10, 14, 20, 255);
    let vp = small_viewport(clear);
    let mut renderer = Renderer::new(gpu(), None, &vp);

    let mut assets = AssetServer::new("");
    let ground_img = assets.insert(ImageAsset::solid(70, 42, [96, 148, 62, 255]));
    let actor_img = assets.insert(ImageAsset::solid(8, 12, [220, 92, 64, 255]));
    let lut = assets.insert(grade_lut_identity(17));
    let cube_mesh = assets.insert(box_mesh(Vec3::ONE));
    let cube_mat = assets.insert(StandardMaterial3d::pbr(Color::rgb(0.8, 0.3, 0.2), 0.5));

    let mut world_2d = World::new();
    world_2d.spawn((
        Sprite::new(ground_img),
        Transform::from_xy(-2.0, -2.0),
        RenderLayer::GROUND,
    ));
    for (x, y) in [(14.0, 22.0), (30.0, 25.0), (46.0, 20.0)] {
        world_2d.spawn((
            Sprite::new(actor_img.clone()).with_pivot(Vec2::new(4.0, 12.0)),
            Transform::from_xy(x, y),
            RenderLayer::ACTORS,
            ShadowCaster::new(0.35),
        ));
    }
    world_2d.spawn((
        PointLight2d::new(Color::rgb(1.0, 0.9, 0.55), 16.0)
            .with_intensity(0.75)
            .with_bands(4),
        Transform::from_xy(24.0, 16.0),
    ));

    let mut look = LookSettings {
        quality: LookQuality::High,
        shadows: ShadowSettings {
            enabled: true,
            color: Color::from_rgba8(22, 36, 60, 255),
            opacity: 88.0 / 255.0,
            ..ShadowSettings::default()
        },
        ..LookSettings::default()
    };
    look.grade.enabled = true;
    look.grade.lut = Some(lut);
    look.lights.enabled = true;
    look.vignette.enabled = true;
    look.vignette.edge_opacity = 0.2;

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(Camera2d::new(Vec2::new(32.5, 18.25)));
    res.insert(look);
    res.insert(assets);

    // Baseline 2D render without running `extract_mesh3d` at all.
    let (base_stats, base_3d, base_scene, base_out, base_has3d) =
        render_external(&mut renderer, &world_2d, &res, OUT_SMALL, false);
    assert!(!base_has3d);
    assert_eq!(base_3d, Mesh3dFrameStats::default());

    // 2D render WITH `extract_mesh3d` enabled (0 3D entities).
    let (with_stats, with_3d, with_scene, with_out, with_has3d) =
        render_external(&mut renderer, &world_2d, &res, OUT_SMALL, true);
    assert!(!with_has3d);
    assert_eq!(with_3d, Mesh3dFrameStats::default());
    assert_eq!(with_stats.draw_calls, base_stats.draw_calls);
    assert_eq!(with_stats.shift, base_stats.shift);
    assert_eq!(with_scene, base_scene, "SceneTarget bytes must match 100%");
    assert_eq!(with_out, base_out, "Output bytes must match 100%");

    // Add an inactive Camera3d into `world_2d` -> must still be 100% byte-identical.
    let inactive_cam = world_2d.spawn((
        Camera3d {
            active: false,
            ..Camera3d::default()
        },
        Transform::from_xyz(0.0, 2.0, 5.0),
    ));
    let (inact_stats, inact_3d, inact_scene, inact_out, inact_has3d) =
        render_external(&mut renderer, &world_2d, &res, OUT_SMALL, true);
    assert!(!inact_has3d);
    assert_eq!(inact_3d, Mesh3dFrameStats::default());
    assert_eq!(inact_stats.draw_calls, base_stats.draw_calls);
    assert_eq!(inact_scene, base_scene);
    assert_eq!(inact_out, base_out);
    world_2d.despawn(inactive_cam).unwrap();

    // Render an actual 3D Route A2 frame on the same `Renderer`, then render `world_2d` again and
    // verify the `Renderer` returns to 100% byte-identical 2D output with zero state leakage!
    let mut world_3d = World::new();
    world_3d.spawn((
        Camera3d {
            sky_mode: SkyMode3d::SolidColor(Color::from_rgba8(30, 45, 70, 255)),
            ..Camera3d::default()
        },
        Transform::from_xyz(0.0, 0.0, 3.0),
    ));
    world_3d.spawn((DirectionalLight::from_angles(130.0, 45.0),));
    world_3d.spawn((Mesh3d::single(cube_mesh, cube_mat), Transform::IDENTITY));
    let (_, active_3d, _, _, active_has3d) =
        render_external(&mut renderer, &world_3d, &res, OUT_SMALL, true);
    assert!(active_has3d && active_3d.active && active_3d.drawn_submeshes == 1);

    let (after_stats, after_3d, after_scene, after_out, after_has3d) =
        render_external(&mut renderer, &world_2d, &res, OUT_SMALL, true);
    assert!(!after_has3d);
    assert_eq!(after_3d, Mesh3dFrameStats::default());
    assert_eq!(after_stats.draw_calls, base_stats.draw_calls);
    assert_eq!(after_stats.shift, base_stats.shift);
    assert_eq!(after_scene, base_scene, "post-3D 2D recovery SceneTarget");
    assert_eq!(after_out, base_out, "post-3D 2D recovery Output");
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn cross_build_2d_sha256_pin_holds_before_and_after_active_3d_frame() {
    let (vp, world_2d, mut res) = build_canonical_2d_fixture();
    let (gpu_ctx, adapter_info) = gpu_with_info();
    let pinned_driver = resolve_pinned_sha256_policy_from_env(&adapter_info);
    let mut renderer = Renderer::new(gpu_ctx, None, &vp);

    let (cube_mesh, cube_mat) = {
        let assets = res.get_mut::<AssetServer>().unwrap();
        (
            assets.insert(box_mesh(Vec3::ONE)),
            assets.insert(StandardMaterial3d::pbr(Color::rgb(0.75, 0.35, 0.2), 0.45)),
        )
    };

    let out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_3d_m2_cross_build_2d_out"),
            size: wgpu::Extent3d {
                width: OUT_SMALL.x,
                height: OUT_SMALL.y,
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
        view: out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: OUT_SMALL,
        format: wgpu::TextureFormat::Rgba8Unorm,
    });

    let render_2d_digests = |renderer: &mut Renderer, phase_label: &str| -> (String, String) {
        let mut rw = Resources::new();
        extract_look(&world_2d, &res, &mut rw);
        extract_lighting(&world_2d, &res, &mut rw);
        extract_sprites(&world_2d, &res, &mut rw);
        extract_view_zoom(&world_2d, &res, &mut rw);
        extract_mesh3d(&world_2d, &res, &mut rw);
        assert!(rw.get::<ExtractedScene3d>().is_none());

        let stats = renderer.render_frame(&rw, &res, &target);
        assert!(stats.rendered, "{phase_label}: frame must render");
        assert_eq!(renderer.mesh3d_stats(), Mesh3dFrameStats::default());
        let scene_bytes =
            read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
        let out_bytes = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();
        assert_conformant_canonical_2d_frame(&scene_bytes, &out_bytes);

        let scene_sha = sha256_hex(&scene_bytes);
        let out_sha = sha256_hex(&out_bytes);
        if pinned_driver {
            assert_eq!(
                scene_sha, EXPECTED_2D_SCENE_SHA256,
                "{phase_label}: SceneTarget SHA-256"
            );
            assert_eq!(
                out_sha, EXPECTED_2D_OUTPUT_SHA256,
                "{phase_label}: Output SHA-256"
            );
        }
        (scene_sha, out_sha)
    };

    let (before_scene_sha, before_out_sha) = render_2d_digests(&mut renderer, "before_3d");

    // Render an active 3D Route A2 frame on the exact same `Renderer`, then verify the next 2D
    // frame is 100% byte-identical to `before_3d` (and matches the checked-in cross-build SHA-256
    // constants on the pinned reference driver, `common::PINNED_REFERENCE`).
    let mut world_3d = World::new();
    world_3d.spawn((
        Camera3d {
            sky_mode: SkyMode3d::SolidColor(Color::from_rgba8(30, 45, 70, 255)),
            ..Camera3d::default()
        },
        Transform::from_xyz(0.0, 0.0, 3.0),
    ));
    world_3d.spawn((DirectionalLight::from_angles(130.0, 45.0),));
    world_3d.spawn((Mesh3d::single(cube_mesh, cube_mat), Transform::IDENTITY));
    let (_, active_3d, _, _, active_has3d) =
        render_external(&mut renderer, &world_3d, &res, OUT_SMALL, true);
    assert!(active_has3d && active_3d.active && active_3d.drawn_submeshes == 1);

    let (after_scene_sha, after_out_sha) = render_2d_digests(&mut renderer, "after_3d");
    assert_eq!(
        before_scene_sha, after_scene_sha,
        "post-3D SceneTarget round-trip SHA-256"
    );
    assert_eq!(
        before_out_sha, after_out_sha,
        "post-3D Output round-trip SHA-256"
    );
    if pinned_driver {
        println!(
            "[gpu_3d_m2] STRICT SHA-256 verified on pinned driver: backend={:?} name={:?} scene_sha256={after_scene_sha} output_sha256={after_out_sha}",
            adapter_info.backend, adapter_info.name
        );
    } else {
        println!(
            "{}",
            format_unpinned_2d_sha256_skip_banner(
                "gpu_3d_m2",
                &adapter_info,
                true,
                &after_scene_sha,
                &after_out_sha,
                "conformant texel/overlap/margin-ring pins + round-trip 2D byte-identity verified",
            )
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Route A2 Z-Occlusion, Inner (1, 1) Margin Ring, Mirrored Cw & 2D Overlay
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_3d_route_a2_z_occlusion_inner_viewport_margin_and_2d_overlay_pin() {
    let clear_rgba = [18u8, 24, 38, 255];
    let clear = Color::from_rgba8(clear_rgba[0], clear_rgba[1], clear_rgba[2], clear_rgba[3]);
    let vp = small_viewport(clear);
    let mut renderer = Renderer::new(gpu(), None, &vp);

    let mut assets = AssetServer::new("");
    let near_mesh = assets.insert(box_mesh(Vec3::new(0.8, 0.8, 0.2)));
    let far_mesh = assets.insert(box_mesh(Vec3::new(2.2, 1.8, 0.2)));
    // Huge backdrop box extending well past all 4 frustum borders so only the inner (1, 1)
    // viewport/scissor prevents it from touching SceneTarget's 1-px margin ring.
    let backdrop_mesh = assets.insert(box_mesh(Vec3::new(40.0, 40.0, 0.2)));

    let unlit = |c: Color| StandardMaterial3d {
        base_color: c,
        unlit: true,
        ..StandardMaterial3d::default()
    };
    let red_mat = assets.insert(unlit(Color::from_rgba8(255, 0, 0, 255)));
    let blue_mat = assets.insert(unlit(Color::from_rgba8(0, 0, 255, 255)));
    let green_mat = assets.insert(unlit(Color::from_rgba8(0, 200, 0, 255)));
    let badge_img = assets.insert(ImageAsset::solid(6, 6, [255, 230, 0, 255]));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);

    let build_order = |near_first: bool, mirrored_near: bool, with_2d_overlay: bool| {
        let mut world = World::new();
        world.spawn((
            Camera3d {
                projection: Projection3d::Perspective {
                    fov_y_radians: 50.0f32.to_radians(),
                    near: 0.1,
                    far: 50.0,
                },
                resolution: RenderResolution3d::PixelArtSceneTarget,
                sky_mode: SkyMode3d::SolidColor(clear),
                exposure: 1.0,
                active: true,
                order: 0,
            },
            Transform::from_xyz(0.0, 0.0, 3.0),
        ));
        let near_scale = if mirrored_near {
            Vec3::new(-1.0, 1.0, 1.0)
        } else {
            Vec3::ONE
        };
        let near_tr = Transform {
            position: Vec3::new(0.0, 0.0, 0.8),
            rotation: Quat::IDENTITY,
            scale: near_scale,
        };
        let far_tr = Transform::from_xyz(0.0, 0.0, -1.0);
        let back_tr = Transform::from_xyz(0.0, 0.0, -6.0);

        if near_first {
            world.spawn((Mesh3d::single(near_mesh.clone(), red_mat.clone()), near_tr));
            world.spawn((Mesh3d::single(far_mesh.clone(), blue_mat.clone()), far_tr));
            world.spawn((
                Mesh3d::single(backdrop_mesh.clone(), green_mat.clone()),
                back_tr,
            ));
        } else {
            world.spawn((
                Mesh3d::single(backdrop_mesh.clone(), green_mat.clone()),
                back_tr,
            ));
            world.spawn((Mesh3d::single(far_mesh.clone(), blue_mat.clone()), far_tr));
            world.spawn((Mesh3d::single(near_mesh.clone(), red_mat.clone()), near_tr));
        }
        if with_2d_overlay {
            // No `Camera2d` entity or resource is spawned: `extract_sprites` falls back to
            // `Camera2d::default()` (`Vec2::ZERO, zoom = 1`), so top-left of the 64x36 view is
            // `(-32, -18)`, placing `(-28, -14)` at interior texel `(4, 4)` (`SceneTarget` `(5, 5)`).
            world.spawn((
                Sprite::new(badge_img.clone()),
                Transform::from_xy(-28.0, -14.0),
                RenderLayer::ACTORS,
            ));
        }
        world
    };

    let w_a = build_order(true, false, false);
    let w_b = build_order(false, false, false);
    let (stats_a, s3d_a, scene_a, out_a, _) =
        render_external(&mut renderer, &w_a, &res, OUT_SMALL, true);
    let (_stats_b, s3d_b, scene_b, out_b, _) =
        render_external(&mut renderer, &w_b, &res, OUT_SMALL, true);

    assert_eq!(stats_a.shift, IVec2::ZERO, "Route A2 shift must be zero");
    assert_eq!(s3d_a.drawn_submeshes, 3);
    assert_eq!(s3d_b.drawn_submeshes, 3);
    assert_eq!(
        scene_a, scene_b,
        "Depth24Plus Z-occlusion must be 100% spawn-order independent"
    );
    assert_eq!(out_a, out_b);

    let st_size = renderer.scene_target().size();
    assert_eq!(st_size, UVec2::new(66, 38));

    // Verify every single texel on the 1-px outer margin ring equals exact `clear_rgba`!
    for x in 0..st_size.x {
        assert_eq!(
            pixel_at(&scene_a, st_size.x, x, 0),
            clear_rgba,
            "top margin row leaked at x={x}"
        );
        assert_eq!(
            pixel_at(&scene_a, st_size.x, x, st_size.y - 1),
            clear_rgba,
            "bottom margin row leaked at x={x}"
        );
    }
    for y in 0..st_size.y {
        assert_eq!(
            pixel_at(&scene_a, st_size.x, 0, y),
            clear_rgba,
            "left margin col leaked at y={y}"
        );
        assert_eq!(
            pixel_at(&scene_a, st_size.x, st_size.x - 1, y),
            clear_rgba,
            "right margin col leaked at y={y}"
        );
    }

    // Center texel `(33, 19)` = near red box; off-center `(23, 19)` = far blue box;
    // corner interior `(3, 3)` = green backdrop.
    let center_px = pixel_at(&scene_a, st_size.x, 33, 19);
    assert!(
        center_px[0] >= 250 && center_px[1] <= 5 && center_px[2] <= 5,
        "expected near red at center, got {center_px:?}"
    );
    let mid_px = pixel_at(&scene_a, st_size.x, 22, 19);
    assert!(
        mid_px[2] >= 250 && mid_px[0] <= 5 && mid_px[1] <= 5,
        "expected far blue in ring, got {mid_px:?}"
    );
    let corner_px = pixel_at(&scene_a, st_size.x, 3, 3);
    assert!(
        corner_px[1] >= 195 && corner_px[0] <= 5 && corner_px[2] <= 5,
        "expected green backdrop in interior corner, got {corner_px:?}"
    );

    // Mirrored `FrontFace::Cw` near box (`scale = (-1, 1, 1)`) must render red identically!
    let w_mirror = build_order(true, true, false);
    let (_, _, scene_mirror, _, _) =
        render_external(&mut renderer, &w_mirror, &res, OUT_SMALL, true);
    let mirror_center = pixel_at(&scene_mirror, st_size.x, 33, 19);
    assert!(
        mirror_center[0] >= 250 && mirror_center[1] <= 5 && mirror_center[2] <= 5,
        "mirrored FrontFace::Cw mesh was culled or mis-shaded: {mirror_center:?}"
    );

    // Route A2 + 2D overlay coexistence (default `Camera2d` + `LoadOp::Load` on `SceneTarget`):
    let w_overlay = build_order(true, false, true);
    let (_, _, scene_ov, _, _) = render_external(&mut renderer, &w_overlay, &res, OUT_SMALL, true);
    let badge_px = pixel_at(&scene_ov, st_size.x, 6, 6);
    assert!(
        badge_px[0] >= 250 && badge_px[1] >= 225 && badge_px[2] <= 5,
        "expected yellow 2D overlay sprite at (6, 6), got {badge_px:?}"
    );
    assert_eq!(
        pixel_at(&scene_ov, st_size.x, 33, 19),
        center_px,
        "2D overlay pass must LoadOp::Load 3D scene without clearing it"
    );
}

// ---------------------------------------------------------------------------
// 4. Side-by-Side PBR vs ADR-0007 StylizedBanded Lighting Property Pins (Thresholds, No Image Hash)
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_3d_pbr_vs_stylized_banded_lighting_property_pins() {
    let logical = UVec2::new(240, 120);
    let out_sz = UVec2::new(240, 120);
    let clear = Color::from_rgba8(14, 18, 26, 255);
    let vp = ViewportConfig {
        internal_size: logical,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: clear,
        ..ViewportConfig::default()
    };
    let mut renderer = Renderer::new(gpu(), None, &vp);

    let mut assets = AssetServer::new("");
    let sphere = assets.insert(uv_sphere(0.95, 48, 32));
    let terracotta = Color::from_rgba8(216, 132, 92, 255);
    let pbr_mat = assets.insert(StandardMaterial3d::pbr(terracotta, 0.42));
    let stylized_mat = assets.insert(StandardMaterial3d::stylized_banded(
        terracotta, 3, 0.35, 0.25,
    ));

    let mut world = World::new();
    world.spawn((
        Camera3d {
            projection: Projection3d::Orthographic {
                vertical_size: 2.5,
                near: 0.1,
                far: 25.0,
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::SolidColor(clear),
            exposure: 1.0,
            active: true,
            order: 0,
        },
        Transform::from_xyz(0.0, 0.0, 5.0),
    ));
    // Low eastern sun (`azimuth = 95°`, `elevation = 18°`) so `N · L` sweeps from `-0.72` (below
    // `-wrap = -0.35`, Band `0/3`) through Bands `1/3`, `2/3`, and `3/3` across the equator.
    let sun = DirectionalLight::from_angles(95.0, 18.0)
        .with_color(Vec3::new(1.0, 0.96, 0.88))
        .with_intensity(0.85);
    let sky = SkyLight::new(Vec3::new(0.26, 0.34, 0.52), Vec3::new(0.14, 0.11, 0.09))
        .with_intensity(0.45);
    world.spawn((sun,));
    world.spawn((
        Mesh3d::single(sphere.clone(), pbr_mat),
        Transform::from_xyz(-1.15, 0.0, 0.0),
    ));
    world.spawn((
        Mesh3d::single(sphere, stylized_mat),
        Transform::from_xyz(1.15, 0.0, 0.0),
    ));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(sky);
    res.insert(assets);

    let (_, s3d, scene, _, _) = render_external(&mut renderer, &world, &res, out_sz, true);
    assert_eq!(s3d.drawn_submeshes, 2);
    assert_eq!(s3d.directional_lights, 1);

    let st_w = renderer.scene_target().size().x;
    let mid_y = 61u32; // interior y=60 -> SceneTarget y=61

    // Left sphere (PBR) center is around x = 66 (`-1.15 / 2.5 * 120 + 121`);
    // Right sphere (StylizedBanded) center is around x = 176 (`+1.15 / 2.5 * 120 + 121`).
    let pbr_shadow = luma_srgb(pixel_at(&scene, st_w, 36, mid_y));
    let pbr_lit = luma_srgb(pixel_at(&scene, st_w, 96, mid_y));
    let sty_shadow = luma_srgb(pixel_at(&scene, st_w, 146, mid_y));
    let sty_lit = luma_srgb(pixel_at(&scene, st_w, 206, mid_y));

    assert!(
        pbr_lit > pbr_shadow + 0.20 && pbr_shadow > 0.05,
        "PBR sphere must show lit > shadow > sky-fill floor: lit={pbr_lit}, shadow={pbr_shadow}"
    );
    assert!(
        sty_lit > sty_shadow + 0.20 && sty_shadow > 0.05,
        "StylizedBanded sphere must show lit > shadow > sky-fill floor: lit={sty_lit}, shadow={sty_shadow}"
    );

    // Compare equivalent local coordinates across the two spheres (`dx in -36..=36`):
    // PBR must vary smoothly across nearly every step, while 3-band StylizedBanded must exhibit
    // flat quantized plateaus (many adjacent pixel pairs with `|dluma| < 0.004`) and clear visual
    // divergence from PBR.
    let mut pbr_flat_pairs = 0u32;
    let mut sty_flat_pairs = 0u32;
    let mut differing_samples = 0u32;
    for dx in -34i32..34i32 {
        let p0 = pixel_at(&scene, st_w, (66 + dx) as u32, mid_y);
        let p1 = pixel_at(&scene, st_w, (66 + dx + 1) as u32, mid_y);
        let s0 = pixel_at(&scene, st_w, (176 + dx) as u32, mid_y);
        let s1 = pixel_at(&scene, st_w, (176 + dx + 1) as u32, mid_y);
        if (luma_srgb(p1) - luma_srgb(p0)).abs() < 0.0035 {
            pbr_flat_pairs += 1;
        }
        if (luma_srgb(s1) - luma_srgb(s0)).abs() < 0.0035 {
            sty_flat_pairs += 1;
        }
        let max_ch_diff = p0
            .iter()
            .zip(s0.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        if max_ch_diff >= 6 {
            differing_samples += 1;
        }
    }
    assert!(
        sty_flat_pairs > pbr_flat_pairs + 12,
        "StylizedBanded must have noticeably more quantized band plateaus than smooth PBR \
         (sty_flat={sty_flat_pairs}, pbr_flat={pbr_flat_pairs})"
    );
    assert!(
        differing_samples >= 20,
        "PBR and StylizedBanded spheres must produce distinct shading profiles ({differing_samples})"
    );

    // Insert a brighter `LightReference` (2x sun/sky intensity): `E_ref(+Y)` doubles, so
    // `StylizedBanded`'s `E / E_ref` ratio drops while `Pbr` stays unchanged!
    let bright_ref = LightReference::new(
        &sun.with_intensity(sun.intensity * 2.2),
        sky.with_intensity(sky.intensity * 2.2),
    );
    res.insert(bright_ref);
    let (_, _, scene_ref, _, _) = render_external(&mut renderer, &world, &res, out_sz, true);
    let pbr_lit_after = pixel_at(&scene_ref, st_w, 96, mid_y);
    let sty_lit_after = luma_srgb(pixel_at(&scene_ref, st_w, 206, mid_y));
    assert_eq!(
        pbr_lit_after,
        pixel_at(&scene, st_w, 96, mid_y),
        "LightReference only normalizes ADR-0007 StylizedBanded receivers, not physical PBR"
    );
    assert!(
        sty_lit_after < sty_lit - 0.07 && sty_lit_after > 0.20,
        "higher E_ref(+Y) must reduce StylizedBanded ratio: before={sty_lit}, after={sty_lit_after}"
    );
}

// ---------------------------------------------------------------------------
// 5. Dawn-to-Dusk Time-of-Day Showcase Sun Arc & Contact-Sheet PNG Proof
// ---------------------------------------------------------------------------

/// Game/showcase-side sun & moon rig computed from `WorldClock` (`ADR-0008` §8: no sun arc lives
/// inside engine core/render).
struct ShowcaseSunRig {
    sun: DirectionalLight,
    moon: DirectionalLight,
    sky: SkyLight,
}

fn evaluate_showcase_sun_arc(clock: &WorldClock) -> ShowcaseSunRig {
    let hour = (clock.seconds_of_day() / 3600.0) as f32;
    // Day progression u in [0, 1] across 05:00 -> 20:00 (15h daylight window).
    let day_u = ((hour - 5.0) / 15.0).clamp(0.0, 1.0);
    let sun_azimuth = 78.0 + day_u * 196.0; // East-northeast (78°) -> South (176°) -> West-northwest (274°)
    let sun_arc = (day_u * std::f32::consts::PI).sin();
    let is_day = (5.0..=20.0).contains(&hour);
    let sun_elev = if is_day { 4.0 + 58.0 * sun_arc } else { 5.0 };

    let warm = (1.0 - sun_arc).powi(2);
    let sun_color = Vec3::new(1.0, 0.62 + 0.35 * sun_arc, 0.36 + 0.56 * sun_arc)
        .lerp(Vec3::new(1.0, 0.48, 0.22), warm * 0.45);
    let sun_intensity = if is_day {
        (0.14 + 0.84 * sun_arc.powf(0.75)) * (1.0 - 0.25 * warm)
    } else {
        0.0
    };

    // Cool opposite moon active during twilight & night.
    let night_weight = if !is_day {
        1.0
    } else if !(6.5..=18.5).contains(&hour) {
        0.35
    } else {
        0.0
    };
    let moon = DirectionalLight::from_angles(315.0, 42.0)
        .with_color(Vec3::new(0.45, 0.62, 0.98))
        .with_intensity(0.22 * night_weight)
        .with_shadows(false);

    let sky_zenith = if is_day {
        Vec3::new(0.42, 0.26, 0.34).lerp(Vec3::new(0.26, 0.44, 0.72), sun_arc)
    } else {
        Vec3::new(0.04, 0.07, 0.16)
    };
    let ground_bounce = if is_day {
        Vec3::new(0.22, 0.13, 0.10).lerp(Vec3::new(0.20, 0.19, 0.16), sun_arc)
    } else {
        Vec3::new(0.02, 0.03, 0.06)
    };
    let sky_intensity = if is_day { 0.34 + 0.38 * sun_arc } else { 0.45 };

    ShowcaseSunRig {
        sun: DirectionalLight::from_angles(sun_azimuth, sun_elev)
            .with_color(sun_color)
            .with_intensity(sun_intensity),
        moon,
        sky: SkyLight::new(sky_zenith, ground_bounce).with_intensity(sky_intensity),
    }
}

fn checker_plaza_texture() -> ImageAsset {
    let (w, h) = (64u32, 64u32);
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let tile = ((x / 8) + (y / 8)) % 2 == 0;
            let mortar = x % 8 == 0 || y % 8 == 0;
            let c = if mortar {
                [112, 108, 102, 255]
            } else if tile {
                [188, 180, 166, 255]
            } else {
                [154, 148, 138, 255]
            };
            let i = ((y * w + x) * 4) as usize;
            rgba8[i..i + 4].copy_from_slice(&c);
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8,
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_3d_dawn_to_dusk_contact_sheet_proof() {
    let panel_logical = UVec2::new(320, 180);
    let panel_out = UVec2::new(640, 360);
    let vp = ViewportConfig {
        internal_size: panel_logical,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: Color::from_rgba8(14, 18, 28, 255),
        ..ViewportConfig::default()
    };
    let mut renderer = Renderer::new(gpu(), None, &vp);

    let mut assets = AssetServer::new("");
    let plaza_tex = assets.insert(checker_plaza_texture());
    let floor_mesh = assets.insert(plane(Vec2::new(11.0, 8.0)));
    let plinth_mesh = assets.insert(box_mesh(Vec3::new(1.5, 0.45, 1.5)));
    let column_mesh = assets.insert(cylinder(0.24, 1.85, 20));
    let orb_mesh = assets.insert(uv_sphere(0.62, 32, 20));
    let arch_mesh = assets.insert(torus(1.05, 0.22, 32, 16));
    let fin_mesh = assets.insert(box_mesh(Vec3::new(0.32, 1.15, 0.75)));

    let mut floor_mat_asset = StandardMaterial3d::pbr(Color::WHITE, 0.78);
    floor_mat_asset.base_color_texture = Some(plaza_tex);
    floor_mat_asset.uv_scale = Vec2::splat(3.0);
    let floor_mat = assets.insert(floor_mat_asset);

    // Left courtyard wing: PBR materials.
    let pbr_stone = assets.insert(StandardMaterial3d::pbr(
        Color::from_rgba8(212, 198, 178, 255),
        0.55,
    ));
    let pbr_orb = assets.insert(StandardMaterial3d::metal(
        Color::from_rgba8(226, 152, 94, 255),
        0.35,
        0.26,
    ));
    let pbr_arch = assets.insert(StandardMaterial3d::pbr(
        Color::from_rgba8(122, 174, 214, 255),
        0.38,
    ));

    // Right courtyard wing: ADR-0007 StylizedBanded materials with identical base colours!
    let sty_stone = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(212, 198, 178, 255),
        3,
        0.42,
        0.22,
    ));
    let sty_orb = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(226, 152, 94, 255),
        4,
        0.35,
        0.40,
    ));
    let sty_arch = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(122, 174, 214, 255),
        3,
        0.40,
        0.30,
    ));

    let mut world = World::new();
    let orbit = OrbitFlyCameraController {
        target: Vec3::new(0.0, 0.85, 0.0),
        distance: 6.4,
        yaw_rad: 0.0,
        pitch_rad: -0.34,
    };
    world.spawn((
        Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 44.0f32.to_radians(),
                near: 0.1,
                far: 60.0,
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::ProceduralAtmosphere,
            exposure: 1.05,
            active: true,
            order: 0,
        },
        orbit.to_transform(),
    ));

    let sun_entity = world.spawn((DirectionalLight::from_angles(120.0, 45.0),));
    let moon_entity = world.spawn((DirectionalLight::from_angles(315.0, 40.0)
        .with_intensity(0.0)
        .with_shadows(false),));

    // Shared plaza floor + central arch framing both wings.
    world.spawn((
        Mesh3d::single(floor_mesh, floor_mat),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));
    world.spawn((
        Mesh3d::single(arch_mesh.clone(), pbr_arch),
        Transform {
            position: Vec3::new(-0.95, 1.35, -1.35),
            rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            scale: Vec3::splat(0.72),
        },
    ));
    world.spawn((
        Mesh3d::single(arch_mesh, sty_arch),
        Transform {
            position: Vec3::new(0.95, 1.35, -1.35),
            rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            scale: Vec3::splat(0.72),
        },
    ));

    // Left PBR wing (`x < 0`) and Right StylizedBanded wing (`x > 0`, including mirrored fin!).
    for (side_x, stone, orb, mirror) in [
        (-1.75f32, pbr_stone, pbr_orb, false),
        (1.75f32, sty_stone, sty_orb, true),
    ] {
        world.spawn((
            Mesh3d::single(plinth_mesh.clone(), stone.clone()),
            Transform::from_xyz(side_x, 0.225, 0.15),
        ));
        world.spawn((
            Mesh3d::single(orb_mesh.clone(), orb),
            Transform::from_xyz(side_x, 1.07, 0.15),
        ));
        world.spawn((
            Mesh3d::single(column_mesh.clone(), stone.clone()),
            Transform::from_xyz(side_x * 1.38, 0.925, -0.95),
        ));
        world.spawn((
            Mesh3d::single(fin_mesh.clone(), stone),
            Transform {
                position: Vec3::new(side_x * 0.55, 0.575, 0.85),
                rotation: Quat::from_rotation_y(if mirror { -0.35 } else { 0.35 }),
                scale: if mirror {
                    Vec3::new(-1.0, 1.0, 1.0)
                } else {
                    Vec3::ONE
                },
            },
        ));
    }

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);

    let hours: [(f64, &str); 6] = [
        (5.5 * 3600.0, "05:30 DAWN"),
        (8.5 * 3600.0, "08:30 MORNING"),
        (12.5 * 3600.0, "12:30 HIGH NOON"),
        (16.75 * 3600.0, "16:45 GOLDEN HR"),
        (19.25 * 3600.0, "19:15 DUSK"),
        (23.5 * 3600.0, "23:30 MIDNIGHT"),
    ];

    let mut panels: Vec<(&str, Vec<u8>, f32)> = Vec::with_capacity(hours.len());
    for (secs, label) in hours {
        let mut clock = WorldClock::default();
        clock.set_time(WorldTime::new(0, secs));
        let rig = evaluate_showcase_sun_arc(&clock);
        *world.get::<&mut DirectionalLight>(sun_entity).unwrap() = rig.sun;
        *world.get::<&mut DirectionalLight>(moon_entity).unwrap() = rig.moon;
        res.insert(rig.sky);

        let (_, s3d, _, out_rgba, has3d) =
            render_external(&mut renderer, &world, &res, panel_out, true);
        assert!(has3d && s3d.active && s3d.drawn_submeshes >= 10);

        let mean_luma = out_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(luma_srgb)
            .sum::<f32>()
            / (panel_out.x * panel_out.y) as f32;
        panels.push((label, out_rgba, mean_luma));
    }

    let dawn_luma = panels[0].2;
    let morning_luma = panels[1].2;
    let noon_luma = panels[2].2;
    let dusk_luma = panels[4].2;
    let night_luma = panels[5].2;
    assert!(
        noon_luma > morning_luma
            && morning_luma > dawn_luma
            && dawn_luma > night_luma
            && dusk_luma > night_luma
            && night_luma > 0.015,
        "diurnal luminance curve out of order: dawn={dawn_luma:.3}, morning={morning_luma:.3}, \
         noon={noon_luma:.3}, dusk={dusk_luma:.3}, night={night_luma:.3}"
    );

    // Morning sun is in the east (+X right) while Golden Hour sun is in the west (-X left):
    // verify the PBR orb's right face vs left face flips brightness across the day!
    // Left orb projects around `x = 186, y = 196` in the 640x360 panel.
    let morning_east_minus_west = luma_srgb(pixel_at(&panels[1].1, panel_out.x, 208, 196))
        - luma_srgb(pixel_at(&panels[1].1, panel_out.x, 164, 196));
    let golden_east_minus_west = luma_srgb(pixel_at(&panels[3].1, panel_out.x, 208, 196))
        - luma_srgb(pixel_at(&panels[3].1, panel_out.x, 164, 196));
    assert!(
        morning_east_minus_west > 0.05 && golden_east_minus_west < -0.05,
        "sun azimuth traversal must flip east/west highlight across the orb: \
         morning_diff={morning_east_minus_west:.3}, golden_diff={golden_east_minus_west:.3}"
    );

    // Assemble 2x3 contact sheet (`1304 x 1144`) and round-trip decode via `ImageAsset::from_png_bytes`.
    let pad = 8u32;
    let header_h = 32u32;
    let sheet_w = pad * 3 + panel_out.x * 2;
    let sheet_h = header_h + pad * 4 + panel_out.y * 3;
    let mut sheet = vec![16u8; (sheet_w * sheet_h * 4) as usize];
    for px in sheet.as_chunks_mut::<4>().0 {
        *px = [18, 20, 28, 255];
    }
    draw_text_5x7(
        &mut sheet,
        sheet_w,
        sheet_h,
        12,
        9,
        2,
        [236, 240, 248, 255],
        "PATINA M2 ROUTE A2 (320X180 -> 2X): PBR (L) VS STYLIZED BANDED (R)",
    );

    for (idx, (label, rgba, _)) in panels.iter().enumerate() {
        let col = (idx % 2) as u32;
        let row = (idx / 2) as u32;
        let ox = pad + col * (panel_out.x + pad);
        let oy = header_h + pad + row * (panel_out.y + pad);
        for py in 0..panel_out.y {
            let src_off = (py * panel_out.x * 4) as usize;
            let dst_off = (((oy + py) * sheet_w + ox) * 4) as usize;
            let row_len = (panel_out.x * 4) as usize;
            sheet[dst_off..dst_off + row_len].copy_from_slice(&rgba[src_off..src_off + row_len]);
        }
        // Subtle dark badge behind panel label for readability across bright & dark hours.
        fill_rect(
            &mut sheet,
            sheet_w,
            sheet_h,
            ox + 6,
            oy + 6,
            206,
            20,
            [12, 14, 22, 220],
        );
        draw_text_5x7(
            &mut sheet,
            sheet_w,
            sheet_h,
            ox + 12,
            oy + 9,
            2,
            [255, 238, 184, 255],
            label,
        );
    }

    let png_bytes = encode_rgba8_png(sheet_w, sheet_h, &sheet);
    let decoded = ImageAsset::from_png_bytes(&png_bytes).expect("valid RFC 2083 PNG");
    assert_eq!((decoded.width, decoded.height), (sheet_w, sheet_h));

    if let Ok(out_path) = std::env::var("M2_PROOF_PNG")
        && !out_path.trim().is_empty()
    {
        std::fs::write(&out_path, &png_bytes).expect("write M2_PROOF_PNG");
        eprintln!(
            "wrote M2 dawn-to-dusk contact sheet: {out_path} ({} B)",
            png_bytes.len()
        );
    }
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency PNG Encoder + 5x7 Pixel Font for Contact Sheet
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn fill_rect(buf: &mut [u8], w: u32, h: u32, rx: u32, ry: u32, rw: u32, rh: u32, c: [u8; 4]) {
    let a = c[3] as u32;
    for y in ry..(ry + rh).min(h) {
        for x in rx..(rx + rw).min(w) {
            let i = ((y * w + x) * 4) as usize;
            buf[i] = ((c[0] as u32 * a + buf[i] as u32 * (255 - a)) / 255) as u8;
            buf[i + 1] = ((c[1] as u32 * a + buf[i + 1] as u32 * (255 - a)) / 255) as u8;
            buf[i + 2] = ((c[2] as u32 * a + buf[i + 2] as u32 * (255 - a)) / 255) as u8;
            buf[i + 3] = 255;
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        ':' => [
            0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '>' => [
            0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0; 7],
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_text_5x7(
    buf: &mut [u8],
    w: u32,
    h: u32,
    mut x: u32,
    y: u32,
    scale: u32,
    c: [u8; 4],
    text: &str,
) {
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 != 0 {
                    fill_rect(
                        buf,
                        w,
                        h,
                        x + col * scale,
                        y + (row as u32) * scale,
                        scale,
                        scale,
                        c,
                    );
                }
            }
        }
        x += 6 * scale;
    }
}

fn crc32_png(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32_zlib(bytes: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in bytes {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32_png(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), (width * height * 4) as usize);
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    // Zlib stream using uncompressed stored DEFLATE blocks (max 65535 bytes each).
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65_535 + 2) * 5 + 6);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        zlib.push(u8::from(is_last));
        let len = chunk.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32_zlib(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA8
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}
