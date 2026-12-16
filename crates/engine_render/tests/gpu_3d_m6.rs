//! Phase 2 3D Milestone `M6` GPU verification suite (`ADR-0010` §4.1.2, §5.1, §6):
//!
//! 1. Procedural Rayleigh/Mie sky dome (`sky3d.wgsl` + [`SkyDomeSettings3d`]):
//!    - Lazy pipeline compilation (`sky_pipeline_compiled == false`, `sky_drawn == false` when
//!      absent or `SkyDomeSettings3d::disabled()`, with `disabled() == absent` `0-LSB` identity);
//!    - Diurnal `Dawn` (East sunrise glow > West) -> `Noon` (`zenith > horizon` + `0-LSB` star
//!      absence) -> `Dusk` (West sunset glow > East) -> `Night` (sparse PCG `u32` procedural
//!      starfield rotated by `Environment` / `WorldClock` `day_fraction` and occluded by
//!      `Environment::weather().cloud_cover = 1.0`);
//!    - World-ray solar-disc tracking under `+20°` camera pitch (killing screen-UV-pinned sky
//!      shaders) + `cloud_cover = 1.0` direct solar-disc attenuation (`> 0.35` linear luma drop);
//!    - Early-Z `Opaque` black pillar occlusion (`[0, 0, 0, 255]`, killing `CompareFunction::Always`
//!      sky depth) and `Opaque`/`Mask` -> `SkyDome` -> `AlphaMode3d::Blend` draw ordering
//!      (translucent amber glass composited over blue sky, killing sky-after-blend ordering).
//! 2. Singularity-free analytical 3D exponential height fog (`mesh3d.wgsl` + [`HeightFogSettings3d`]
//!    + [`evaluate_exponential_height_fog_cpu`]):
//!    - `WeatherState::CLEAR` (`fog_density == 0.0`) and `HeightFogSettings3d::disabled()` `0-LSB`
//!      byte-identity vs absent (`active_fog_density == 0.0`);
//!    - `Environment::weather().fog_density` coupling (`0.35 -> 0.85`), `start_distance_m` zero-fog
//!      near buffer, and monotonic distance (`near < mid < far`);
//!    - Same-distance (`d = 18.0 m`) low valley (`y = -2 m`) vs elevated peak (`y = +10 m`) vertical
//!      decay (`luma_valley > luma_peak + 0.20`, killing flat `k_h = 0` distance-only fog);
//!    - `<= 2` sRGB LSB GPU-vs-CPU parity against [`evaluate_exponential_height_fog_cpu`] across
//!      slanted high-camera (`C_y = 12 m -> P_y = 0 m`, killing BOTH startpoint-only `sigma(C.y)`
//!      and endpoint-only `sigma(P.y)` approximations), horizontal `D.y == 0` Taylor-branch
//!      (`|u| <= 1e-3`), and steep `C_y = +950 m -> P_y = 0 m` rays across `unlit`,
//!      `ShadingModel3d::StylizedBanded`, and `ShadingModel3d::Pbr`;
//!    - Forward-sun vs anti-sun Mie directional inscattering asymmetry (`> 0.10` linear luma);
//!    - Hostile `NaN` / `±Inf` / negative atmosphere config sweep (`0` panics, `0` uncaptured
//!      `wgpu` errors) + explicit negative pin proving `0` 2D `PostFog` (`PostResolve`) bleed when
//!      garish `LookSettings::fog` is enabled alongside `Camera3d`.
//! 3. Real `wgpu::Limits::downlevel_webgl2_defaults()` (`max_texture_dimension_2d = 2048`) device
//!    smoke pin running `SkyDomeSettings3d` + `HeightFogSettings3d` + `DirectionalShadowSettings3d`
//!    with `0` validation errors.
//! 4. `STRICT` pinned `M6` 3D golden (`EXPECTED_3D_M6_VULKAN_SHA256` & `EXPECTED_3D_M6_GL_SHA256`),
//!    5-panel `3216×360` `Dawn -> Noon -> Dusk -> Night -> Dense Valley Height Fog` visual proof
//!    strip (`M6_PROOF_PNG`), 2D (`PostLights` + `PostBloom` + `PostFog`) -> 3D (`M6`) -> 2D
//!    post-stack bit-identical recovery, and 5-digest two-frame `canonical_d1` / `frac_d2` 2D
//!    round-trip byte-identity.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_assets::{AssetServer, ImageAsset};
use engine_core::world_space::{self, PixelsPerMeter};
use engine_core::{
    Color, Environment, RenderLayer, Resources, ScalingMode, Transform, ViewportConfig,
    WeatherState, World, WorldClock, WorldTime,
};
use engine_mesh::{
    AlphaMode3d, Camera3d, HeightFogEvalParams3d, HeightFogSettings3d, Mesh3d, Projection3d,
    SkyDomeSettings3d, SkyMode3d, StandardMaterial3d, box_mesh, cylinder,
    evaluate_exponential_height_fog_cpu, linear_channel_to_srgb, plane, srgb_channel_to_linear,
    torus, uv_sphere,
};
use engine_render::lighting::{LightReference, LightingSettings, SpotLight};
use engine_render::mesh3d::{
    DirectionalShadowSettings3d, ExtractedScene3d, Mesh3dFrameStats, RenderStats3d, extract_mesh3d,
    yup_meters_to_ground_light,
};
use engine_render::{
    BloomSettings, DirectionalLight, ExternalTarget, FogSettings, GpuContext, LightSettings,
    LookQuality, LookSettings, PointLight2d, RenderFrameStats, RenderTarget, Renderer, SkyLight,
    Sprite, extract_lighting, extract_look, extract_sprites, extract_view_zoom, read_texture_rgba8,
    wgpu,
};
use glam::{Quat, UVec2, Vec2, Vec3};

mod common;

use common::{
    EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256, EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
    EXPECTED_2D_FRAC_D2_SCENE_SHA256, EXPECTED_2D_OUTPUT_SHA256, EXPECTED_2D_SCENE_SHA256,
    EXPECTED_3D_M6_GL_SHA256, EXPECTED_3D_M6_VULKAN_SHA256, FRAC_D2_EXPECTED_SHIFT,
    FRAC_D2_FILT_OUTPUT_SIZE, FRAC_D2_INT_OUTPUT_SIZE, assert_conformant_canonical_2d_frame,
    assert_conformant_fractional_density2_2d_frame, build_canonical_2d_fixture,
    build_fractional_density2_2d_fixture, format_unpinned_2d_frac_d2_sha256_skip_banner,
    format_unpinned_2d_sha256_skip_banner, format_unpinned_3d_m6_sha256_skip_banner, gpu,
    gpu_with_info, resolve_pinned_sha256_policy_from_env, sha256_hex,
};

const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn viewport_for(size: UVec2, clear: Color) -> ViewportConfig {
    ViewportConfig {
        internal_size: size,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: clear,
        ..ViewportConfig::default()
    }
}

fn render_external_fmt(
    renderer: &mut Renderer,
    world: &World,
    res: &Resources,
    out_size: UVec2,
    out_format: wgpu::TextureFormat,
    run_mesh3d_extract: bool,
) -> (RenderFrameStats, RenderStats3d, Vec<u8>, Vec<u8>, bool) {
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
            label: Some("gpu_3d_m6_out"),
            size: wgpu::Extent3d {
                width: out_size.x,
                height: out_size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target = RenderTarget::External(ExternalTarget {
        view: out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: out_size,
        format: out_format,
    });
    let stats = renderer.render_frame(&rw, res, &target);
    let stats_3d: RenderStats3d = renderer.mesh3d_stats();
    let stats_3d_as_mesh: Mesh3dFrameStats = stats_3d;
    assert_eq!(stats_3d, stats_3d_as_mesh);
    let scene_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
    let out_bytes = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();
    (stats, stats_3d, scene_bytes, out_bytes, has_scene3d)
}

fn render_external(
    renderer: &mut Renderer,
    world: &World,
    res: &Resources,
    out_size: UVec2,
    run_mesh3d_extract: bool,
) -> (RenderFrameStats, RenderStats3d, Vec<u8>, Vec<u8>, bool) {
    render_external_fmt(
        renderer,
        world,
        res,
        out_size,
        OUT_FORMAT,
        run_mesh3d_extract,
    )
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn luma_linear(px: [u8; 4]) -> f32 {
    0.2126 * srgb_channel_to_linear(px[0] as f32 / 255.0)
        + 0.7152 * srgb_channel_to_linear(px[1] as f32 / 255.0)
        + 0.0722 * srgb_channel_to_linear(px[2] as f32 / 255.0)
}

fn max_channel_abs_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn transform_looking_at(eye: Vec3, target: Vec3, up: Vec3) -> Transform {
    let f = (target - eye).normalize();
    let r = f.cross(up).normalize();
    let u = r.cross(f);
    let rot = Quat::from_mat3(&glam::Mat3::from_cols(r, u, -f)).normalize();
    Transform {
        position: eye,
        rotation: rot,
        scale: Vec3::ONE,
    }
}

fn world_to_pixel(
    world_pos: Vec3,
    cam: &Camera3d,
    cam_tf: &Transform,
    vp_size: UVec2,
) -> Option<(u32, u32)> {
    let aspect = vp_size.x as f32 / vp_size.y.max(1) as f32;
    let vp = cam.view_proj(cam_tf, aspect);
    let clip = vp * world_pos.extend(1.0);
    if clip.w <= 1e-5 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !(-0.995..=0.995).contains(&ndc.x)
        || !(-0.995..=0.995).contains(&ndc.y)
        || !(0.0..=1.0).contains(&ndc.z)
    {
        return None;
    }
    let u = 0.5 * (ndc.x + 1.0);
    let v = 0.5 * (1.0 - ndc.y);
    let px = (u * vp_size.x as f32)
        .floor()
        .clamp(0.0, (vp_size.x - 1) as f32) as u32;
    let py = (v * vp_size.y as f32)
        .floor()
        .clamp(0.0, (vp_size.y - 1) as f32) as u32;
    Some((px, py))
}

fn weather_with(fog_density: f32, cloud_cover: f32) -> WeatherState {
    let mut w = WeatherState::CLEAR;
    w.fog_density = fog_density;
    w.cloud_cover = cloud_cover;
    w
}

fn env_at_hour(hour: f64, fog_density: f32, cloud_cover: f32) -> Environment {
    let clock = WorldClock::new(WorldTime::from_hour(0, hour));
    Environment::new(clock.snapshot(), weather_with(fog_density, cloud_cover))
}

/// CPU mirror of `tonemap_pbr_neutral` in `mesh3d.wgsl` (`start_compression = 0.76`, `desaturation = 0.15`).
fn tonemap_pbr_neutral_cpu(color: Vec3) -> Vec3 {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = color.x.min(color.y.min(color.z));
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let mut c = (color - Vec3::splat(offset)).max(Vec3::ZERO);
    let peak = c.x.max(c.y.max(c.z));
    if peak < start_compression {
        return c;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    c *= new_peak / peak.max(1e-6);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    c.lerp(Vec3::splat(new_peak), g)
}

fn linear_rgb_to_srgb8(lin: Vec3) -> [u8; 4] {
    let c = lin.clamp(Vec3::ZERO, Vec3::ONE);
    [
        (linear_channel_to_srgb(c.x) * 255.0).round() as u8,
        (linear_channel_to_srgb(c.y) * 255.0).round() as u8,
        (linear_channel_to_srgb(c.z) * 255.0).round() as u8,
        255,
    ]
}

fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let crc32 = |bytes: &[u8]| -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    };
    let adler32 = |bytes: &[u8]| -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in bytes {
            a = (a + u32::from(byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    };
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65_535 + 2) * 5 + 6);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (idx, chunk) in chunks.iter().enumerate() {
        zlib.push(u8::from(idx + 1 == chunks.len()));
        let len = chunk.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let write_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let c = crc32(&out[start..]);
        out.extend_from_slice(&c.to_be_bytes());
    };
    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &zlib);
    write_chunk(&mut png, b"IEND", &[]);
    png
}

// ---------------------------------------------------------------------------
// 1. Procedural Sky Dome: Lazy Lifecycle, Dawn/Noon/Dusk/Night Diurnal Arc,
//    `WorldClock` Starfield Rotation, `cloud_cover` Disc Attenuation, World-Ray
//    Camera Pitch Tracking, Early-Z `Opaque` Occlusion & `SkyDome -> Blend` Order
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m6_sky_dome_diurnal_dawn_noon_dusk_night_cloud_cover_early_z_and_blend_order() {
    let gpu = gpu();
    let vp_size = UVec2::new(320, 180);
    let clear_bg = Color::from_rgba8(18, 24, 36, 255);
    let vp = viewport_for(vp_size, clear_bg);
    let mut renderer = Renderer::new(gpu, None, &vp);

    // --- Part A: Lazy sky pipeline (`false` when absent AND when `SkyDomeSettings3d::disabled()`) ---
    let cam_wide = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 76.0_f32.to_radians(),
            near: 0.1,
            far: 120.0,
        },
        sky_mode: SkyMode3d::SolidColor(clear_bg),
        exposure: 1.0,
        ..Camera3d::default()
    };
    let cam_tf_horiz = transform_looking_at(
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(0.0, 1.6, -10.0),
        Vec3::Y,
    );
    let mut shared_assets = AssetServer::new("");
    {
        let box_h = shared_assets.insert(box_mesh(Vec3::new(0.8, 0.8, 0.8)));
        let unlit_mat = shared_assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(90, 110, 140, 255),
            unlit: true,
            ..StandardMaterial3d::default()
        });
        let mut world = World::new();
        world.spawn((cam_wide.clone(), cam_tf_horiz));
        world.spawn((
            Transform::from_xyz(0.0, 1.5, -5.0),
            Mesh3d::single(box_h, unlit_mat),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);
        let (_, s3d_absent, _, rgba_absent, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(
            !s3d_absent.sky_pipeline_compiled
                && !s3d_absent.sky_drawn
                && s3d_absent.atmosphere_ubo_writes == 0,
            "Sky pipeline & atmosphere UBO writes must remain 0 when SkyDomeSettings3d is absent: {s3d_absent:?}"
        );

        res.insert(SkyDomeSettings3d::disabled());
        let (_, s3d_disabled, _, rgba_disabled, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(
            !s3d_disabled.sky_pipeline_compiled
                && !s3d_disabled.sky_drawn
                && s3d_disabled.atmosphere_ubo_writes == 0,
            "SkyDomeSettings3d::disabled() must not compile sky3d.wgsl, draw sky, or write UBO: {s3d_disabled:?}"
        );
        assert_eq!(
            rgba_disabled, rgba_absent,
            "SkyDomeSettings3d::disabled() must match absent SkyDomeSettings3d bit-for-bit"
        );
        shared_assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part B: Diurnal Dawn (East > West) vs Dusk (West > East) Horizon Glow ---
    {
        let run_low_sun = |renderer: &mut Renderer, sun_yup: Vec3, hour: f64| -> Vec<u8> {
            let mut world = World::new();
            world.spawn((cam_wide.clone(), cam_tf_horiz));
            world.spawn((DirectionalLight {
                direction: world_space::yup_to_xyh(sun_yup.normalize()),
                color: Vec3::new(1.0, 0.62, 0.28),
                intensity: 1.35,
                shadows: false,
            },));
            let mut res = Resources::new();
            res.insert(vp.clone());
            res.insert(AssetServer::new(""));
            res.insert(env_at_hour(hour, 0.0, 0.0));
            res.insert(SkyLight {
                sky: Vec3::new(0.24, 0.38, 0.72),
                ground_bounce: Vec3::new(0.14, 0.10, 0.08),
                intensity: 0.55,
            });
            res.insert(SkyDomeSettings3d::default().with_horizon_glow_strength(0.85));
            let (_, s3d, _, rgba, _) = render_external(renderer, &world, &res, vp_size, true);
            assert!(s3d.sky_pipeline_compiled && s3d.sky_drawn);
            rgba
        };

        // Dawn sun rising in East-Northeast (`+X`, visible on right side of North-facing camera):
        let rgba_dawn = run_low_sun(&mut renderer, Vec3::new(0.76, 0.20, -0.62), 6.2);
        let dawn_west = pixel_at(&rgba_dawn, vp_size.x, 28, 92);
        let dawn_east = pixel_at(&rgba_dawn, vp_size.x, 292, 92);
        assert!(
            luma_linear(dawn_east) > luma_linear(dawn_west) + 0.10
                && dawn_east[0] > dawn_west[0].saturating_add(35),
            "Dawn East sunrise horizon must be warmer & brighter than West: east={dawn_east:?} west={dawn_west:?}"
        );

        // Dusk sun setting in West-Northwest (`-X`, visible on left side of North-facing camera):
        let rgba_dusk = run_low_sun(&mut renderer, Vec3::new(-0.76, 0.18, -0.62), 18.3);
        let dusk_west = pixel_at(&rgba_dusk, vp_size.x, 28, 92);
        let dusk_east = pixel_at(&rgba_dusk, vp_size.x, 292, 92);
        assert!(
            luma_linear(dusk_west) > luma_linear(dusk_east) + 0.10
                && dusk_west[0] > dusk_east[0].saturating_add(35),
            "Dusk West sunset horizon must be warmer & brighter than East: west={dusk_west:?} east={dusk_east:?}"
        );
    }

    // --- Part C: Noon (`zenith > horizon` & exact `0-LSB` star absence) ---
    {
        let cam_up =
            transform_looking_at(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 7.2, -6.0), Vec3::Y);
        let mut world = World::new();
        world.spawn((cam_wide.clone(), cam_up));
        world.spawn((DirectionalLight {
            direction: world_space::yup_to_xyh(Vec3::new(0.10, 0.97, 0.22).normalize()),
            color: Vec3::new(1.0, 0.97, 0.92),
            intensity: 1.45,
            shadows: false,
        },));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(AssetServer::new(""));
        res.insert(env_at_hour(12.0, 0.0, 0.0));
        res.insert(SkyLight {
            sky: Vec3::new(0.28, 0.56, 0.98),
            ground_bounce: Vec3::new(0.06, 0.08, 0.11),
            intensity: 0.90,
        });
        res.insert(SkyDomeSettings3d::default().with_star_intensity(0.0));
        let (_, _, _, rgba_noon_no_stars, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);

        res.insert(SkyDomeSettings3d::default().with_star_intensity(6.0));
        let (_, _, _, rgba_noon_stars_max, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);

        assert_eq!(
            rgba_noon_stars_max, rgba_noon_no_stars,
            "Daylight Noon glare must suppress procedural stars to exact 0-LSB difference"
        );
        let noon_zenith = luma_linear(pixel_at(&rgba_noon_no_stars, vp_size.x, 160, 14));
        let noon_horizon = luma_linear(pixel_at(&rgba_noon_no_stars, vp_size.x, 160, 168));
        assert!(
            noon_zenith > noon_horizon + 0.06,
            "Noon zenith must be brighter than low-bounce horizon (zenith={noon_zenith:.4}, horizon={noon_horizon:.4})"
        );
    }

    // --- Part D: World-Ray Solar Disc Pitch Tracking & `cloud_cover = 1.0` Disc Attenuation ---
    {
        let cam_disc = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 60.0_f32.to_radians(),
                near: 0.1,
                far: 120.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let sun_elev = 20.0_f32.to_radians();
        let sun_yup = Vec3::new(0.0, sun_elev.sin(), -sun_elev.cos()).normalize();
        let eye = Vec3::new(0.0, 1.5, 0.0);
        let tf_level = transform_looking_at(eye, eye + Vec3::new(0.0, 0.0, -10.0), Vec3::Y);
        let tf_pitched_to_sun = transform_looking_at(eye, eye + sun_yup * 10.0, Vec3::Y);

        let p_sun_in_level =
            world_to_pixel(eye + sun_yup * 10.0, &cam_disc, &tf_level, vp_size).unwrap();
        let p_center = (vp_size.x / 2, vp_size.y / 2);

        let render_disc_pose =
            |renderer: &mut Renderer, cam_tf: Transform, cloud_cover: f32| -> Vec<u8> {
                let mut world = World::new();
                world.spawn((cam_disc.clone(), cam_tf));
                world.spawn((DirectionalLight {
                    direction: world_space::yup_to_xyh(sun_yup),
                    color: Vec3::new(1.0, 0.95, 0.86),
                    intensity: 1.60,
                    shadows: false,
                },));
                let mut res = Resources::new();
                res.insert(vp.clone());
                res.insert(AssetServer::new(""));
                res.insert(env_at_hour(10.0, 0.0, cloud_cover));
                res.insert(SkyLight {
                    sky: Vec3::new(0.20, 0.42, 0.85),
                    ground_bounce: Vec3::new(0.08, 0.10, 0.14),
                    intensity: 0.45,
                });
                res.insert(SkyDomeSettings3d::default().with_sun_disc_intensity(4.5));
                render_external(renderer, &world, &res, vp_size, true).3
            };

        let rgba_level = render_disc_pose(&mut renderer, tf_level, 0.0);
        let l_disc_level = luma_linear(pixel_at(
            &rgba_level,
            vp_size.x,
            p_sun_in_level.0,
            p_sun_in_level.1,
        ));
        let l_center_level = luma_linear(pixel_at(&rgba_level, vp_size.x, p_center.0, p_center.1));
        assert!(
            l_disc_level > 0.72 && l_disc_level > l_center_level + 0.35,
            "Solar disc must appear at projected world-ray pixel {:?} (disc={l_disc_level:.4}, center={l_center_level:.4})",
            p_sun_in_level
        );

        // Pitch camera +20 deg directly onto `sun_yup`: solar disc MUST move to viewport center!
        let rgba_pitched_clear = render_disc_pose(&mut renderer, tf_pitched_to_sun, 0.0);
        let l_center_pitched = luma_linear(pixel_at(
            &rgba_pitched_clear,
            vp_size.x,
            p_center.0,
            p_center.1,
        ));
        let l_old_pos_pitched = luma_linear(pixel_at(
            &rgba_pitched_clear,
            vp_size.x,
            p_sun_in_level.0,
            p_sun_in_level.1,
        ));
        assert!(
            l_center_pitched > 0.72 && l_center_pitched > l_old_pos_pitched + 0.35,
            "Pitching camera onto sun ray must move solar disc to center (center={l_center_pitched:.4}, old_uv={l_old_pos_pitched:.4})"
        );

        // Overcast `Environment` `cloud_cover = 1.0` MUST extinguish the direct solar disc!
        let rgba_pitched_overcast = render_disc_pose(&mut renderer, tf_pitched_to_sun, 1.0);
        let l_center_overcast = luma_linear(pixel_at(
            &rgba_pitched_overcast,
            vp_size.x,
            p_center.0,
            p_center.1,
        ));
        assert!(
            l_center_pitched > l_center_overcast + 0.40,
            "Environment cloud_cover=1.0 must strongly dim direct solar disc (clear={l_center_pitched:.4} -> overcast={l_center_overcast:.4})"
        );
    }

    // --- Part E: Night Procedural Starfield + `WorldClock` Rotation + Overcast Star Occlusion ---
    {
        let cam_night_tf =
            transform_looking_at(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 8.5, -6.5), Vec3::Y);
        let render_night =
            |renderer: &mut Renderer, hour: f64, cloud_cover: f32, star_int: f32| -> Vec<u8> {
                let mut world = World::new();
                world.spawn((cam_wide.clone(), cam_night_tf));
                let mut res = Resources::new();
                res.insert(vp.clone());
                res.insert(AssetServer::new(""));
                res.insert(env_at_hour(hour, 0.0, cloud_cover));
                res.insert(SkyLight {
                    sky: Vec3::new(0.015, 0.024, 0.052),
                    ground_bounce: Vec3::new(0.005, 0.007, 0.014),
                    intensity: 0.30,
                });
                res.insert(SkyDomeSettings3d::default().with_star_intensity(star_int));
                render_external(renderer, &world, &res, vp_size, true).3
            };

        let night_0h_nostars = render_night(&mut renderer, 0.0, 0.0, 0.0);
        let night_0h_stars = render_night(&mut renderer, 0.0, 0.0, 2.4);
        let night_3h_stars = render_night(&mut renderer, 3.0, 0.0, 2.4);
        let night_0h_overcast_nostars = render_night(&mut renderer, 0.0, 1.0, 0.0);
        let night_0h_overcast_stars = render_night(&mut renderer, 0.0, 1.0, 2.4);

        let mut star_px_count = 0usize;
        let mut rotated_diff_px = 0usize;
        for y in 0..vp_size.y {
            for x in 0..vp_size.x {
                let l_base = luma_linear(pixel_at(&night_0h_nostars, vp_size.x, x, y));
                let l_s0 = luma_linear(pixel_at(&night_0h_stars, vp_size.x, x, y));
                let l_s3 = luma_linear(pixel_at(&night_3h_stars, vp_size.x, x, y));
                if l_s0 > l_base + 0.035 {
                    star_px_count += 1;
                }
                if (l_s0 - l_s3).abs() > 0.035 {
                    rotated_diff_px += 1;
                }
            }
        }
        let total_px = (vp_size.x * vp_size.y) as usize;
        assert!(
            star_px_count >= 16 && star_px_count < total_px / 6,
            "Night sky must contain sparse crisp procedural stars (got {star_px_count}/{total_px} bright star pixels)"
        );
        assert!(
            rotated_diff_px >= 16,
            "Advancing Environment WorldClock 00:00 -> 03:00 must rotate night starfield (changed_star_px={rotated_diff_px})"
        );
        assert_eq!(
            night_0h_overcast_stars, night_0h_overcast_nostars,
            "Environment cloud_cover=1.0 must completely occlude night starfield (0-LSB difference)"
        );
    }

    // --- Part F: Early-Z `Opaque` Occlusion & `Opaque -> SkyDome -> AlphaMode3d::Blend` Order ---
    {
        let pillar_mesh = shared_assets.insert(box_mesh(Vec3::new(1.3, 2.2, 0.4)));
        let glass_mesh = shared_assets.insert(box_mesh(Vec3::new(1.3, 2.2, 0.08)));
        let black_opaque_mat = shared_assets.insert(StandardMaterial3d {
            base_color: Color::BLACK,
            unlit: true,
            alpha_mode: AlphaMode3d::Opaque,
            ..StandardMaterial3d::default()
        });
        let amber_blend_mat = shared_assets.insert(StandardMaterial3d {
            base_color: Color::rgba(1.0, 0.32, 0.0, 0.50),
            unlit: true,
            alpha_mode: AlphaMode3d::Blend,
            ..StandardMaterial3d::default()
        });

        let cam_order = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 55.0_f32.to_radians(),
                near: 0.1,
                far: 100.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let cam_order_tf =
            transform_looking_at(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 1.5, -5.0), Vec3::Y);

        let mut world = World::new();
        world.spawn((cam_order.clone(), cam_order_tf));
        // Left: opaque black pillar (`z = -4.2`) — must completely occlude sky (`[0, 0, 0, 255]`)!
        world.spawn((
            Transform::from_xyz(-1.55, 1.5, -4.2),
            Mesh3d::single(pillar_mesh, black_opaque_mat),
        ));
        // Right: translucent `AlphaMode3d::Blend` amber glass (`z = -4.2`) — must blend OVER sky!
        world.spawn((
            Transform::from_xyz(1.55, 1.5, -4.2),
            Mesh3d::single(glass_mesh, amber_blend_mat),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);
        res.insert(SkyLight {
            sky: Vec3::new(0.10, 0.42, 0.98),
            ground_bounce: Vec3::new(0.08, 0.30, 0.72),
            intensity: 0.95,
        });
        res.insert(SkyDomeSettings3d::default().with_star_intensity(0.0));

        let (_, s3d, _, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(s3d.sky_drawn);

        let p_opaque = world_to_pixel(
            Vec3::new(-1.55, 1.5, -4.0),
            &cam_order,
            &cam_order_tf,
            vp_size,
        )
        .unwrap();
        let p_bare_sky = world_to_pixel(
            Vec3::new(0.0, 1.5, -4.2),
            &cam_order,
            &cam_order_tf,
            vp_size,
        )
        .unwrap();
        let p_glass = world_to_pixel(
            Vec3::new(1.55, 1.5, -4.16),
            &cam_order,
            &cam_order_tf,
            vp_size,
        )
        .unwrap();

        let px_opaque = pixel_at(&rgba, vp_size.x, p_opaque.0, p_opaque.1);
        let px_sky = pixel_at(&rgba, vp_size.x, p_bare_sky.0, p_bare_sky.1);
        let px_glass = pixel_at(&rgba, vp_size.x, p_glass.0, p_glass.1);

        assert_eq!(
            px_opaque,
            [0, 0, 0, 255],
            "Opaque foreground geometry must early-Z occlude z_ndc=1.0 sky dome (got {px_opaque:?})"
        );
        assert!(
            px_sky[2] >= 175 && px_sky[0] <= 120,
            "Bare sky probe must be bright azure blue: {px_sky:?}"
        );
        assert!(
            px_glass[0] >= px_sky[0].saturating_add(65)
                && px_glass[2] >= 80
                && px_glass[2].saturating_add(30) <= px_sky[2],
            "AlphaMode3d::Blend amber glass must composite OVER blue SkyDome (Opaque -> SkyDome -> Blend): glass={px_glass:?}, sky={px_sky:?}"
        );

        // Enabled -> disabled transition writes zeroed UBO once (`1`), then `0` on steady-state disabled!
        res.insert(SkyDomeSettings3d::disabled());
        let (_, s3d_trans_off, _, _, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(
            !s3d_trans_off.sky_drawn && s3d_trans_off.atmosphere_ubo_writes == 1,
            "Enabled -> disabled sky transition must perform 1 zeroing atmosphere UBO write: {s3d_trans_off:?}"
        );
        let (_, s3d_steady_off, _, _, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(
            !s3d_steady_off.sky_drawn && s3d_steady_off.atmosphere_ubo_writes == 0,
            "Steady-state disabled sky must perform 0 atmosphere UBO writes: {s3d_steady_off:?}"
        );

        // --- Part G: `1920x1080` Early-Z `sky3d.wgsl` Pass Cost Check (`#2186` Check 2) ---
        // Benchmark isolated `sky3d.wgsl` early-Z cost (`with_sky_ms - base_no_sky_ms` across
        // paired `1920x1080` frames with `LookQuality::Off` and zero texture readback stalls)
        // when an opaque foreground ground/wall occludes ~65% of pixels (`CompareFunction::LessEqual`).
        res.insert(ViewportConfig {
            internal_size: UVec2::new(1920, 1080),
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            clear_color: Color::BLACK,
            ..ViewportConfig::default()
        });
        res.insert(LookSettings {
            quality: LookQuality::Off,
            ..LookSettings::default()
        });
        let mut bench_assets = res.remove::<AssetServer>().unwrap();
        let occluder_h = bench_assets.insert(box_mesh(Vec3::new(16.0, 5.2, 0.5)));
        let occluder_mat = bench_assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(32, 36, 44, 255),
            unlit: true,
            ..StandardMaterial3d::default()
        });
        res.insert(bench_assets);
        let mut bench_world = World::new();
        bench_world.spawn((cam_order.clone(), cam_order_tf));
        bench_world.spawn((
            Transform::from_xyz(0.0, 0.1, -4.2),
            Mesh3d::single(occluder_h, occluder_mat),
        ));

        res.insert(SkyDomeSettings3d::disabled());
        let mut bench_rw_no_sky = Resources::new();
        extract_look(&bench_world, &res, &mut bench_rw_no_sky);
        extract_lighting(&bench_world, &res, &mut bench_rw_no_sky);
        extract_sprites(&bench_world, &res, &mut bench_rw_no_sky);
        extract_view_zoom(&bench_world, &res, &mut bench_rw_no_sky);
        extract_mesh3d(&bench_world, &res, &mut bench_rw_no_sky);

        res.insert(SkyDomeSettings3d::default());
        let mut bench_rw_with_sky = Resources::new();
        extract_look(&bench_world, &res, &mut bench_rw_with_sky);
        extract_lighting(&bench_world, &res, &mut bench_rw_with_sky);
        extract_sprites(&bench_world, &res, &mut bench_rw_with_sky);
        extract_view_zoom(&bench_world, &res, &mut bench_rw_with_sky);
        extract_mesh3d(&bench_world, &res, &mut bench_rw_with_sky);

        let bench_sz = UVec2::new(1920, 1080);
        let bench_tex = renderer
            .gpu()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gpu_3d_m6_1080p_sky_bench"),
                size: wgpu::Extent3d {
                    width: bench_sz.x,
                    height: bench_sz.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OUT_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
        let bench_target = RenderTarget::External(ExternalTarget {
            view: bench_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            size: bench_sz,
            format: OUT_FORMAT,
        });
        for _ in 0..3 {
            renderer.render_frame(&bench_rw_no_sky, &res, &bench_target);
            renderer.render_frame(&bench_rw_with_sky, &res, &bench_target);
        }
        let _ = renderer
            .gpu()
            .device
            .poll(wgpu::PollType::wait_indefinitely());
        let iters = 16u32;
        let mut total_no_sky_ns = 0u128;
        let mut total_with_sky_ns = 0u128;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            renderer.render_frame(&bench_rw_no_sky, &res, &bench_target);
            let _ = renderer
                .gpu()
                .device
                .poll(wgpu::PollType::wait_indefinitely());
            total_no_sky_ns += t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            renderer.render_frame(&bench_rw_with_sky, &res, &bench_target);
            let _ = renderer
                .gpu()
                .device
                .poll(wgpu::PollType::wait_indefinitely());
            total_with_sky_ns += t1.elapsed().as_nanos();
        }
        let base_no_sky_ms = (total_no_sky_ns as f64 / 1_000_000.0) / f64::from(iters);
        let full_frame_ms = (total_with_sky_ns as f64 / 1_000_000.0) / f64::from(iters);
        let sky_dome_ms = (full_frame_ms - base_no_sky_ms).max(0.0);
        println!(
            "[gpu_3d_m6] sky_dome_1080p_early_z_cost backend={:?} sky_ms={:.3} (full_frame_ms={:.3}, base_no_sky_ms={:.3})",
            renderer.gpu().backend(),
            sky_dome_ms,
            full_frame_ms,
            base_no_sky_ms
        );
        // The 4.0 ms budget is a hardware claim. A software rasterizer (Mesa llvmpipe, lavapipe)
        // runs this whole frame at the speed of the machine it shares: hosted CI's base frame is
        // about 29 ms against about 4.5 ms on Homebase, and its sky pass about 4.1 ms against 0.5,
        // so there the budget measured the runner. On a CPU adapter the pass must instead stay
        // under SOFTWARE_SKY_SHARE of the base frame: about 0.10 to 0.14 with the occluder, and
        // about 0.69 with the occluder moved behind the camera (measured on lavapipe), so losing
        // the occlusion still fails.
        const SOFTWARE_SKY_SHARE: f64 = 0.3;
        let device_type = renderer.gpu().adapter.get_info().device_type;
        if device_type == wgpu::DeviceType::Cpu {
            assert!(
                sky_dome_ms < SOFTWARE_SKY_SHARE * base_no_sky_ms,
                "1920x1080 early-Z sky3d.wgsl pass cost more than {SOFTWARE_SKY_SHARE} of the base frame on software {:?}: sky_ms={sky_dome_ms:.3} (full={full_frame_ms:.3}, base={base_no_sky_ms:.3})",
                renderer.gpu().backend()
            );
        } else {
            assert!(
                sky_dome_ms < 4.0,
                "1920x1080 early-Z sky3d.wgsl pass exceeded 4.0 ms budget on {:?}: sky_ms={sky_dome_ms:.3} (full={full_frame_ms:.3}, base={base_no_sky_ms:.3})",
                renderer.gpu().backend()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Singularity-Free Analytical 3D Exponential Height Fog: `0-LSB` Off-Pins,
//    `Environment::weather().fog_density`, Altitude Decay (`k_h`), `<= 2` LSB
//    CPU Integral Parity Across `unlit`/`StylizedBanded`/`Pbr` (Killing Both
//    `sigma(C.y)` & `sigma(P.y)` Approximations), Mie Sun Lobe, Hostile Sweep,
//    & Zero 2D `PostFog` Screen-Plane Bleed
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m6_exponential_height_fog_integral_cpu_parity_weather_coupling_hostile_and_zero_2d_post_fog()
{
    let gpu = gpu();
    let vp_size = UVec2::new(320, 180);
    let vp = viewport_for(vp_size, Color::BLACK);
    let mut renderer = Renderer::new(gpu, None, &vp);

    let mut shared_assets = AssetServer::new("");

    // --- Part A: `disabled()` and `WeatherState::CLEAR` (`fog_density = 0.0`) `0-LSB` identity vs absent ---
    {
        let sphere_h = shared_assets.insert(uv_sphere(0.55, 18, 12));
        let mat_pbr = shared_assets.insert(StandardMaterial3d::pbr(
            Color::from_rgba8(190, 155, 115, 255),
            0.45,
        ));
        let mat_sty = shared_assets.insert(StandardMaterial3d::stylized_banded(
            Color::from_rgba8(120, 185, 215, 255),
            3,
            0.25,
            0.20,
        ));
        let mat_unlit = shared_assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(220, 95, 80, 255),
            unlit: true,
            ..StandardMaterial3d::default()
        });

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 50.0_f32.to_radians(),
                near: 0.1,
                far: 100.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let cam_tf =
            transform_looking_at(Vec3::new(0.0, 1.2, 4.5), Vec3::new(0.0, 0.6, -4.0), Vec3::Y);

        let mut world = World::new();
        world.spawn((cam, cam_tf));
        world.spawn((DirectionalLight {
            direction: world_space::yup_to_xyh(Vec3::new(0.45, 0.78, 0.43).normalize()),
            color: Vec3::ONE,
            intensity: 1.2,
            shadows: false,
        },));
        world.spawn((
            Transform::from_xyz(-1.4, 0.6, -2.5),
            Mesh3d::single(sphere_h.clone(), mat_pbr),
        ));
        world.spawn((
            Transform::from_xyz(0.0, 0.6, -3.5),
            Mesh3d::single(sphere_h.clone(), mat_sty),
        ));
        world.spawn((
            Transform::from_xyz(1.4, 0.6, -4.5),
            Mesh3d::single(sphere_h, mat_unlit),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);
        res.insert(SkyLight {
            sky: Vec3::new(0.25, 0.45, 0.80),
            ground_bounce: Vec3::new(0.10, 0.09, 0.08),
            intensity: 0.5,
        });

        let (_, s3d_absent, _, rgba_absent, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_absent.active_fog_density, 0.0);
        assert_eq!(s3d_absent.atmosphere_ubo_writes, 0);

        res.insert(env_at_hour(9.0, 0.92, 0.0));
        res.insert(HeightFogSettings3d::disabled());
        let (_, s3d_disabled, _, rgba_disabled, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_disabled.active_fog_density, 0.0);
        assert_eq!(s3d_disabled.atmosphere_ubo_writes, 0);
        assert_eq!(
            rgba_disabled, rgba_absent,
            "HeightFogSettings3d::disabled() must match absent fog bit-for-bit even when Environment fog_density=0.92"
        );

        res.insert(env_at_hour(9.0, 0.0, 0.0));
        res.insert(HeightFogSettings3d::default().with_max_extinction(0.25));
        let (_, s3d_clear, _, rgba_clear, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_clear.active_fog_density, 0.0);
        assert_eq!(s3d_clear.atmosphere_ubo_writes, 0);
        assert_eq!(
            rgba_clear, rgba_absent,
            "WeatherState::CLEAR (fog_density=0.0) must produce exact 0-LSB identity vs absent fog"
        );
        shared_assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part B: `Environment::weather().fog_density` Coupling, `start_distance_m` Buffer,
    //             and Monotonic Distance (`near < mid < far`) ---
    {
        let plate_h = shared_assets.insert(box_mesh(Vec3::new(1.1, 1.1, 0.1)));
        let black_unlit = shared_assets.insert(StandardMaterial3d {
            base_color: Color::BLACK,
            unlit: true,
            ..StandardMaterial3d::default()
        });

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 55.0_f32.to_radians(),
                near: 0.1,
                far: 120.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let cam_tf = transform_looking_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -20.0), Vec3::Y);

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        // Four non-overlapping black unlit targets at increasing distances:
        // - `p_guard` at `(-0.85, 0.65, -2.2)` -> `dist = sqrt(0.7225 + 0.4225 + 4.84) = 2.446 m < start_distance_m = 3.0 m`
        // - `p_near`  at `(-1.90, -0.50, -7.0)`
        // - `p_mid`   at `( 0.00, -0.50, -14.0)`
        // - `p_far`   at `( 3.40, -0.50, -24.0)`
        let pos_guard = Vec3::new(-0.85, 0.65, -2.2);
        let pos_near = Vec3::new(-1.90, -0.50, -7.0);
        let pos_mid = Vec3::new(0.0, -0.50, -14.0);
        let pos_far = Vec3::new(3.40, -0.50, -24.0);
        for p in [pos_guard, pos_near, pos_mid, pos_far] {
            world.spawn((
                Transform::from_xyz(p.x, p.y, p.z),
                Mesh3d::single(plate_h.clone(), black_unlit.clone()),
            ));
        }

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);
        res.insert(
            HeightFogSettings3d::default()
                .with_max_extinction(0.09)
                .with_base_height_m(0.0)
                .with_height_falloff_per_m(0.20)
                .with_start_distance_m(3.0)
                .with_max_opacity(0.96)
                .with_inscatter_tint(Color::WHITE)
                .with_inscatter_sky_scale(0.0)
                .with_inscatter_ambient_floor(0.70)
                .with_sun_inscatter(0.0, 8.0),
        );

        res.insert(env_at_hour(8.0, 0.35, 0.0));
        let (_, s3d_35, _, rgba_35, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!((s3d_35.active_fog_density - 0.35).abs() < 1e-6);
        assert_eq!(s3d_35.atmosphere_ubo_writes, 1);

        res.insert(env_at_hour(8.0, 0.85, 0.0));
        let (_, s3d_85, _, rgba_85, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!((s3d_85.active_fog_density - 0.85).abs() < 1e-6);
        assert_eq!(s3d_85.atmosphere_ubo_writes, 1);

        let px_guard = world_to_pixel(
            pos_guard + Vec3::new(0.0, 0.0, 0.05),
            &cam,
            &cam_tf,
            vp_size,
        )
        .unwrap();
        let px_near =
            world_to_pixel(pos_near + Vec3::new(0.0, 0.0, 0.05), &cam, &cam_tf, vp_size).unwrap();
        let px_mid =
            world_to_pixel(pos_mid + Vec3::new(0.0, 0.0, 0.05), &cam, &cam_tf, vp_size).unwrap();
        let px_far =
            world_to_pixel(pos_far + Vec3::new(0.0, 0.0, 0.05), &cam, &cam_tf, vp_size).unwrap();

        assert_eq!(
            pixel_at(&rgba_85, vp_size.x, px_guard.0, px_guard.1),
            [0, 0, 0, 255],
            "Target closer than start_distance_m=3.0m must receive exact zero height fog"
        );
        let l_near_35 = luma_linear(pixel_at(&rgba_35, vp_size.x, px_near.0, px_near.1));
        let l_mid_35 = luma_linear(pixel_at(&rgba_35, vp_size.x, px_mid.0, px_mid.1));
        let l_far_35 = luma_linear(pixel_at(&rgba_35, vp_size.x, px_far.0, px_far.1));
        let l_mid_85 = luma_linear(pixel_at(&rgba_85, vp_size.x, px_mid.0, px_mid.1));
        assert!(
            l_near_35 > 0.04 && l_mid_35 > l_near_35 + 0.06 && l_far_35 > l_mid_35 + 0.06,
            "Height fog must increase monotonically with distance (near={l_near_35:.4}, mid={l_mid_35:.4}, far={l_far_35:.4})"
        );
        assert!(
            l_mid_85 > l_mid_35 + 0.14,
            "Increasing Environment::weather().fog_density 0.35 -> 0.85 must thicken height fog (0.35={l_mid_35:.4} -> 0.85={l_mid_85:.4})"
        );

        // `#2186` Point 1: `color_override: Option<Color>` (`None` follows `SkyLight`, `Some(c)`
        // overrides `SkyLight`-derived base inscattering colour):
        res.insert(SkyLight {
            sky: Vec3::new(0.05, 0.85, 0.95),
            ground_bounce: Vec3::new(0.05, 0.70, 0.90),
            intensity: 1.0,
        });
        res.insert(
            HeightFogSettings3d::default()
                .with_max_extinction(0.18)
                .with_start_distance_m(1.0)
                .with_height_falloff_per_m(0.0)
                .with_max_opacity(0.95)
                .with_sun_inscatter(0.0, 8.0)
                .with_color_override(None),
        );
        let (_, _, _, rgba_from_sky, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let px_from_sky = pixel_at(&rgba_from_sky, vp_size.x, px_far.0, px_far.1);
        assert!(
            px_from_sky[2] > px_from_sky[0].saturating_add(80),
            "color_override=None must derive cyan-blue fog colour from SkyLight: {px_from_sky:?}"
        );

        res.insert(
            HeightFogSettings3d::default()
                .with_max_extinction(0.18)
                .with_start_distance_m(1.0)
                .with_height_falloff_per_m(0.0)
                .with_max_opacity(0.95)
                .with_sun_inscatter(0.0, 8.0)
                .with_color_override(Some(Color::from_rgba8(240, 60, 175, 255))),
        );
        let (_, _, _, rgba_from_ov, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let px_from_ov = pixel_at(&rgba_from_ov, vp_size.x, px_far.0, px_far.1);
        assert!(
            px_from_ov[0] > px_from_ov[1].saturating_add(110)
                && px_from_ov[0] > px_from_sky[0].saturating_add(110),
            "color_override=Some(...) must override SkyLight-derived fog colour: sky={px_from_sky:?} -> ov={px_from_ov:?}"
        );

        shared_assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part C: Same-Distance (`d = 18.0 m`) Valley (`y = -2 m`) vs Peak (`y = +10 m`) Altitude
    //             Decay Pin (Kills Flat `k_h = 0` Distance-Only Fog!) ---
    {
        let target_h = shared_assets.insert(uv_sphere(1.1, 16, 12));
        let black_unlit = shared_assets.insert(StandardMaterial3d {
            base_color: Color::BLACK,
            unlit: true,
            ..StandardMaterial3d::default()
        });

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 66.0_f32.to_radians(),
                near: 0.1,
                far: 120.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let eye = Vec3::new(0.0, 4.0, 0.0);
        let cam_tf = transform_looking_at(eye, Vec3::new(0.0, 4.0, -18.0), Vec3::Y);

        // Both sphere front-surface centers sit at exact Euclidean distance `d = 18.0 m` from `eye = (0, 4, 0)`:
        // `dy = +-6.0 m`, `dz = -sqrt(18^2 - 6^2) = -sqrt(288) = -16.970562 m`!
        let dz = -(288.0_f32.sqrt());
        let front_valley = Vec3::new(0.0, -2.0, dz);
        let front_peak = Vec3::new(0.0, 10.0, dz);
        let ray_valley = (front_valley - eye).normalize();
        let ray_peak = (front_peak - eye).normalize();

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        // Offset sphere centers by `+1.1 * ray` so the front surface facing `eye` lies at `d = 18.0 m`:
        let center_valley = front_valley + ray_valley * 1.1;
        let center_peak = front_peak + ray_peak * 1.1;
        world.spawn((
            Transform::from_xyz(center_valley.x, center_valley.y, center_valley.z),
            Mesh3d::single(target_h.clone(), black_unlit.clone()),
        ));
        world.spawn((
            Transform::from_xyz(center_peak.x, center_peak.y, center_peak.z),
            Mesh3d::single(target_h, black_unlit),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);
        res.insert(env_at_hour(7.5, 1.0, 0.0));
        res.insert(
            HeightFogSettings3d::default()
                .with_max_extinction(0.08)
                .with_base_height_m(0.0)
                .with_height_falloff_per_m(0.25)
                .with_start_distance_m(0.0)
                .with_max_opacity(1.0)
                .with_inscatter_tint(Color::WHITE)
                .with_inscatter_sky_scale(0.0)
                .with_inscatter_ambient_floor(0.65)
                .with_sun_inscatter(0.0, 8.0),
        );

        let (_, _, _, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
        let p_valley = world_to_pixel(front_valley, &cam, &cam_tf, vp_size).unwrap();
        let p_peak = world_to_pixel(front_peak, &cam, &cam_tf, vp_size).unwrap();
        let l_valley = luma_linear(pixel_at(&rgba, vp_size.x, p_valley.0, p_valley.1));
        let l_peak = luma_linear(pixel_at(&rgba, vp_size.x, p_peak.0, p_peak.1));
        assert!(
            l_valley > l_peak + 0.22,
            "At equal 18.0m distance, y=-2m valley target must accumulate far denser height fog than y=+10m peak (valley={l_valley:.4}, peak={l_peak:.4})"
        );
        shared_assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part D: Exact `<= 2` sRGB LSB GPU <-> CPU Integral Parity Across Slanted High-Camera
    //             (`C_y = 12 -> P_y = 0`), Horizontal Taylor (`D.y == 0`), AND Steep `C_y = +950 m`
    //             Across `unlit`, `StylizedBanded`, AND `Pbr` (Kills BOTH `sigma(C.y)` & `sigma(P.y)`!) ---
    {
        let fog_cfg = HeightFogSettings3d::default()
            .with_max_extinction(0.08)
            .with_base_height_m(2.0)
            .with_height_falloff_per_m(0.25)
            .with_start_distance_m(0.0)
            .with_max_opacity(1.0)
            .with_inscatter_tint(Color::from_rgba8(205, 225, 250, 255))
            .with_inscatter_sky_scale(0.0)
            .with_inscatter_ambient_floor(0.62)
            .with_sun_inscatter(0.0, 8.0);

        let ray_cases = [
            // 1. Slanted high-camera into valley (`d = 20 m`): `sigma(C.y)` gives ~8% fog while
            //    `sigma(P.y)` gives ~93% fog and exact line integral gives ~52% fog!
            (
                "slanted_high_cam_12m_to_0m",
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, -16.0),
                120.0f32,
            ),
            // 2. Pure horizontal ray (`D.y == 0`, `|u| == 0 <= 1e-3` Taylor branch, `d = 20 m`):
            (
                "horizontal_taylor_branch_0m",
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, -20.0),
                120.0f32,
            ),
            // 3. Steep high-altitude downward ray (`C_y = +950 m -> P_y = 0 m`, `a0 = +237` where
            //    naive `exp(-a0)` underflows to 0.0 in f32 while `a_min = -0.5` stays exact!):
            (
                "steep_altitude_950m_to_0m",
                Vec3::new(0.0, 950.0, 0.0),
                Vec3::new(0.0, 0.0, -50.0),
                2_000.0f32,
            ),
        ];

        for (case_label, eye, frag_pos, far_plane) in ray_cases {
            let ray_dir = (frag_pos - eye).normalize();
            let probe_cam = Camera3d {
                projection: Projection3d::Perspective {
                    fov_y_radians: 30.0_f32.to_radians(),
                    near: 0.5,
                    far: far_plane,
                },
                sky_mode: SkyMode3d::SolidColor(Color::BLACK),
                exposure: 1.0,
                ..Camera3d::default()
            };
            let probe_cam_tf = transform_looking_at(eye, frag_pos, Vec3::Y);
            let px_center = Vec2::new((vp_size.x / 2) as f32 + 0.5, (vp_size.y / 2) as f32 + 0.5);
            let px_ray = probe_cam.screen_to_ray(
                &probe_cam_tf,
                px_center,
                Vec2::new(vp_size.x as f32, vp_size.y as f32),
            );
            let hit_t = px_ray
                .intersect_plane(frag_pos, -ray_dir)
                .expect("center pixel ray must hit slab front plane");
            let exact_frag_pos = px_ray.point_at(hit_t);

            let cpu_sample = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
                camera_pos_yup: eye,
                fragment_pos_yup: exact_frag_pos,
                settings: fog_cfg,
                env_fog_density: Some(1.0),
                sky_zenith_linear: Vec3::ZERO,
                sky_ground_bounce_linear: Vec3::ZERO,
                sky_intensity: 0.0,
                primary_sun_dir_yup: None,
                primary_sun_color_linear: Vec3::ZERO,
            });
            let expected_lin = cpu_sample.apply_exposed_linear(Vec3::ZERO, 1.0);
            let expected_unlit_or_sty_srgb = linear_rgb_to_srgb8(expected_lin);
            let expected_pbr_srgb = linear_rgb_to_srgb8(tonemap_pbr_neutral_cpu(expected_lin));

            for (model_idx, model_label) in [
                (0usize, "unlit"),
                (1usize, "stylized_banded"),
                (2usize, "pbr"),
            ] {
                // Wide slab oriented perpendicular to `ray_dir` so center pixel hits `exact_frag_pos`!
                let slab_h = shared_assets.insert(box_mesh(Vec3::new(40.0, 40.0, 0.04)));
                let mat = match model_idx {
                    0 => shared_assets.insert(StandardMaterial3d {
                        base_color: Color::BLACK,
                        unlit: true,
                        ..StandardMaterial3d::default()
                    }),
                    1 => shared_assets.insert(StandardMaterial3d::stylized_banded(
                        Color::BLACK,
                        3,
                        0.2,
                        0.0,
                    )),
                    _ => shared_assets.insert(StandardMaterial3d::pbr(Color::BLACK, 1.0)),
                };

                let cam = probe_cam.clone();
                let cam_tf = probe_cam_tf;
                let slab_rot = Quat::from_rotation_arc(Vec3::Z, -ray_dir);

                let mut world = World::new();
                world.spawn((cam, cam_tf));
                world.spawn((
                    Transform {
                        position: frag_pos + ray_dir * 0.02,
                        rotation: slab_rot,
                        scale: Vec3::ONE,
                    },
                    Mesh3d::single(slab_h, mat),
                ));

                let mut res = Resources::new();
                res.insert(vp.clone());
                res.insert(shared_assets);
                res.insert(LookSettings {
                    quality: LookQuality::Off,
                    ..LookSettings::default()
                });
                res.insert(env_at_hour(6.0, 1.0, 0.0));
                res.insert(SkyLight {
                    sky: Vec3::ZERO,
                    ground_bounce: Vec3::ZERO,
                    intensity: 0.0,
                });
                res.insert(fog_cfg);

                let (_, _, _, rgba, _) =
                    render_external(&mut renderer, &world, &res, vp_size, true);
                shared_assets = res.remove::<AssetServer>().unwrap();
                let gpu_px = pixel_at(&rgba, vp_size.x, vp_size.x / 2, vp_size.y / 2);
                let exp_px = if model_idx == 2 {
                    expected_pbr_srgb
                } else {
                    expected_unlit_or_sty_srgb
                };
                let diff = max_channel_abs_diff(gpu_px, exp_px);
                assert!(
                    diff <= 2,
                    "GPU vs CPU height-fog integral mismatch > 2 sRGB LSB on {case_label} ({model_label}): gpu={gpu_px:?}, cpu_expected={exp_px:?} (diff={diff}, f_fog={:.5})",
                    cpu_sample.fog_factor
                );
            }
        }
    }

    // --- Part E: Mie Forward-Sun vs Anti-Sun Directional Inscattering Asymmetry ---
    {
        let sun_yup = Vec3::new(0.0, 0.14, -0.99015).normalize();
        let sun_col = Vec3::new(1.0, 0.82, 0.48);
        let sun_int = 2.0f32;
        let fog_mie = HeightFogSettings3d::default()
            .with_max_extinction(0.07)
            .with_base_height_m(0.0)
            .with_height_falloff_per_m(0.10)
            .with_start_distance_m(1.0)
            .with_max_opacity(0.95)
            .with_inscatter_tint(Color::WHITE)
            .with_inscatter_sky_scale(0.0)
            .with_inscatter_ambient_floor(0.16)
            .with_sun_inscatter(0.45, 6.0);

        let mut render_dir = |renderer: &mut Renderer, look_target: Vec3| -> [u8; 4] {
            let wall_h = shared_assets.insert(box_mesh(Vec3::new(10.0, 10.0, 0.1)));
            let black_unlit = shared_assets.insert(StandardMaterial3d {
                base_color: Color::BLACK,
                unlit: true,
                ..StandardMaterial3d::default()
            });
            let cam = Camera3d {
                projection: Projection3d::Perspective {
                    fov_y_radians: 45.0_f32.to_radians(),
                    near: 0.1,
                    far: 80.0,
                },
                sky_mode: SkyMode3d::SolidColor(Color::BLACK),
                exposure: 1.0,
                ..Camera3d::default()
            };
            let cam_tf = transform_looking_at(Vec3::ZERO, look_target, Vec3::Y);
            let mut world = World::new();
            world.spawn((cam, cam_tf));
            world.spawn((DirectionalLight {
                direction: world_space::yup_to_xyh(sun_yup),
                color: sun_col,
                intensity: sun_int,
                shadows: false,
            },));
            world.spawn((
                Transform::from_xyz(look_target.x, look_target.y, look_target.z),
                Mesh3d::single(wall_h, black_unlit),
            ));

            let mut res = Resources::new();
            res.insert(vp.clone());
            res.insert(std::mem::replace(&mut shared_assets, AssetServer::new("")));
            res.insert(env_at_hour(7.0, 1.0, 0.0));
            res.insert(SkyLight {
                sky: Vec3::ZERO,
                ground_bounce: Vec3::ZERO,
                intensity: 0.0,
            });
            res.insert(fog_mie);
            let (_, _, _, rgba, _) = render_external(renderer, &world, &res, vp_size, true);
            shared_assets = res.remove::<AssetServer>().unwrap();
            pixel_at(&rgba, vp_size.x, vp_size.x / 2, vp_size.y / 2)
        };

        let px_toward_sun = render_dir(&mut renderer, Vec3::new(0.0, 0.0, -18.0));
        let px_away_sun = render_dir(&mut renderer, Vec3::new(0.0, 0.0, 18.0));
        assert!(
            luma_linear(px_toward_sun) > luma_linear(px_away_sun) + 0.12
                && px_toward_sun[0] > px_away_sun[0].saturating_add(40),
            "Looking toward primary sun must boost warm Mie fog inscattering (toward={px_toward_sun:?}, away={px_away_sun:?})"
        );
    }

    // --- Part F: Hostile `NaN`/`±Inf` Sweep (`0` `wgpu` Errors) + Explicit `0` 2D `PostFog` Bleed ---
    {
        let uncaptured = Arc::new(AtomicUsize::new(0));
        let err_ctr = Arc::clone(&uncaptured);
        renderer
            .gpu()
            .device
            .on_uncaptured_error(Arc::new(move |err| {
                eprintln!("[gpu_3d_m6] UNEXPECTED wgpu error during hostile/PostFog pin: {err}");
                err_ctr.fetch_add(1, Ordering::SeqCst);
            }));

        let wall_h = shared_assets.insert(box_mesh(Vec3::new(14.0, 14.0, 0.2)));
        let black_unlit = shared_assets.insert(StandardMaterial3d {
            base_color: Color::BLACK,
            unlit: true,
            ..StandardMaterial3d::default()
        });
        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 50.0_f32.to_radians(),
                near: 0.1,
                far: 80.0,
            },
            sky_mode: SkyMode3d::SolidColor(Color::BLACK),
            exposure: 1.0,
            ..Camera3d::default()
        };
        let cam_tf = transform_looking_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0), Vec3::Y);
        let mut world = World::new();
        world.spawn((cam, cam_tf));
        world.spawn((
            Transform::from_xyz(0.0, 0.0, -5.0),
            Mesh3d::single(wall_h, black_unlit),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(shared_assets);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -500.0] {
            res.insert(env_at_hour(12.0, bad, bad));
            res.insert(SkyDomeSettings3d {
                enabled: true,
                horizon_blend_power: bad,
                horizon_glow_strength: bad,
                sun_disc_cos_inner: bad,
                sun_disc_cos_outer: bad,
                sun_disc_intensity: bad,
                star_intensity: bad,
                cloud_desaturation: bad,
                horizon_fog_blend: bad,
            });
            res.insert(HeightFogSettings3d {
                enabled: true,
                max_extinction: bad,
                base_height_m: bad,
                height_falloff_per_m: bad,
                start_distance_m: bad,
                max_opacity: bad,
                color_override: Some(Color::rgba(bad, bad, bad, bad)),
                inscatter_tint: Color::rgba(bad, bad, bad, bad),
                inscatter_sky_scale: bad,
                inscatter_ambient_floor: bad,
                inscatter_sun_strength: bad,
                inscatter_sun_power: bad,
            });
            let (_, s3d_bad, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
            assert!(s3d_bad.active_fog_density.is_finite());
        }

        // Now disable 3D sky & 3D height fog while turning 2D `LookSettings.fog` (`PostResolve`)
        // to garish 90% neon magenta: Route A2 MUST force 2D `PostFog` to `FOG_OFF`!
        res.insert(env_at_hour(12.0, 0.0, 0.0));
        res.insert(SkyDomeSettings3d::disabled());
        res.insert(HeightFogSettings3d::disabled());
        res.insert(LookSettings {
            quality: LookQuality::High,
            fog: FogSettings {
                enabled: true,
                color: Color::from_rgba8(255, 0, 220, 255),
                opacity: 0.90,
                ..FogSettings::default()
            },
            ..LookSettings::default()
        });
        let (_, s3d_trans_off, _, rgba_no_2d_fog, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_trans_off.atmosphere_ubo_writes, 1);
        let (_, s3d_steady_off, _, _, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_steady_off.atmosphere_ubo_writes, 0);
        for (px, py) in [(160, 90), (24, 24), (296, 156)] {
            assert_eq!(
                pixel_at(&rgba_no_2d_fog, vp_size.x, px, py),
                [0, 0, 0, 255],
                "2D PostFog (PostResolve) leaked onto Route A2 3D frame at ({px}, {py})"
            );
        }
        assert_eq!(uncaptured.load(Ordering::SeqCst), 0);
    }
}

// ---------------------------------------------------------------------------
// 3. Real `wgpu::Limits::downlevel_webgl2_defaults()` Device Sky + Fog + Shadow Smoke Pin
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m6_downlevel_webgl2_2048_device_sky_and_height_fog_smoke() {
    let base_gpu = gpu();
    let (device, queue) =
        pollster::block_on(base_gpu.adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_3d_m6_downlevel_webgl2_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("request downlevel WebGL2 device");
    assert_eq!(device.limits().max_texture_dimension_2d, 2048);

    let uncaptured = Arc::new(AtomicUsize::new(0));
    let err_ctr = Arc::clone(&uncaptured);
    device.on_uncaptured_error(Arc::new(move |err| {
        eprintln!("[gpu_3d_m6] downlevel WebGL2 device uncaptured error: {err}");
        err_ctr.fetch_add(1, Ordering::SeqCst);
    }));

    let dl_gpu = GpuContext {
        instance: base_gpu.instance,
        adapter: base_gpu.adapter,
        device,
        queue,
    };
    let vp_size = UVec2::new(160, 90);
    let vp = viewport_for(vp_size, Color::BLACK);
    let mut renderer = Renderer::new(dl_gpu, None, &vp);

    let mut assets = AssetServer::new("");
    let floor_h = assets.insert(plane(Vec2::new(24.0, 24.0)));
    let pillar_h = assets.insert(box_mesh(Vec3::new(0.8, 2.0, 0.8)));
    let glass_h = assets.insert(box_mesh(Vec3::new(0.8, 1.4, 0.1)));
    let pbr_mat = assets.insert(StandardMaterial3d::pbr(
        Color::from_rgba8(195, 185, 170, 255),
        0.55,
    ));
    let sty_mat = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(165, 195, 220, 255),
        3,
        0.25,
        0.20,
    ));
    let blend_mat = assets.insert(StandardMaterial3d {
        base_color: Color::rgba(0.9, 0.5, 0.2, 0.45),
        alpha_mode: AlphaMode3d::Blend,
        ..StandardMaterial3d::default()
    });

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.2,
            far: 60.0,
        },
        ..Camera3d::default()
    };
    let cam_tf = transform_looking_at(Vec3::new(0.0, 2.4, 6.0), Vec3::new(0.0, 1.0, -4.0), Vec3::Y);

    let mut world = World::new();
    world.spawn((cam, cam_tf));
    world.spawn((DirectionalLight {
        direction: world_space::yup_to_xyh(Vec3::new(0.45, 0.68, -0.58).normalize()),
        color: Vec3::new(1.0, 0.94, 0.84),
        intensity: 1.35,
        shadows: true,
    },));
    world.spawn((Transform::IDENTITY, Mesh3d::single(floor_h, pbr_mat)));
    world.spawn((
        Transform::from_xyz(-1.4, 1.0, -2.5),
        Mesh3d::single(pillar_h.clone(), sty_mat.clone()),
    ));
    world.spawn((
        Transform::from_xyz(1.6, 1.0, -9.5),
        Mesh3d::single(pillar_h, sty_mat),
    ));
    world.spawn((
        Transform::from_xyz(0.0, 1.1, -1.5),
        Mesh3d::single(glass_h, blend_mat),
    ));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);
    res.insert(env_at_hour(8.25, 0.65, 0.25));
    res.insert(SkyLight {
        sky: Vec3::new(0.28, 0.50, 0.90),
        ground_bounce: Vec3::new(0.11, 0.10, 0.09),
        intensity: 0.65,
    });
    res.insert(DirectionalShadowSettings3d::two_cascades().with_resolution(2048));
    res.insert(SkyDomeSettings3d::default());
    res.insert(HeightFogSettings3d::default().with_max_extinction(0.08));

    let (_, s3d, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(uncaptured.load(Ordering::SeqCst), 0);
    assert!(s3d.sky_pipeline_compiled && s3d.sky_drawn);
    assert!((s3d.active_fog_density - 0.65).abs() < 1e-6);
    assert_eq!(s3d.shadow_passes, 2);
}

// ---------------------------------------------------------------------------
// 4. `STRICT` M6 Golden (`EXPECTED_3D_M6_{VULKAN,GL}_SHA256`), 5-Panel `3216×360`
//    `Dawn -> Noon -> Dusk -> Night -> Dense Valley Height Fog` Proof Strip,
//    2D Post-Stack Recovery & 5-Digest Two-Frame 2D Round-Trip Byte-Identity
// ---------------------------------------------------------------------------

struct M6CourtyardFixture {
    vp: ViewportConfig,
    world: World,
    res: Resources,
    cam: Camera3d,
    cam_tf: Transform,
    size: UVec2,
    sun_entity: engine_ecs::Entity,
    moon_entity: engine_ecs::Entity,
}

fn procedural_carved_stone_normal_map(w: u32, h: u32) -> ImageAsset {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / w as f32;
            let v = y as f32 / h as f32;
            let groove_x = (u * std::f32::consts::TAU * 4.0).sin() * 0.34;
            let groove_y = (v * std::f32::consts::TAU * 4.0).cos() * 0.28;
            let n = Vec3::new(groove_x, groove_y, 1.0).normalize();
            let i = ((y * w + x) * 4) as usize;
            rgba[i] = ((n.x * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 1] = ((n.y * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 2] = ((n.z * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 3] = 255;
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8: rgba,
    }
}

fn build_m6_golden_courtyard() -> M6CourtyardFixture {
    let size = UVec2::new(320, 180);
    let vp = viewport_for(size, Color::from_rgba8(14, 18, 26, 255));

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 44.0_f32.to_radians(),
            near: 0.2,
            far: 80.0,
        },
        sky_mode: SkyMode3d::SolidColor(Color::from_rgba8(14, 18, 26, 255)),
        exposure: 1.0,
        ..Camera3d::default()
    };
    // Framing shows foreground courtyard (`z in [-2..+2]`), deep valley basin (`y = -0.6, z = -8.5`),
    // distant twin valley monoliths (`z = -12.5` and `-16.5`), and wide open procedural sky dome (`y > 2.2`)!
    let cam_tf = transform_looking_at(
        Vec3::new(0.0, 2.35, 6.20),
        Vec3::new(0.0, 1.35, -3.20),
        Vec3::Y,
    );

    let mut assets = AssetServer::new("");
    let normal_tex = assets.insert(procedural_carved_stone_normal_map(32, 32));

    let mut floor_mat_def = StandardMaterial3d::pbr(Color::from_rgba8(148, 142, 134, 255), 0.78);
    floor_mat_def.normal_texture = Some(normal_tex.clone());
    floor_mat_def.normal_scale = 0.70;
    let floor_mat = assets.insert(floor_mat_def);

    let mut pbr_stone_def = StandardMaterial3d::pbr(Color::from_rgba8(204, 192, 174, 255), 0.52);
    pbr_stone_def.normal_texture = Some(normal_tex.clone());
    pbr_stone_def.normal_scale = 0.85;
    let pbr_stone = assets.insert(pbr_stone_def);

    let mut sty_stone_def =
        StandardMaterial3d::stylized_banded(Color::from_rgba8(204, 192, 174, 255), 4, 0.24, 0.22);
    sty_stone_def.normal_texture = Some(normal_tex);
    sty_stone_def.normal_scale = 0.85;
    let sty_stone = assets.insert(sty_stone_def);

    let mut pbr_orb_def = StandardMaterial3d::pbr(Color::from_rgba8(216, 172, 92, 255), 0.24);
    pbr_orb_def.metallic = 0.82;
    let pbr_orb = assets.insert(pbr_orb_def);
    let sty_orb = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(96, 178, 218, 255),
        3,
        0.28,
        0.30,
    ));

    let valley_slate_pbr = assets.insert(StandardMaterial3d::pbr(
        Color::from_rgba8(64, 72, 86, 255),
        0.72,
    ));
    let valley_slate_sty = assets.insert(StandardMaterial3d::stylized_banded(
        Color::from_rgba8(64, 72, 86, 255),
        3,
        0.22,
        0.18,
    ));
    let glass_crystal_mat = assets.insert(StandardMaterial3d {
        base_color: Color::rgba(0.92, 0.54, 0.22, 0.42),
        alpha_mode: AlphaMode3d::Blend,
        roughness: 0.20,
        ..StandardMaterial3d::default()
    });
    let lantern_core_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(255, 224, 152, 255),
        emissive: Color::rgb(1.0, 0.72, 0.28),
        emissive_intensity: 5.5,
        unlit: true,
        ..StandardMaterial3d::default()
    });

    let courtyard_floor = assets.insert(plane(Vec2::new(8.5, 6.2)));
    let valley_basin = assets.insert(plane(Vec2::new(28.0, 22.0)));
    let plinth_mesh = assets.insert(box_mesh(Vec3::new(0.86, 0.42, 0.86)));
    let sphere_mesh = assets.insert(uv_sphere(0.46, 22, 14));
    let column_mesh = assets.insert(cylinder(0.22, 1.85, 16));
    let arch_mesh = assets.insert(torus(0.76, 0.13, 22, 12));
    let fin_mesh = assets.insert(box_mesh(Vec3::new(0.20, 1.05, 0.56)));
    let monolith_mesh = assets.insert(box_mesh(Vec3::new(1.45, 3.60, 1.15)));
    let lantern_mesh = assets.insert(uv_sphere(0.13, 12, 8));
    let crystal_mesh = assets.insert(box_mesh(Vec3::new(0.52, 0.88, 0.10)));

    let mut world = World::new();
    world.spawn((cam.clone(), cam_tf));

    let sun_entity = world.spawn((DirectionalLight {
        direction: world_space::yup_to_xyh(Vec3::new(0.55, 0.68, -0.48).normalize()),
        color: Vec3::new(1.0, 0.94, 0.84),
        intensity: 1.30,
        shadows: true,
    },));
    let moon_entity = world.spawn((DirectionalLight {
        direction: world_space::yup_to_xyh(Vec3::new(-0.42, 0.74, -0.52).normalize()),
        color: Vec3::new(0.54, 0.68, 1.0),
        intensity: 0.0,
        shadows: false,
    },));

    // Foreground courtyard deck (`y = 0.0`) + lower valley basin (`y = -0.85, z = -10.5`):
    let mut deck_m3d = Mesh3d::single(courtyard_floor, floor_mat);
    deck_m3d.cast_shadows = false;
    world.spawn((Transform::from_xyz(0.0, 0.0, 0.2), deck_m3d));

    let mut valley_m3d = Mesh3d::single(valley_basin, valley_slate_pbr.clone());
    valley_m3d.cast_shadows = false;
    world.spawn((Transform::from_xyz(0.0, -0.85, -11.5), valley_m3d));

    // Twin colonnade arches framing the open procedural sky dome:
    for (arch_x, arch_mat) in [(-1.35f32, pbr_stone.clone()), (1.35f32, sty_stone.clone())] {
        world.spawn((
            Transform {
                position: Vec3::new(arch_x, 1.40, -1.35),
                rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                scale: Vec3::splat(0.74),
            },
            Mesh3d::single(arch_mesh.clone(), arch_mat),
        ));
    }

    // Translucent `AlphaMode3d::Blend` central sky-portal pane (`Opaque -> SkyDome -> Blend`):
    let mut crystal_m3d = Mesh3d::single(crystal_mesh, glass_crystal_mat);
    crystal_m3d.cast_shadows = false;
    world.spawn((Transform::from_xyz(0.0, 1.48, -1.25), crystal_m3d));

    // Left (`Pbr`) and Right (`StylizedBanded` + mirrored `FrontFace::Cw` fin) wings:
    for (side_x, stone, orb, mirror) in [
        (-1.75f32, pbr_stone, pbr_orb, false),
        (1.75f32, sty_stone, sty_orb, true),
    ] {
        world.spawn((
            Transform::from_xyz(side_x, 0.21, 0.35),
            Mesh3d::single(plinth_mesh.clone(), stone.clone()),
        ));
        world.spawn((
            Transform::from_xyz(side_x, 0.92, 0.35),
            Mesh3d::single(sphere_mesh.clone(), orb),
        ));
        world.spawn((
            Transform::from_xyz(side_x * 1.42, 0.925, -0.95),
            Mesh3d::single(column_mesh.clone(), stone.clone()),
        ));
        world.spawn((
            Transform {
                position: Vec3::new(side_x * 0.58, 0.52, 0.95),
                rotation: Quat::from_rotation_y(if mirror { -0.35 } else { 0.35 }),
                scale: if mirror {
                    Vec3::new(-1.0, 1.0, 1.0)
                } else {
                    Vec3::ONE
                },
            },
            Mesh3d::single(fin_mesh.clone(), stone),
        ));
    }

    // Distant dark-slate valley monoliths rising out of `y = -0.85` at `z = -11.5` & `-15.5`
    // (`cast_shadows = false`) so analytical height fog visibly pools around their bases & veils
    // them smoothly into the procedural sky horizon!
    for (mx, my, mz, mat) in [
        (-3.35f32, 0.85f32, -11.2f32, valley_slate_pbr.clone()),
        (3.35f32, 0.85f32, -11.2f32, valley_slate_sty.clone()),
        (-1.35f32, 1.15f32, -15.6f32, valley_slate_pbr),
        (1.35f32, 1.15f32, -15.6f32, valley_slate_sty),
    ] {
        let mut mono = Mesh3d::single(monolith_mesh.clone(), mat);
        mono.cast_shadows = false;
        world.spawn((Transform::from_xyz(mx, my, mz), mono));
    }

    // 4 warm `PointLight2d + LightHeight` lanterns + 1 central `SpotLight` + 4 glowing cores:
    for (pos, radius_m, intensity) in [
        (Vec3::new(-2.35, 0.48, 1.55), 1.95f32, 1.60f32),
        (Vec3::new(2.35, 0.48, 1.55), 1.95f32, 1.60f32),
        (Vec3::new(-1.45, 0.45, -1.45), 1.80f32, 1.35f32),
        (Vec3::new(1.45, 0.45, -1.45), 1.80f32, 1.35f32),
    ] {
        let mut core_m3d = Mesh3d::single(lantern_mesh.clone(), lantern_core_mat.clone());
        core_m3d.cast_shadows = false;
        world.spawn((Transform::from_xyz(pos.x, pos.y, pos.z), core_m3d));

        let (tf, lh) = yup_meters_to_ground_light(pos, PixelsPerMeter::DEFAULT);
        world.spawn((
            tf,
            lh,
            PointLight2d::new(
                Color::from_rgba8(255, 180, 86, 255),
                radius_m * PixelsPerMeter::DEFAULT.as_f32(),
            )
            .with_intensity(intensity)
            .with_bands(4),
        ));
    }
    let (spot_tf, spot_lh) =
        yup_meters_to_ground_light(Vec3::new(0.0, 2.05, 0.25), PixelsPerMeter::DEFAULT);
    let mut center_spot = SpotLight::new(
        Color::from_rgba8(255, 218, 138, 255),
        2.90 * PixelsPerMeter::DEFAULT.as_f32(),
        world_space::yup_to_xyh(Vec3::NEG_Y),
    );
    center_spot.inner_deg = 15.0;
    center_spot.outer_deg = 32.0;
    center_spot.intensity = 1.45;
    center_spot.bands = 4;
    world.spawn((spot_tf, spot_lh, center_spot));

    let mut res = Resources::new();
    res.insert(vp.clone());
    res.insert(assets);
    res.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(512)
            .with_max_distance(22.0),
    );
    res.insert(SkyDomeSettings3d::default().with_star_intensity(1.35));
    res.insert(
        HeightFogSettings3d::default()
            .with_max_extinction(0.115)
            .with_base_height_m(0.75)
            .with_height_falloff_per_m(0.20)
            .with_start_distance_m(3.4),
    );

    M6CourtyardFixture {
        vp,
        world,
        res,
        cam,
        cam_tf,
        size,
        sun_entity,
        moon_entity,
    }
}

#[derive(Clone, Copy)]
struct DiurnalPanelSpec {
    hour: f64,
    sun_yup: Vec3,
    sun_color: Vec3,
    sun_intensity: f32,
    sun_shadows: bool,
    moon_yup: Vec3,
    moon_intensity: f32,
    moon_shadows: bool,
    sky: SkyLight,
    lamp_scale: f32,
    bloom_enabled: bool,
    fog_density: f32,
    cloud_cover: f32,
}

fn configure_m6_panel(fix: &mut M6CourtyardFixture, spec: DiurnalPanelSpec) {
    fix.world
        .insert_one(
            fix.sun_entity,
            DirectionalLight {
                direction: world_space::yup_to_xyh(spec.sun_yup.normalize()),
                color: spec.sun_color,
                intensity: spec.sun_intensity,
                shadows: spec.sun_shadows,
            },
        )
        .unwrap();
    fix.world
        .insert_one(
            fix.moon_entity,
            DirectionalLight {
                direction: world_space::yup_to_xyh(spec.moon_yup.normalize()),
                color: Vec3::new(0.55, 0.70, 1.0),
                intensity: spec.moon_intensity,
                shadows: spec.moon_shadows,
            },
        )
        .unwrap();

    let ref_dir_yup = if spec.sun_intensity >= spec.moon_intensity && spec.sun_intensity > 0.01 {
        spec.sun_yup.normalize()
    } else {
        Vec3::new(0.35, 0.85, -0.40).normalize()
    };
    fix.res.insert(spec.sky);
    fix.res.insert(LightReference {
        sun_direction: world_space::yup_to_xyh(ref_dir_yup),
        sun_color: Vec3::new(1.0, 0.95, 0.88),
        sun_intensity: 1.25,
        sky: SkyLight {
            sky: Vec3::new(0.30, 0.52, 0.90),
            ground_bounce: Vec3::new(0.12, 0.10, 0.09),
            intensity: 0.60,
        },
    });
    fix.res
        .insert(env_at_hour(spec.hour, spec.fog_density, spec.cloud_cover));
    fix.res.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            ..LightingSettings::default()
        },
        // Leave 2D `lights.enabled = true` AND garish 2D `fog.enabled = true` active across all 5
        // panels so the `STRICT` golden continuously enforces Route A2 suppression of 2D
        // `PostLights` discs and 2D `PostFog` screen-plane wash!
        lights: LightSettings {
            enabled: true,
            intensity: spec.lamp_scale,
        },
        fog: FogSettings {
            enabled: true,
            color: Color::from_rgba8(60, 250, 110, 255),
            opacity: 0.55,
            ..FogSettings::default()
        },
        bloom: BloomSettings {
            enabled: spec.bloom_enabled,
            threshold: 0.84,
            intensity: 2.10,
            levels: 3,
            ..BloomSettings::default()
        },
        ..LookSettings::default()
    });
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m6_strict_golden_five_panel_dawn_noon_dusk_night_fog_strip_and_2d_post_fog_round_trip() {
    let (gpu, adapter_info) = gpu_with_info();
    let enforce_pinned_sha = resolve_pinned_sha256_policy_from_env(&adapter_info);

    let mut fix = build_m6_golden_courtyard();
    let mut renderer = Renderer::new(gpu, None, &fix.vp);

    // 0) Pre-3D pure-2D `PostLights` + `PostBloom` + `PostFog` baseline on the SAME `Renderer`:
    let build_2d_post_fixture = |post_on: bool| -> (World, Resources, UVec2) {
        let out_2d = UVec2::new(128, 72);
        let (vp_2d, mut w_2d, mut r_2d) = build_canonical_2d_fixture();
        let mut assets = r_2d.remove::<AssetServer>().unwrap();
        let beacon_2d = assets.insert(ImageAsset::solid(6, 6, [255, 250, 230, 255]));
        w_2d.spawn((
            Sprite::new(beacon_2d),
            Transform::from_xy(10.0, 8.0),
            RenderLayer::ACTORS,
        ));
        w_2d.spawn((
            Transform::from_xy(32.0, 18.0),
            PointLight2d::new(Color::from_rgba8(255, 190, 90, 255), 22.0).with_intensity(0.75),
        ));
        r_2d.insert(assets);
        r_2d.insert(vp_2d);
        r_2d.insert(LookSettings {
            quality: LookQuality::High,
            lights: LightSettings {
                enabled: post_on,
                intensity: 1.0,
            },
            bloom: BloomSettings {
                enabled: post_on,
                threshold: 0.72,
                intensity: 0.45,
                levels: 2,
                ..BloomSettings::default()
            },
            fog: FogSettings {
                enabled: post_on,
                color: Color::from_rgba8(155, 195, 230, 255),
                opacity: 0.30,
                ..FogSettings::default()
            },
            ..LookSettings::default()
        });
        (w_2d, r_2d, out_2d)
    };
    let (w2d_plain, r2d_plain, out_2d_sz) = build_2d_post_fixture(false);
    let (_, _, _, out_2d_plain_pre, has_3d_plain) =
        render_external(&mut renderer, &w2d_plain, &r2d_plain, out_2d_sz, true);
    assert!(!has_3d_plain);

    let (w2d_post, r2d_post, _) = build_2d_post_fixture(true);
    let (_, _, _, out_2d_post_pre, has_3d_post_pre) =
        render_external(&mut renderer, &w2d_post, &r2d_post, out_2d_sz, true);
    assert!(!has_3d_post_pre);
    assert_ne!(out_2d_post_pre, out_2d_plain_pre);
    let pre_2d_post_sha = sha256_hex(&out_2d_post_pre);

    // 5 Diurnal & Weather Progression Panels (`Dawn -> Noon -> Dusk -> Night -> Dense Valley Fog`):
    let panel_specs = [
        // Panel 1: Dawn (East sunrise glow, gentle morning mist `fog_density = 0.22`)
        DiurnalPanelSpec {
            hour: 6.20,
            sun_yup: Vec3::new(0.78, 0.22, -0.58),
            sun_color: Vec3::new(1.0, 0.64, 0.32),
            sun_intensity: 1.15,
            sun_shadows: true,
            moon_yup: Vec3::new(-0.55, -0.25, -0.80),
            moon_intensity: 0.0,
            moon_shadows: false,
            sky: SkyLight {
                sky: Vec3::new(0.28, 0.44, 0.78),
                ground_bounce: Vec3::new(0.16, 0.11, 0.09),
                intensity: 0.55,
            },
            lamp_scale: 0.40,
            bloom_enabled: true,
            fog_density: 0.22,
            cloud_cover: 0.10,
        },
        // Panel 2: Noon (Crisp clear azure sky `fog_density = 0.00`, high sun, lamps off)
        DiurnalPanelSpec {
            hour: 12.00,
            sun_yup: Vec3::new(0.18, 0.90, -0.40),
            sun_color: Vec3::new(1.0, 0.97, 0.91),
            sun_intensity: 1.45,
            sun_shadows: true,
            moon_yup: Vec3::new(-0.18, -0.90, 0.40),
            moon_intensity: 0.0,
            moon_shadows: false,
            sky: SkyLight {
                sky: Vec3::new(0.28, 0.56, 0.98),
                ground_bounce: Vec3::new(0.14, 0.13, 0.11),
                intensity: 0.78,
            },
            lamp_scale: 0.0,
            bloom_enabled: false,
            fog_density: 0.0,
            cloud_cover: 0.0,
        },
        // Panel 3: Dusk (West crimson-amber sunset, `fog_density = 0.24`, warm lamps & bloom waking)
        DiurnalPanelSpec {
            hour: 18.30,
            sun_yup: Vec3::new(-0.78, 0.20, -0.59),
            sun_color: Vec3::new(1.0, 0.52, 0.24),
            sun_intensity: 1.10,
            sun_shadows: true,
            moon_yup: Vec3::new(0.45, 0.35, -0.82),
            moon_intensity: 0.08,
            moon_shadows: false,
            sky: SkyLight {
                sky: Vec3::new(0.24, 0.30, 0.64),
                ground_bounce: Vec3::new(0.18, 0.10, 0.08),
                intensity: 0.48,
            },
            lamp_scale: 0.85,
            bloom_enabled: true,
            fog_density: 0.24,
            cloud_cover: 0.12,
        },
        // Panel 4: Night (Deep indigo sky + procedural starfield + lunar disc + full warm lanterns & PostBloom)
        DiurnalPanelSpec {
            hour: 0.50,
            sun_yup: Vec3::new(0.0, -0.85, 0.52),
            sun_color: Vec3::ZERO,
            sun_intensity: 0.0,
            sun_shadows: false,
            moon_yup: Vec3::new(-0.28, 0.38, -0.88),
            moon_intensity: 0.24,
            moon_shadows: true,
            sky: SkyLight {
                sky: Vec3::new(0.03, 0.05, 0.12),
                ground_bounce: Vec3::new(0.015, 0.02, 0.04),
                intensity: 0.28,
            },
            lamp_scale: 1.0,
            bloom_enabled: true,
            fog_density: 0.08,
            cloud_cover: 0.0,
        },
        // Panel 5 (`STRICT` M6 Golden): Dense Valley Height Fog (`09:30`, `fog_density = 0.85`,
        // `cloud_cover = 0.22`, sun + local lanterns + PostBloom + atmospheric valley fog pooling)
        DiurnalPanelSpec {
            hour: 9.50,
            sun_yup: Vec3::new(0.52, 0.64, -0.56),
            sun_color: Vec3::new(1.0, 0.93, 0.82),
            sun_intensity: 1.32,
            sun_shadows: true,
            moon_yup: Vec3::new(-0.52, -0.64, 0.56),
            moon_intensity: 0.0,
            moon_shadows: false,
            sky: SkyLight {
                sky: Vec3::new(0.32, 0.54, 0.92),
                ground_bounce: Vec3::new(0.13, 0.12, 0.11),
                intensity: 0.72,
            },
            lamp_scale: 1.0,
            bloom_enabled: true,
            fog_density: 0.85,
            cloud_cover: 0.22,
        },
    ];

    let mut panel_320_frames = Vec::with_capacity(5);
    for (idx, spec) in panel_specs.iter().copied().enumerate() {
        configure_m6_panel(&mut fix, spec);
        let (_, s3d, _, rgba, _) =
            render_external(&mut renderer, &fix.world, &fix.res, fix.size, true);
        assert!(
            s3d.sky_pipeline_compiled && s3d.sky_drawn,
            "panel {}",
            idx + 1
        );
        assert!(
            (s3d.active_fog_density - spec.fog_density).abs() < 1e-6,
            "panel {} expected active_fog_density={}, got {}",
            idx + 1,
            spec.fog_density,
            s3d.active_fog_density
        );
        assert_eq!(s3d.local_lights, 5);
        assert_eq!(s3d.shadow_passes, 2);
        panel_320_frames.push(rgba);
    }

    // Semantic progression checks across the 5 panels (`Dawn`, `Noon`, `Dusk`, `Night`, `Dense Fog`):
    let rgba_dawn = &panel_320_frames[0];
    let rgba_noon = &panel_320_frames[1];
    let rgba_dusk = &panel_320_frames[2];
    let rgba_night = &panel_320_frames[3];
    let rgba_fog = &panel_320_frames[4];

    // 1. Dawn East vs Dusk West sky flip in upper-left `(24, 20)` vs upper-right `(296, 20)`:
    let dawn_left = luma_linear(pixel_at(rgba_dawn, fix.size.x, 24, 28));
    let dawn_right = luma_linear(pixel_at(rgba_dawn, fix.size.x, 296, 28));
    let dusk_left = luma_linear(pixel_at(rgba_dusk, fix.size.x, 24, 28));
    let dusk_right = luma_linear(pixel_at(rgba_dusk, fix.size.x, 296, 28));
    assert!(
        dawn_right > dawn_left + 0.04 && dusk_left > dusk_right + 0.04,
        "Dawn/Dusk sky symmetry flip failed: dawn=({dawn_left:.4}, {dawn_right:.4}) dusk=({dusk_left:.4}, {dusk_right:.4})"
    );

    // 2. Noon sky much brighter than Night sky, while Night courtyard lantern/spotlight pool is brighter than dark night sky:
    let noon_sky_top = luma_linear(pixel_at(rgba_noon, fix.size.x, 160, 12));
    let night_sky_top = luma_linear(pixel_at(rgba_night, fix.size.x, 160, 12));
    let p_lantern_pool =
        world_to_pixel(Vec3::new(0.0, 0.0, 0.25), &fix.cam, &fix.cam_tf, fix.size).unwrap();
    let night_pool = luma_linear(pixel_at(
        rgba_night,
        fix.size.x,
        p_lantern_pool.0,
        p_lantern_pool.1,
    ));
    assert!(
        noon_sky_top > night_sky_top + 0.15 && night_pool > night_sky_top + 0.04,
        "Noon vs Night sky & lantern pool contrast failed: noon_sky={noon_sky_top:.4}, night_sky={night_sky_top:.4}, night_pool={night_pool:.4}"
    );

    // 3. Panel 5 (`Dense Valley Fog`, `09:30`, `fog_density = 0.85`) lifts the distant dark-slate
    //    `-15.6m` valley monolith dramatically compared to an identical `09:30` clear-weather
    //    frame (`fog_density = 0.0`), while the foreground `z = +0.78` stone plinth shifts far less:
    let mut clear_930_spec = panel_specs[4];
    clear_930_spec.fog_density = 0.0;
    configure_m6_panel(&mut fix, clear_930_spec);
    let (_, s3d_clear_930, _, rgba_clear_930, _) =
        render_external(&mut renderer, &fix.world, &fix.res, fix.size, true);
    assert_eq!(s3d_clear_930.active_fog_density, 0.0);

    let p_far_monolith = world_to_pixel(
        Vec3::new(-1.35, 2.10, -15.0),
        &fix.cam,
        &fix.cam_tf,
        fix.size,
    )
    .unwrap();
    let p_near_plinth = world_to_pixel(
        Vec3::new(-1.75, 0.35, 0.78),
        &fix.cam,
        &fix.cam_tf,
        fix.size,
    )
    .unwrap();
    let far_clear = luma_linear(pixel_at(
        &rgba_clear_930,
        fix.size.x,
        p_far_monolith.0,
        p_far_monolith.1,
    ));
    let far_fog = luma_linear(pixel_at(
        rgba_fog,
        fix.size.x,
        p_far_monolith.0,
        p_far_monolith.1,
    ));
    let near_clear = luma_linear(pixel_at(
        &rgba_clear_930,
        fix.size.x,
        p_near_plinth.0,
        p_near_plinth.1,
    ));
    let near_fog = luma_linear(pixel_at(
        rgba_fog,
        fix.size.x,
        p_near_plinth.0,
        p_near_plinth.1,
    ));
    let far_fog_lift = far_fog - far_clear;
    let near_shift = (near_fog - near_clear).abs();
    assert!(
        far_fog_lift > 0.10 && far_fog_lift > near_shift + 0.08,
        "Dense Valley Height Fog must veil distant -15.6m monolith far more than foreground plinth (far_lift={far_fog_lift:.4}, near_shift={near_shift:.4})"
    );

    if let Ok(strip_path) = std::env::var("M6_PROOF_PNG")
        && !strip_path.trim().is_empty()
    {
        // Render 5 native `640×360` (`2×` upscale of `320×180` SceneTarget) panels separated by
        // `4 px` `[12, 15, 22, 255]` dividers -> `3216×360`:
        let strip_panel_sz = UVec2::new(640, 360);
        let mut strip_panels = Vec::with_capacity(5);
        for spec in panel_specs {
            configure_m6_panel(&mut fix, spec);
            let (_, _, _, sp, _) =
                render_external(&mut renderer, &fix.world, &fix.res, strip_panel_sz, true);
            strip_panels.push(sp);
        }

        let (pw, ph, gap) = (640usize, 360usize, 4usize);
        let total_w = pw * 5 + gap * 4;
        assert_eq!(total_w, 3216);
        let mut strip = vec![0u8; total_w * ph * 4];
        for px in strip.as_chunks_mut::<4>().0 {
            *px = [12, 15, 22, 255];
        }
        for (pi, panel) in strip_panels.iter().enumerate() {
            let x_off = pi * (pw + gap);
            for y in 0..ph {
                let src_start = y * pw * 4;
                let dst_start = (y * total_w + x_off) * 4;
                strip[dst_start..dst_start + pw * 4]
                    .copy_from_slice(&panel[src_start..src_start + pw * 4]);
            }
        }
        let png = encode_rgba8_png(total_w as u32, ph as u32, &strip);
        let backend_tag = match adapter_info.backend {
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Gl => "gl",
            other => panic!("unexpected GPU backend {other:?}"),
        };
        std::fs::write(&strip_path, &png).expect("write M6_PROOF_PNG");
        println!(
            "[gpu_3d_m6] wrote 5-panel M6 sky & height-fog proof strip {} (backend={}, {}x{}, {} bytes)",
            strip_path,
            backend_tag,
            total_w,
            ph,
            png.len()
        );
    }

    let m6_sha = sha256_hex(rgba_fog);
    let expected_m6_sha = match adapter_info.backend {
        wgpu::Backend::Gl => EXPECTED_3D_M6_GL_SHA256,
        _ => EXPECTED_3D_M6_VULKAN_SHA256,
    };
    if enforce_pinned_sha {
        assert_eq!(
            m6_sha, expected_m6_sha,
            "M6 3D golden SHA-256 drifted on {:?}: got {m6_sha}, expected {expected_m6_sha}",
            adapter_info.backend
        );
        println!(
            "[gpu_3d_m6] STRICT 3D M6 golden SHA-256 verified on pinned driver: backend={:?} name={:?} m6_3d_output_sha256={}",
            adapter_info.backend, adapter_info.name, m6_sha
        );
    } else {
        println!(
            "{}",
            format_unpinned_3d_m6_sha256_skip_banner(
                "gpu_3d_m6",
                &adapter_info,
                &m6_sha,
                "M6 procedural sky-dome & analytical 3D height-fog invariants verified",
            )
        );
    }

    // 2) Post-3D pure-2D `PostLights` + `PostBloom` + `PostFog` bit-identical recovery:
    let (_, s3d_after_post2d, _, out_2d_post_after, has_3d_post_after) =
        render_external(&mut renderer, &w2d_post, &r2d_post, out_2d_sz, true);
    assert!(!has_3d_post_after);
    assert_eq!(s3d_after_post2d, RenderStats3d::default());
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        sha256_hex(&out_2d_post_after),
        pre_2d_post_sha,
        "2D PostLights + PostBloom + PostFog output must recover bit-identically after M6 3D frames"
    );

    // 3) Full 5-digest two-frame (`canonical_d1` + `frac_d2`) 2D off-pin round-trip byte-identity:
    {
        let (vp1, w1, mut r1) = build_canonical_2d_fixture();
        r1.insert(vp1);
        let (_, s3d_2d1, scene1, out1, has3d_1) = render_external_fmt(
            &mut renderer,
            &w1,
            &r1,
            UVec2::new(128, 72),
            wgpu::TextureFormat::Rgba8Unorm,
            true,
        );
        assert!(!has3d_1);
        assert_eq!(s3d_2d1, RenderStats3d::default());
        assert_conformant_canonical_2d_frame(&scene1, &out1);
        let s1_sha = sha256_hex(&scene1);
        let o1_sha = sha256_hex(&out1);
        if enforce_pinned_sha {
            assert_eq!(s1_sha, EXPECTED_2D_SCENE_SHA256);
            assert_eq!(o1_sha, EXPECTED_2D_OUTPUT_SHA256);
            println!(
                "[gpu_3d_m6] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend={:?} name={:?} scene_sha256={} output_sha256={}",
                adapter_info.backend, adapter_info.name, s1_sha, o1_sha
            );
        } else {
            println!(
                "{}",
                format_unpinned_2d_sha256_skip_banner(
                    "gpu_3d_m6",
                    &adapter_info,
                    true,
                    &s1_sha,
                    &o1_sha,
                    "2D canonical round-trip invariants verified",
                )
            );
        }

        let (vp2, w2, mut r2) = build_fractional_density2_2d_fixture();
        r2.insert(vp2);
        let (st_int, _, scene2, int_out2, has3d_2) = render_external_fmt(
            &mut renderer,
            &w2,
            &r2,
            FRAC_D2_INT_OUTPUT_SIZE,
            wgpu::TextureFormat::Rgba8Unorm,
            true,
        );
        assert!(!has3d_2);
        assert_eq!(st_int.shift, FRAC_D2_EXPECTED_SHIFT);
        let (_, _, _, filt_out2, _) = render_external_fmt(
            &mut renderer,
            &w2,
            &r2,
            FRAC_D2_FILT_OUTPUT_SIZE,
            wgpu::TextureFormat::Rgba8Unorm,
            true,
        );
        assert_conformant_fractional_density2_2d_frame(&scene2, &int_out2, &filt_out2);
        let s2_sha = sha256_hex(&scene2);
        let io2_sha = sha256_hex(&int_out2);
        let fo2_sha = sha256_hex(&filt_out2);
        if enforce_pinned_sha {
            assert_eq!(s2_sha, EXPECTED_2D_FRAC_D2_SCENE_SHA256);
            assert_eq!(io2_sha, EXPECTED_2D_FRAC_D2_OUTPUT_SHA256);
            assert_eq!(fo2_sha, EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256);
            println!(
                "[gpu_3d_m6] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend={:?} name={:?} scene_sha256={} output_sha256={} filt_output_sha256={}",
                adapter_info.backend, adapter_info.name, s2_sha, io2_sha, fo2_sha
            );
        } else {
            println!(
                "{}",
                format_unpinned_2d_frac_d2_sha256_skip_banner(
                    "gpu_3d_m6",
                    &adapter_info,
                    true,
                    (&s2_sha, &io2_sha, &fo2_sha),
                    "2D frac_d2 round-trip invariants verified",
                )
            );
        }
    }
}
