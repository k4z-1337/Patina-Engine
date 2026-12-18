//! Phase 2 3D Milestone `M4` GPU verification suite (`ADR-0010` §3.3, §4.3, §5.1, §6):
//!
//! 1. Stabilized 1-cascade & 2-cascade `Depth24Plus` + `sampler_comparison` directional shadows
//!    across both `ShadingModel3d::Pbr` and `ShadingModel3d::StylizedBanded` (`ADR-0007` `v_k`),
//!    acne-free lit surfaces, near-vs-far cascade split & sharpness, `3×3` PCF smooth penumbra vs
//!    1-tap hard step, `DirectionalLight::with_shadows(false)`, `Mesh3d { receive_shadows: false }`,
//!    upstream `clip.z < -0.25` vertex-pancaking pins across BOTH `vs_shadow_opaque` and
//!    `vs_shadow_mask` (`depth_padding = 4.0 m` floor), Cascade-0/Cascade-1 `u = 0.5` cross-seam
//!    PCF bleed immunity pin (`>= 2.0`-texel post-snap guard + `1.5`-texel UV inset), grazing-angle
//!    (`14°`) 3-step hardware-bias round-trip across BOTH `Opaque` and `AlphaMode3d::Mask`
//!    pipeline banks + zero-hardware-bias normal-offset self-shadow immunity pin, physical-metre
//!    `receiver_depth_bias_m` pins across Cascade 0 and Cascade 1 (`6 cm` low plates @
//!    `depth_padding = 200.0 m` plus `0.30 m` suppression vs `2.6 m` tall-caster retention), and
//!    smooth final-`10%` `max_distance` shadow fade pin.
//! 2. `AlphaMode3d::Mask` cutout shadow holes, 5-quad single-sided open-quad (`FrontFace::Cw`
//!    single-mirror vs `FrontFace::Ccw` unmirrored/double-mirror & front- vs back-facing culling)
//!    shadow truth table, and `ShadowCaster3d(bool)` overrides (`AlphaMode3d::Blend` opt-in,
//!    opaque opt-out, and `Mesh3d { cast_shadows: false }` precedence over `ShadowCaster3d(true)`).
//! 3. High-sensitivity zero-swimming camera-motion stability pin across 20 sub-texel translations,
//!    multi-texel grid-step translations, and yaw/pitch rotations tracking 9 world-space probes
//!    spanning `[-4.0, -2.0, -1.0, -0.5, 0.0, +0.5, +1.0, +2.0, +4.0]` shadow texels around the
//!    shadow edge (killing XY texel-snap removal under both 1-tap and `3×3` PCF).
//! 4. True `"Disabled = Zero Work & Zero Resident Atlas"` lifecycle (`0` compiled shadow pipelines
//!    on unshadowed startup, `0` resident atlas bytes & `0` steady-state UBO writes when disabled,
//!    `disabled() == absent` byte-identity), `STRICT` 3D shadow `SHA-256` golden on the pinned
//!    reference `llvmpipe` (`common::PINNED_REFERENCE`) Vulkan & GL, two-frame 5-digest 2D
//!    off-pin round-trip recovery, and `M4` 3-panel visual comparison strip (`M4_PROOF_PNG`).
//! 5. Real `2048`-limit `wgpu::Limits::downlevel_webgl2_defaults()` GPU device clamp pin
//!    (`2048->1024` 2-cascade & `4096->2048` 1-cascade with `0` `on_uncaptured_error` validation
//!    errors across clamp, degenerate-camera drop, recovery, and second degenerate transition) plus
//!    edge-triggered `0 -> 1 -> 2` `unplannable_shadow_warning_count_3d` non-spam pin.
//! 6. Default `>= 4096`-limit high-resolution `4096×2048` (`33,554,432` B) & `2048×2048`
//!    (`16,777,216` B `MAX_SHADOW_CASCADE_RESOLUTION` ceiling) atlas allocation pin (`m12c` kill),
//!    Cascade-1-exclusive (`c > 0`) `FrontFace::Cw` + `AlphaMode3d::Mask` on-demand variant
//!    compilation pin (`shadow_pipeline_variants_compiled`), and `shadow_bind_group_uses_fallback_3d`
//!    rebind pin.
#![cfg(all(not(target_family = "wasm"), feature = "mesh3d"))]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{Color, Resources, ScalingMode, Transform, ViewportConfig, World};
use engine_mesh::{
    AlphaMode3d, Camera3d, DirectionalShadowConfig3d, GlbMeshEntry, GlbNodeEntry, Mesh3d,
    MeshAsset, OrbitFlyCameraController, Projection3d, RenderResolution3d, ShadingModel3d,
    ShadowCascadeCount3d, SkyMode3d, StandardMaterial3d, Vertex3d, box_mesh,
    build_world_origin_light_basis, compute_stabilized_directional_cascades,
    compute_stabilized_directional_cascades_with_limit, cylinder, encode_multi_node_glb,
    load_glb_from_bytes, plane, srgb_channel_to_linear, torus, uv_sphere,
};
use engine_render::lighting::{LightReference, LightingSettings};
use engine_render::mesh3d::{
    DirectionalShadowSettings3d, ExtractedScene3d, Mesh3dFrameStats, RenderStats3d, ShadowCaster3d,
    extract_mesh3d, spawn_gltf_scene,
};
use engine_render::{
    DirectionalLight, ExternalTarget, GpuContext, LookQuality, LookSettings, RenderFrameStats,
    RenderTarget, Renderer, SkyLight, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom, read_texture_rgba8, wgpu,
};
use glam::{Mat3, Quat, UVec2, Vec2, Vec3, Vec4};

mod common;

use common::{
    EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256, EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
    EXPECTED_2D_FRAC_D2_SCENE_SHA256, EXPECTED_2D_OUTPUT_SHA256, EXPECTED_2D_SCENE_SHA256,
    EXPECTED_3D_M4_SHADOW_GL_SHA256, EXPECTED_3D_M4_SHADOW_VULKAN_SHA256, FRAC_D2_EXPECTED_SHIFT,
    FRAC_D2_FILT_OUTPUT_SIZE, FRAC_D2_INT_OUTPUT_SIZE, assert_conformant_canonical_2d_frame,
    assert_conformant_fractional_density2_2d_frame, build_canonical_2d_fixture,
    build_fractional_density2_2d_fixture, format_unpinned_2d_frac_d2_sha256_skip_banner,
    format_unpinned_2d_sha256_skip_banner, format_unpinned_3d_m4_shadow_sha256_skip_banner, gpu,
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

fn render_external(
    renderer: &mut Renderer,
    world: &World,
    res: &Resources,
    out_size: UVec2,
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
            label: Some("gpu_3d_m4_out"),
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
    let stats_3d: RenderStats3d = renderer.mesh3d_stats();
    let stats_3d_as_mesh: Mesh3dFrameStats = stats_3d;
    assert_eq!(stats_3d, stats_3d_as_mesh);
    let scene_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
    let out_bytes = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();
    (stats, stats_3d, scene_bytes, out_bytes, has_scene3d)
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
}

fn transform_looking_at(eye: Vec3, target: Vec3, up: Vec3) -> Transform {
    let back = (eye - target).normalize();
    let right = up.cross(back).normalize();
    let cam_up = back.cross(right);
    let rot = Quat::from_mat3(&Mat3::from_cols(right, cam_up, back)).normalize();
    Transform {
        position: eye,
        rotation: rot,
        scale: Vec3::ONE,
    }
}

/// Builds a single-sided front-facing (`+Z` normal, `FrontFace::Ccw`) open quad in the `XY` plane
/// at `z = 0` (`0` back faces!). Under `double_sided == false`, shadow casting requires exact
/// `FrontFace::Cw` (odd mirror) vs `FrontFace::Ccw` (even/zero mirror) + `CullMode::Back` routing.
fn single_sided_plus_z_open_quad(half_w: f32, half_h: f32) -> MeshAsset {
    let verts = vec![
        Vertex3d {
            position: [-half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color0: [1.0, 1.0, 1.0, 1.0],
        },
        Vertex3d {
            position: [half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color0: [1.0, 1.0, 1.0, 1.0],
        },
        Vertex3d {
            position: [half_w, half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color0: [1.0, 1.0, 1.0, 1.0],
        },
        Vertex3d {
            position: [-half_w, half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color0: [1.0, 1.0, 1.0, 1.0],
        },
    ];
    MeshAsset::from_triangles(
        verts,
        vec![0, 1, 2, 0, 2, 3],
        Some("SingleSidedPlusZOpenQuad".into()),
    )
}

/// Projects a 3D world-space point into `(px, py)` pixel coordinates inside an unletterboxed
/// `vp_size` Route A2 render target, returning `None` if behind the camera or outside the viewport.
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

    if world_pos.y.abs() < 1e-4 {
        let ray = cam.screen_to_ray(
            cam_tf,
            Vec2::new(px as f32 + 0.5, py as f32 + 0.5),
            vp_size.as_vec2(),
        );
        if ray.direction.y.abs() > 1e-4 {
            let t = -ray.origin.y / ray.direction.y;
            if t > 0.0 {
                let hit = ray.origin + ray.direction * t;
                let hit_clip = vp * hit.extend(1.0);
                let hit_ndc = hit_clip.truncate() / hit_clip.w;
                let hit_px = 0.5 * (hit_ndc.x + 1.0) * vp_size.x as f32;
                let hit_py = 0.5 * (1.0 - hit_ndc.y) * vp_size.y as f32;
                assert!(
                    (hit_px - (px as f32 + 0.5)).abs() < 0.05
                        && (hit_py - (py as f32 + 0.5)).abs() < 0.05,
                    "screen_to_ray ground hit {hit:?} failed round-trip to pixel centre ({px}+0.5, {py}+0.5)"
                );
            }
        }
    }
    Some((px, py))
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
// 1. 1/2-Cascade PBR & StylizedBanded + PCF + Pancaking (1c) + Seam Guard (1d) +
//    Normal Bias Isolation (1e) + Metre Bias @ 200 m Padding + Distance Fade Pins
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_one_and_two_cascade_pbr_and_stylized_pcf_and_acne_free_pins() {
    let gpu = gpu();
    let vp_size = UVec2::new(240, 135);
    let vp = viewport_for(vp_size, Color::from_rgba8(14, 18, 28, 255));
    let mut renderer = Renderer::new(gpu, None, &vp);
    let mut assets = AssetServer::new("");

    // --- Part A: 1-Cascade & 2-Cascade PBR + StylizedBanded + PCF + Far Split + Fill Light ---
    {
        let sun = DirectionalLight::from_angles(90.0, 45.0)
            .with_color(Vec3::new(1.0, 0.96, 0.90))
            .with_intensity(1.35);
        let sky = SkyLight::new(Vec3::new(0.24, 0.34, 0.52), Vec3::new(0.14, 0.13, 0.12))
            .with_intensity(0.42);

        let ground_mesh = assets.insert(plane(Vec2::new(16.0, 44.0)));
        let caster_box = assets.insert(box_mesh(Vec3::new(0.90, 1.50, 1.10)));
        let sphere_mesh = assets.insert(uv_sphere(0.55, 24, 16));
        let no_recv_tile = assets.insert(plane(Vec2::new(0.55, 0.55)));

        let pbr_ground_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(226, 224, 218, 255),
            metallic: 0.0,
            roughness: 0.95,
            shading_model: ShadingModel3d::Pbr,
            ..StandardMaterial3d::default()
        });
        let stylized_ground_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(226, 224, 218, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        });
        let pbr_caster_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(218, 112, 84, 255),
            metallic: 0.05,
            roughness: 0.60,
            shading_model: ShadingModel3d::Pbr,
            ..StandardMaterial3d::default()
        });
        let stylized_caster_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(92, 184, 222, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.15,
                rim_strength: 0.10,
            },
            ..StandardMaterial3d::default()
        });

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 44.0f32.to_radians(),
                near: 0.2,
                far: 60.0,
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::ProceduralAtmosphere,
            exposure: 1.0,
            active: true,
            order: 0,
        };
        let cam_tf =
            transform_looking_at(Vec3::new(0.0, 4.2, 3.6), Vec3::new(0.0, 0.0, -4.0), Vec3::Y);

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        world.spawn((sun,));

        world.spawn((
            Transform::from_xyz(0.0, 0.0, -1.2),
            Mesh3d::single(
                assets.insert(plane(Vec2::new(14.0, 2.2))),
                pbr_ground_mat.clone(),
            ),
        ));
        world.spawn((
            Transform::from_xyz(0.0, 0.0, -14.0),
            Mesh3d::single(ground_mesh, stylized_ground_mat.clone()),
        ));

        world.spawn((
            Transform::from_xyz(1.1, 0.75, -1.2),
            Mesh3d::single(caster_box.clone(), pbr_caster_mat.clone()),
        ));
        world.spawn((
            Transform::from_xyz(-2.8, 0.55, -1.2),
            Mesh3d::single(sphere_mesh.clone(), pbr_caster_mat),
        ));

        world.spawn((
            Transform::from_xyz(1.1, 0.75, -2.5),
            Mesh3d::single(caster_box, stylized_caster_mat.clone()),
        ));
        world.spawn((
            Transform::from_xyz(-2.8, 0.55, -2.5),
            Mesh3d::single(sphere_mesh, stylized_caster_mat.clone()),
        ));

        let mut no_recv_mesh3d = Mesh3d::single(no_recv_tile, stylized_ground_mat);
        no_recv_mesh3d.receive_shadows = false;
        world.spawn((Transform::from_xyz(0.15, 0.004, -2.5), no_recv_mesh3d));

        let far_pillar = assets.insert(box_mesh(Vec3::new(1.4, 3.2, 2.2)));
        world.spawn((
            Transform::from_xyz(1.2, 1.6, -17.0),
            Mesh3d::single(far_pillar, stylized_caster_mat),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(assets);
        res.insert(sky);
        res.insert(LookSettings {
            quality: LookQuality::High,
            lighting: LightingSettings {
                enabled: true,
                exposure: 1.0,
                wrap: 0.0,
                sun_bands: 3,
                ..LightingSettings::default()
            },
            ..LookSettings::default()
        });
        res.insert(LightReference::new(&sun, sky));

        res.insert(DirectionalShadowSettings3d::disabled());
        let (_st_off, s3d_off, _sb_off, rgba_off, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_off.shadow_passes, 0);
        assert_eq!(s3d_off.shadow_caster_draws, 0);

        let one_cfg = DirectionalShadowSettings3d::one_cascade()
            .with_resolution(256)
            .with_max_distance(36.0);
        res.insert(one_cfg);
        let (_st_1c, s3d_1c, _sb_1c, rgba_1c, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_1c.shadow_passes, 1);
        assert!(s3d_1c.shadow_caster_draws >= 4);

        let two_cfg = DirectionalShadowSettings3d::two_cascades()
            .with_resolution(256)
            .with_max_distance(36.0);
        let plan_2c = compute_stabilized_directional_cascades(
            &cam,
            &cam_tf,
            vp_size.x as f32 / vp_size.y as f32,
            Vec3::new(
                std::f32::consts::FRAC_1_SQRT_2,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
            ),
            &two_cfg.config,
        )
        .unwrap();
        assert!(plan_2c.cascades[0].split_far < 14.0);
        res.insert(two_cfg);
        let (_st_2c, s3d_2c, _sb_2c, rgba_2c, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_2c.shadow_passes, 2);
        assert!(s3d_2c.shadow_caster_draws >= 5);

        let p_pbr_umbra =
            world_to_pixel(Vec3::new(-0.20, 0.0, -1.2), &cam, &cam_tf, vp_size).unwrap();
        let p_pbr_lit =
            world_to_pixel(Vec3::new(-1.60, 0.0, -1.2), &cam, &cam_tf, vp_size).unwrap();
        let p_pbr_sphere_sun =
            world_to_pixel(Vec3::new(-2.38, 0.72, -1.2), &cam, &cam_tf, vp_size).unwrap();

        let p_sty_umbra =
            world_to_pixel(Vec3::new(-0.30, 0.0, -2.5), &cam, &cam_tf, vp_size).unwrap();
        let p_sty_no_recv =
            world_to_pixel(Vec3::new(0.15, 0.004, -2.5), &cam, &cam_tf, vp_size).unwrap();
        let p_sty_lit =
            world_to_pixel(Vec3::new(-1.55, 0.0, -2.5), &cam, &cam_tf, vp_size).unwrap();
        let p_sty_sphere_sun =
            world_to_pixel(Vec3::new(-2.38, 0.72, -2.5), &cam, &cam_tf, vp_size).unwrap();

        let p_far_umbra =
            world_to_pixel(Vec3::new(-1.20, 0.0, -17.0), &cam, &cam_tf, vp_size).unwrap();
        let p_far_lit =
            world_to_pixel(Vec3::new(-4.20, 0.0, -17.0), &cam, &cam_tf, vp_size).unwrap();

        for (label, rgba) in [("1-cascade", &rgba_1c), ("2-cascade", &rgba_2c)] {
            let pbr_u = luma_linear(pixel_at(rgba, vp_size.x, p_pbr_umbra.0, p_pbr_umbra.1));
            let pbr_l = luma_linear(pixel_at(rgba, vp_size.x, p_pbr_lit.0, p_pbr_lit.1));
            assert!(
                pbr_u < pbr_l * 0.45 && pbr_u > 0.02,
                "{label} PBR umbra ({pbr_u:.4}) must drop < 45% of lit ({pbr_l:.4})"
            );

            let sty_u = luma_linear(pixel_at(rgba, vp_size.x, p_sty_umbra.0, p_sty_umbra.1));
            let sty_l = luma_linear(pixel_at(rgba, vp_size.x, p_sty_lit.0, p_sty_lit.1));
            assert!(
                sty_u < sty_l * 0.45 && sty_u > 0.02,
                "{label} StylizedBanded umbra ({sty_u:.4}) must drop < 45% of lit ({sty_l:.4})"
            );

            let no_recv_px = pixel_at(rgba, vp_size.x, p_sty_no_recv.0, p_sty_no_recv.1);
            let no_recv_off = pixel_at(&rgba_off, vp_size.x, p_sty_no_recv.0, p_sty_no_recv.1);
            assert!(max_channel_abs_diff(no_recv_px, no_recv_off) <= 2);

            for (pt_name, pt) in [
                ("pbr_lit_ground", p_pbr_lit),
                ("pbr_sun_sphere", p_pbr_sphere_sun),
                ("sty_lit_ground", p_sty_lit),
                ("sty_sun_sphere", p_sty_sphere_sun),
            ] {
                let on_px = pixel_at(rgba, vp_size.x, pt.0, pt.1);
                let off_px = pixel_at(&rgba_off, vp_size.x, pt.0, pt.1);
                assert!(
                    max_channel_abs_diff(on_px, off_px) <= 2,
                    "{label} self-shadow acne on {pt_name}: on={on_px:?} vs off={off_px:?}"
                );
            }
        }

        let far_u_2c = luma_linear(pixel_at(&rgba_2c, vp_size.x, p_far_umbra.0, p_far_umbra.1));
        let far_l_2c = luma_linear(pixel_at(&rgba_2c, vp_size.x, p_far_lit.0, p_far_lit.1));
        assert!(far_u_2c < far_l_2c * 0.50);

        let two_hard_cfg = DirectionalShadowSettings3d::two_cascades()
            .with_resolution(256)
            .with_max_distance(36.0)
            .with_pcf_3x3(false);
        res.insert(two_hard_cfg);
        let (_st_hard, _s3d_hard, _sb_hard, rgba_hard, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);

        let scan_y = p_sty_umbra.1;
        let x_left = p_sty_lit.0;
        let x_right = p_sty_umbra.0;
        let count_penumbra_and_max_step = |img: &[u8]| -> (usize, f32) {
            let lit = luma_linear(pixel_at(img, vp_size.x, x_left, scan_y));
            let umb = luma_linear(pixel_at(img, vp_size.x, x_right, scan_y));
            let span = (lit - umb).max(1e-4);
            let mut penumbra_px = 0usize;
            let mut max_adj_step = 0.0f32;
            let mut prev_t = 1.0f32;
            for x in x_left..=x_right {
                let l = luma_linear(pixel_at(img, vp_size.x, x, scan_y));
                let t = ((l - umb) / span).clamp(0.0, 1.0);
                if (0.12..=0.88).contains(&t) {
                    penumbra_px += 1;
                }
                if x > x_left {
                    max_adj_step = max_adj_step.max((t - prev_t).abs());
                }
                prev_t = t;
            }
            (penumbra_px, max_adj_step)
        };

        let (pen_hard, step_hard) = count_penumbra_and_max_step(&rgba_hard);
        let (pen_2c_pcf, step_2c_pcf) = count_penumbra_and_max_step(&rgba_2c);
        let (pen_1c_pcf, _) = count_penumbra_and_max_step(&rgba_1c);
        assert_eq!(pen_hard, 0);
        assert!(step_hard > 0.90);
        assert!(pen_2c_pcf >= 1 && step_2c_pcf < step_hard - 0.15);
        assert!(pen_1c_pcf > pen_2c_pcf);

        world.spawn((DirectionalLight::from_angles(270.0, 55.0)
            .with_color(Vec3::new(0.65, 0.78, 1.0))
            .with_intensity(0.45)
            .with_shadows(false),));
        res.insert(two_cfg);
        let (_st_fill, s3d_fill, _sb_fill, rgba_fill, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d_fill.shadow_passes, 2);
        let umbra_no_fill =
            luma_linear(pixel_at(&rgba_2c, vp_size.x, p_pbr_umbra.0, p_pbr_umbra.1));
        let umbra_with_fill = luma_linear(pixel_at(
            &rgba_fill,
            vp_size.x,
            p_pbr_umbra.0,
            p_pbr_umbra.1,
        ));
        assert!(umbra_with_fill > umbra_no_fill + 0.04);
        assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part B (Mutant 1c): Upstream Vertex Pancaking (`clip.z < -0.25` -> `0.0`) for BOTH
    //     `vs_shadow_opaque` AND `vs_shadow_mask` at `depth_padding = 4.0 m` floor ---
    {
        // Zenith sun (`L_yup = (0, 1, 0)`): any caster at `(x, y = 26.0 m, z)` projects straight
        // down onto `(x, 0.0, z)`! With `max_distance = 10.0, depth_padding = 4.0, z_snap_quantum = 0.5`,
        // `z_max_light` is `~11 m`, so `y = 26.0 m` has un-pancaked `clip.z < -0.75 << -0.25`!
        let zenith_sun = DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0)).with_intensity(1.40);
        let sky = SkyLight::new(Vec3::new(0.22, 0.30, 0.45), Vec3::new(0.14, 0.14, 0.14))
            .with_intensity(0.38);

        let mut frame_rgba = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            for x in 0..32u32 {
                let border = !(8..24).contains(&x) || !(8..24).contains(&y);
                frame_rgba.extend_from_slice(&if border {
                    [230, 170, 90, 255]
                } else {
                    [0, 0, 0, 0]
                });
            }
        }
        let frame_tex = assets.insert(ImageAsset {
            width: 32,
            height: 32,
            rgba8: frame_rgba,
        });

        let floor_h = assets.insert(plane(Vec2::new(8.0, 8.0)));
        let floor_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(230, 228, 224, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        });
        let opaque_slab_h = assets.insert(box_mesh(Vec3::new(1.3, 0.2, 1.3)));
        let opaque_mat = assets.insert(StandardMaterial3d::default());
        let mask_slab_h = assets.insert(plane(Vec2::new(1.8, 1.8)));
        let mask_mat = assets.insert(StandardMaterial3d {
            base_color: Color::WHITE,
            base_color_texture: Some(frame_tex),
            alpha_mode: AlphaMode3d::Mask(0.5),
            double_sided: true,
            ..StandardMaterial3d::default()
        });

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 45.0f32.to_radians(),
                near: 0.2,
                far: 20.0,
            },
            ..Camera3d::default()
        };
        let cam_tf =
            transform_looking_at(Vec3::new(0.0, 4.8, 2.2), Vec3::new(0.0, 0.0, 0.0), -Vec3::Z);

        let mut pancake_cfg = DirectionalShadowSettings3d::one_cascade()
            .with_resolution(512)
            .with_max_distance(10.0)
            .with_depth_padding(4.0);
        pancake_cfg.config.z_snap_quantum = 0.5;

        let plan = compute_stabilized_directional_cascades(
            &cam,
            &cam_tf,
            vp_size.x as f32 / vp_size.y as f32,
            Vec3::Y,
            &pancake_cfg.config,
        )
        .unwrap();
        let (_, unpancaked_z_opaque) =
            plan.cascades[0].project_world_to_tile_texel(Vec3::new(-1.2, 26.0, 0.0), 512);
        let (_, unpancaked_z_mask) =
            plan.cascades[0].project_world_to_tile_texel(Vec3::new(1.2, 26.0, 0.0), 512);
        assert!(
            unpancaked_z_opaque < -0.25 && unpancaked_z_mask < -0.25,
            "Upstream casters must sit well behind ortho near plane (clip.z < -0.25): opaque={unpancaked_z_opaque}, mask={unpancaked_z_mask}"
        );

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        world.spawn((zenith_sun,));
        world.spawn((Transform::IDENTITY, Mesh3d::single(floor_h, floor_mat)));
        world.spawn((
            Transform::from_xyz(-1.2, 26.0, 0.0),
            Mesh3d::single(opaque_slab_h, opaque_mat),
        ));
        world.spawn((
            Transform::from_xyz(1.2, 26.0, 0.0),
            Mesh3d::single(mask_slab_h, mask_mat),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(assets);
        res.insert(sky);
        res.insert(LookSettings {
            quality: LookQuality::High,
            lighting: LightingSettings {
                enabled: true,
                ..LightingSettings::default()
            },
            ..LookSettings::default()
        });
        res.insert(LightReference::new(&zenith_sun, sky));
        res.insert(pancake_cfg);

        let (_st, s3d, _sb, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
        assert_eq!(s3d.shadow_passes, 1);

        let p_lit = world_to_pixel(Vec3::new(0.0, 0.0, -1.5), &cam, &cam_tf, vp_size).unwrap();
        let p_opaque_umb =
            world_to_pixel(Vec3::new(-1.2, 0.0, 0.0), &cam, &cam_tf, vp_size).unwrap();
        let p_mask_frame =
            world_to_pixel(Vec3::new(1.2, 0.0, -0.72), &cam, &cam_tf, vp_size).unwrap();
        let p_mask_hole = world_to_pixel(Vec3::new(1.2, 0.0, 0.0), &cam, &cam_tf, vp_size).unwrap();

        let l_lit = luma_linear(pixel_at(&rgba, vp_size.x, p_lit.0, p_lit.1));
        let l_op = luma_linear(pixel_at(&rgba, vp_size.x, p_opaque_umb.0, p_opaque_umb.1));
        let l_mf = luma_linear(pixel_at(&rgba, vp_size.x, p_mask_frame.0, p_mask_frame.1));
        let l_mh = luma_linear(pixel_at(&rgba, vp_size.x, p_mask_hole.0, p_mask_hole.1));

        assert!(
            l_op < l_lit * 0.45,
            "vs_shadow_opaque pancaking failed (clip.z={unpancaked_z_opaque:.3}): umbra={l_op:.4} vs lit={l_lit:.4}"
        );
        assert!(
            l_mf < l_lit * 0.45 && l_mh > l_lit * 0.90,
            "vs_shadow_mask pancaking failed (clip.z={unpancaked_z_mask:.3}): frame={l_mf:.4}, hole={l_mh:.4}, lit={l_lit:.4}"
        );
        assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part C (Mutant 1d): Cascade-0 / Cascade-1 Seam Guard (`u = 0.5-` vs `u = 0.5+`) ---
    {
        // Wide-FOV camera (`fov_y = 78°`, `aspect = 2.0`, `320x160`) looking `-Z` from `(0, 3.0, 0)`
        // so the frustum slice bounding sphere at `z = split_0` touches the four visible frustum
        // corners `(±hx, ±hy, -split_0)`. Aligning `L_yup = (-hy, +hx, 0).normalize()` orients
        // `x_axis` straight toward the bottom-left visible frustum corner `(-hx, -hy, 0)`, placing
        // that visible receiver pixel right at Cascade 0's right border (`u -> 0.5-`), while a huge
        // far caster on the opposite side of Cascade 1 fills Cascade 1's leftmost texels (`u -> 0.5+`)!
        let seam_size = UVec2::new(320, 160);
        let seam_vp = viewport_for(seam_size, Color::from_rgba8(14, 18, 28, 255));
        let fov_y = 78.0f32.to_radians();
        let aspect = 2.0f32;
        let tan_half_y = (0.5 * fov_y).tan();
        let dir_yup = Vec3::new(-tan_half_y, tan_half_y * aspect, 0.0).normalize();
        // `xyh_to_yup(X, Y, H) = (X, H, Y)`, so `yup_to_xyh(x, y, z) = (x, z, y)`:
        let sun =
            DirectionalLight::new(Vec3::new(dir_yup.x, dir_yup.z, dir_yup.y)).with_intensity(1.35);
        let sky = SkyLight::new(Vec3::new(0.24, 0.34, 0.50), Vec3::new(0.16, 0.16, 0.16))
            .with_intensity(0.45);

        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: fov_y,
                near: 0.2,
                far: 45.0,
            },
            ..Camera3d::default()
        };
        // `Transform::IDENTITY` ensures `c_world = (0, 0, -c_view_z)`, so `x_axis · c_world == 0`
        // and `snapped_x == 0` identically, placing the bottom-left pixel `(0, 159)` at `split_0`
        // within `< 0.75` texels of Cascade 0's `u = 0.5-` seam whenever `GUARD_TEXELS = 0`!
        let cam_tf = Transform::IDENTITY;
        let seam_cfg = DirectionalShadowSettings3d::two_cascades()
            .with_resolution(256)
            .with_max_distance(24.0)
            .with_normal_bias_texels(0.0);

        let plan = compute_stabilized_directional_cascades_with_limit(
            &cam,
            &cam_tf,
            aspect,
            dir_yup,
            &seam_cfg.config,
            renderer.gpu().device.limits().max_texture_dimension_2d,
        )
        .unwrap();
        let split_0 = plan.cascades[0].split_far;

        // Unproject bottom-left corner pixel `(0, 159)` (`cursor = (0.5, 159.5)`) out to
        // `view_depth = 0.999 * split_0 <= split_0` (`u_tile_c0 -> 1.0-`, `u_atlas -> 0.5-`)!
        let corner_ray = cam.screen_to_ray(&cam_tf, Vec2::new(0.5, 159.5), seam_size.as_vec2());
        let t_corner = (-0.9985 * split_0 - corner_ray.origin.z) / corner_ray.direction.z;
        let seam_receiver_pos = corner_ray.point_at(t_corner);

        // Match the exact atlas `v` row (`ndc_y`) of `seam_receiver_pos` on Cascade 1's leftmost
        // column (`ndc_x_c1 = -0.985`, `u_atlas = 0.5+`, `ndc_z_c1 = 0.08` shallow caster depth) —
        // > 20 metres away on the opposite side of the scene!
        let (seam_texel_c0, _) = plan.cascades[0]
            .project_world_to_tile_texel(seam_receiver_pos, plan.cascade_resolution);
        let ndc_y_match = 1.0 - 2.0 * (seam_texel_c0.y / (plan.cascade_resolution.max(1) as f32));
        let inv_c1 = plan.cascades[1].view_proj.inverse();
        let c1_left_h = inv_c1 * Vec4::new(-0.985, ndc_y_match, 0.08, 1.0);
        let c1_left_world = c1_left_h.truncate() / c1_left_h.w;
        assert!(
            (c1_left_world - seam_receiver_pos).length() > 15.0,
            "Cascade 1 left-edge caster {c1_left_world:?} must be >15 m from Cascade 0 right-edge receiver {seam_receiver_pos:?}"
        );

        let recv_card = assets.insert(plane(Vec2::new(0.8, 0.8)));
        let recv_rot = Quat::from_rotation_arc(Vec3::Y, (Vec3::Z + dir_yup).normalize());
        let recv_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(232, 230, 226, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.25,
                rim_strength: 0.0,
            },
            double_sided: true,
            ..StandardMaterial3d::default()
        });
        let c1_blocker = assets.insert(box_mesh(Vec3::splat(8.0)));

        let mut recv_mesh3d = Mesh3d::single(recv_card, recv_mat.clone());
        recv_mesh3d.cast_shadows = false;

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        world.spawn((sun,));
        world.spawn((
            Transform {
                position: seam_receiver_pos,
                rotation: recv_rot,
                scale: Vec3::ONE,
            },
            recv_mesh3d,
        ));
        world.spawn((
            Transform::from_xyz(c1_left_world.x, c1_left_world.y, c1_left_world.z),
            Mesh3d::single(c1_blocker, recv_mat),
        ));

        let mut res = Resources::new();
        res.insert(seam_vp);
        res.insert(assets);
        res.insert(sky);
        res.insert(LookSettings {
            quality: LookQuality::High,
            lighting: LightingSettings {
                enabled: true,
                ..LightingSettings::default()
            },
            ..LookSettings::default()
        });
        res.insert(LightReference::new(&sun, sky));

        res.insert(DirectionalShadowSettings3d::disabled());
        let (_st0, _s3d0, _sb0, rgba_off, _) =
            render_external(&mut renderer, &world, &res, seam_size, true);

        res.insert(seam_cfg);
        let (_st1, s3d1, _sb1, rgba_on, _) =
            render_external(&mut renderer, &world, &res, seam_size, true);
        assert_eq!(s3d1.shadow_passes, 2);

        let px_off = pixel_at(&rgba_off, seam_size.x, 0, 159);
        let px_on = pixel_at(&rgba_on, seam_size.x, 0, 159);
        assert!(
            luma_linear(px_off) > 0.35,
            "Seam receiver card must be brightly lit at pixel (0, 159), got {px_off:?}"
        );
        assert!(
            max_channel_abs_diff(px_on, px_off) <= 3,
            "Cascade 0 -> Cascade 1 PCF seam bleed detected at (0, 159): on={px_on:?} vs off={px_off:?}"
        );
        assets = res.remove::<AssetServer>().unwrap();

        // Nit 3 (`m2a`): Catch `SHADOW_CASCADE_GUARD_TEXELS = 0.0` even when `uv_inset = 1.5 / S`
        // is kept AND even on unpinned adapters where the 3D golden is skipped!
        // With `guard = 0` and `uv_inset = 1.5 / S`, visible pixels in the outer `1.5..2.0` texels
        // of Cascade 0's frustum slice sphere clamp inward to tile texel `S - 1.5` (`254.5`),
        // smearing an inner boundary caster's shadow outward onto unoccluded corner pixels.
        let guard_size = UVec2::new(640, 320);
        let guard_vp = viewport_for(guard_size, Color::from_rgba8(14, 18, 28, 255));
        let (x_ax_d, y_ax_d, z_ax_d) = build_world_origin_light_basis(dir_yup);
        let x_ax = Vec3::new(x_ax_d.x as f32, x_ax_d.y as f32, x_ax_d.z as f32);
        let y_ax = Vec3::new(y_ax_d.x as f32, y_ax_d.y as f32, y_ax_d.z as f32);
        let z_ax = Vec3::new(z_ax_d.x as f32, z_ax_d.y as f32, z_ax_d.z as f32);
        let light_rot = Quat::from_mat3(&Mat3::from_cols(x_ax, y_ax, z_ax)).normalize();

        let r_s = plan.cascades[0].sphere_radius;
        let corner_ray_hi = cam.screen_to_ray(&cam_tf, Vec2::new(0.5, 319.5), guard_size.as_vec2());
        let t_corner_hi = (-0.9994 * split_0 - corner_ray_hi.origin.z) / corner_ray_hi.direction.z;
        let boundary_recv_pos = corner_ray_hi.point_at(t_corner_hi);
        let recv_x_l = x_ax.dot(boundary_recv_pos);
        let recv_y_l = y_ax.dot(boundary_recv_pos);
        let recv_z_l = z_ax.dot(boundary_recv_pos);
        assert!(
            recv_x_l >= 0.995 * r_s,
            "Corner receiver must sit near frustum-slice sphere boundary: x_L={recv_x_l} vs r_s={r_s}"
        );

        let pbr_card_h = assets.insert(plane(Vec2::new(0.8, 0.8)));
        let pbr_card_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(236, 234, 228, 255),
            metallic: 0.0,
            roughness: 0.90,
            shading_model: ShadingModel3d::Pbr,
            double_sided: true,
            ..StandardMaterial3d::default()
        });
        let caster_min_xl = 0.920 * r_s;
        let caster_max_xl_pcf = 0.9825 * r_s;
        let caster_w = caster_max_xl_pcf - caster_min_xl;
        let boundary_caster_h = assets.insert(box_mesh(Vec3::new(caster_w, 4.0, 0.4)));
        let boundary_caster_mat = assets.insert(StandardMaterial3d::default());

        let mut pbr_recv_m3d = Mesh3d::single(pbr_card_h, pbr_card_mat);
        pbr_recv_m3d.cast_shadows = false;

        let caster_pos_for_upper_xl = |upper_xl: f32| -> Vec3 {
            let center_xl = upper_xl - 0.5 * caster_w;
            x_ax * center_xl + y_ax * recv_y_l + z_ax * (recv_z_l + 6.0)
        };

        let mut g_world = World::new();
        g_world.spawn((cam.clone(), cam_tf));
        g_world.spawn((sun,));
        g_world.spawn((
            Transform {
                position: boundary_recv_pos,
                rotation: recv_rot,
                scale: Vec3::ONE,
            },
            pbr_recv_m3d,
        ));
        let boundary_caster_entity = g_world.spawn((
            Transform {
                position: caster_pos_for_upper_xl(caster_max_xl_pcf),
                rotation: light_rot,
                scale: Vec3::ONE,
            },
            Mesh3d::single(boundary_caster_h, boundary_caster_mat),
        ));

        let mut g_res = Resources::new();
        g_res.insert(guard_vp);
        g_res.insert(assets);
        g_res.insert(
            SkyLight::new(Vec3::new(0.10, 0.14, 0.22), Vec3::new(0.06, 0.06, 0.06))
                .with_intensity(0.20),
        );

        g_res.insert(DirectionalShadowSettings3d::disabled());
        let (_, _, _, g_rgba_off, _) =
            render_external(&mut renderer, &g_world, &g_res, guard_size, true);
        let g_px_off = pixel_at(&g_rgba_off, guard_size.x, 0, 319);
        assert!(
            luma_linear(g_px_off) > 0.30,
            "Boundary guard receiver card must be brightly lit at (0, 319), got {g_px_off:?}"
        );

        // (i) 3x3 PCF with caster upper edge at `0.9825 * r_s`: unoccluded under `GUARD = 2.5`
        //     (`texel 251.30 < 251.56`), smeared inward onto `clamped_center = 254.50` under `GUARD = 0.0`!
        g_res.insert(seam_cfg);
        let (_, _, _, g_rgba_pcf, _) =
            render_external(&mut renderer, &g_world, &g_res, guard_size, true);
        let g_px_pcf = pixel_at(&g_rgba_pcf, guard_size.x, 0, 319);
        assert!(
            max_channel_abs_diff(g_px_pcf, g_px_off) <= 3,
            "Cascade-0 boundary inward UV-clamp shadow smear (m2a, 3x3 PCF) at (0, 319): on={g_px_pcf:?} vs off={g_px_off:?}"
        );

        // (ii) 1-tap (`pcf_3x3 = false`) with caster upper edge at `0.9900 * r_s`: unoccluded at
        //      texel `253.5` under `GUARD = 2.5` (`caster <= 252.25`), full umbra at clamped texel
        //      `254.5` under `GUARD = 0.0` (`caster >= 254.72`)!
        {
            let mut tr = g_world
                .get::<&mut Transform>(boundary_caster_entity)
                .unwrap();
            tr.position = caster_pos_for_upper_xl(0.9900 * r_s);
        }
        g_res.insert(seam_cfg.with_pcf_3x3(false));
        let (_, _, _, g_rgba_hard, _) =
            render_external(&mut renderer, &g_world, &g_res, guard_size, true);
        let g_px_hard = pixel_at(&g_rgba_hard, guard_size.x, 0, 319);
        assert!(
            max_channel_abs_diff(g_px_hard, g_px_off) <= 3,
            "Cascade-0 boundary inward UV-clamp shadow smear (m2a, 1-tap) at (0, 319): on={g_px_hard:?} vs off={g_px_off:?}"
        );

        assets = g_res.remove::<AssetServer>().unwrap();
    }

    // --- Part D (Mutant 1e): Grazing-Angle (`14°`) Lit Surface Normal-Offset Bias Isolation Pin ---
    {
        // Zero hardware depth bias (`constant = 0, slope = 0.0`) and zero `receiver_depth_bias_m = 0.0`
        // under a grazing `14°` sun over a coarse `256²` `24 m` cascade: ONLY `normal_bias_texels`
        // prevents massive stair-step self-shadowing stripes across the unoccluded lit ground!
        let grazing_sun = DirectionalLight::from_angles(90.0, 14.0).with_intensity(1.35);
        let sky = SkyLight::new(Vec3::new(0.20, 0.28, 0.42), Vec3::new(0.12, 0.12, 0.12))
            .with_intensity(0.35);
        let ground_h = assets.insert(plane(Vec2::new(16.0, 16.0)));
        let ground_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(232, 230, 224, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        });
        let mask_ground_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(232, 230, 224, 255),
            alpha_mode: AlphaMode3d::Mask(0.5),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        });
        let cam = Camera3d::default();
        let cam_tf =
            transform_looking_at(Vec3::new(0.0, 3.6, 3.8), Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

        let mut world = World::new();
        world.spawn((cam, cam_tf));
        world.spawn((grazing_sun,));
        let ground_entity = world.spawn((
            Transform::IDENTITY,
            Mesh3d::single(ground_h.clone(), ground_mat.clone()),
        ));

        let mut res = Resources::new();
        res.insert(vp.clone());
        res.insert(assets);
        res.insert(sky);
        res.insert(LookSettings {
            quality: LookQuality::High,
            lighting: LightingSettings {
                enabled: true,
                ..LightingSettings::default()
            },
            ..LookSettings::default()
        });
        res.insert(LightReference::new(&grazing_sun, sky));

        res.insert(DirectionalShadowSettings3d::disabled());
        let (_, _, _, rgba_off, _) = render_external(&mut renderer, &world, &res, vp_size, true);

        let max_ground_acne_diff = |rgba_img: &[u8]| -> u8 {
            let mut worst = 0u8;
            for py in 72..108 {
                for px in 80..160 {
                    let d = max_channel_abs_diff(
                        pixel_at(rgba_img, vp_size.x, px, py),
                        pixel_at(&rgba_off, vp_size.x, px, py),
                    );
                    worst = worst.max(d);
                }
            }
            worst
        };

        // Condition 3 (`N8`): 3-step hardware-bias round-trip positive control on the shared
        // `Renderer` (whose `shadow_pipelines` were compiled with `(2, 1.75)` in Parts A–C!)
        // with `normal_bias_texels = 0.0` and `receiver_depth_bias_m = 0.0`:
        // 1) `(0, 0.0)` -> grazing `14°` self-shadow acne MUST appear (`>= 25` LSBs).
        // 2) `(16, 12.0)` -> hardware depth bias alone MUST clear self-shadow acne (`<= 3` LSBs).
        // 3) `(0, 0.0)` -> self-shadow acne MUST return (`>= 25` LSBs), leaving the pipeline at
        //    verified zero hardware bias before the `normal_bias_texels` isolation loop!
        let zero_bias_base = DirectionalShadowSettings3d::one_cascade()
            .with_resolution(256)
            .with_max_distance(24.0)
            .with_pcf_3x3(false)
            .with_receiver_depth_bias_m(0.0)
            .with_normal_bias_texels(0.0);

        res.insert(zero_bias_base.with_hardware_depth_bias(0, 0.0));
        let (_, _, _, rgba_hw_zero_1, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let acne_zero_1 = max_ground_acne_diff(&rgba_hw_zero_1);
        assert!(
            acne_zero_1 >= 25,
            "Zero hardware/normal/receiver bias at 14° grazing angle must exhibit >= 25 LSB self-shadow acne (got {acne_zero_1})"
        );

        res.insert(zero_bias_base.with_hardware_depth_bias(16, 12.0));
        let (_, _, _, rgba_hw_high, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let acne_hw_high = max_ground_acne_diff(&rgba_hw_high);
        assert!(
            acne_hw_high <= 3,
            "High hardware depth bias (16, 12.0) alone must clear grazing 14° self-shadow acne (got {acne_hw_high} LSBs)"
        );

        res.insert(zero_bias_base.with_hardware_depth_bias(0, 0.0));
        let (_, _, _, rgba_hw_zero_2, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let acne_zero_2 = max_ground_acne_diff(&rgba_hw_zero_2);
        assert!(
            acne_zero_2 >= 25,
            "Reverting hardware depth bias to (0, 0.0) must restore >= 25 LSB grazing self-shadow acne (got {acne_zero_2})"
        );

        // #2147 Should: Repeat the exact `(0, 0.0) -> (16, 12.0) -> (0, 0.0)` hardware-bias
        // round-trip on an `AlphaMode3d::Mask(0.5)` ground plane (after pre-warming `mask_pipelines`
        // at `(2, 1.75)`) so a mutant that only resets `opaque_pipelines` fails immediately!
        {
            let mut m3d = world.get::<&mut Mesh3d>(ground_entity).unwrap();
            *m3d = Mesh3d::single(ground_h.clone(), mask_ground_mat);
        }
        res.insert(zero_bias_base.with_hardware_depth_bias(2, 1.75));
        let (_, s3d_mask_warm, _, _, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        assert!(s3d_mask_warm.shadow_pipeline_variants_compiled >= 1);

        res.insert(zero_bias_base.with_hardware_depth_bias(0, 0.0));
        let (_, _, _, rgba_mask_zero_1, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let mask_acne_zero_1 = max_ground_acne_diff(&rgba_mask_zero_1);
        assert!(
            mask_acne_zero_1 >= 25,
            "Mask(0.5) zero hardware/normal/receiver bias at 14° grazing angle must exhibit >= 25 LSB self-shadow acne (got {mask_acne_zero_1})"
        );

        res.insert(zero_bias_base.with_hardware_depth_bias(16, 12.0));
        let (_, _, _, rgba_mask_high, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let mask_acne_high = max_ground_acne_diff(&rgba_mask_high);
        assert!(
            mask_acne_high <= 3,
            "Mask(0.5) high hardware depth bias (16, 12.0) must rebuild mask_pipelines and clear grazing self-shadow acne (got {mask_acne_high} LSBs)"
        );

        res.insert(zero_bias_base.with_hardware_depth_bias(0, 0.0));
        let (_, _, _, rgba_mask_zero_2, _) =
            render_external(&mut renderer, &world, &res, vp_size, true);
        let mask_acne_zero_2 = max_ground_acne_diff(&rgba_mask_zero_2);
        assert!(
            mask_acne_zero_2 >= 25,
            "Mask(0.5) reverting hardware depth bias to (0, 0.0) must rebuild mask_pipelines and restore >= 25 LSB grazing acne (got {mask_acne_zero_2})"
        );

        {
            let mut m3d = world.get::<&mut Mesh3d>(ground_entity).unwrap();
            *m3d = Mesh3d::single(ground_h, ground_mat);
        }

        for (pcf, nbias) in [(false, 1.35f32), (true, 2.75f32)] {
            res.insert(
                DirectionalShadowSettings3d::one_cascade()
                    .with_resolution(256)
                    .with_max_distance(24.0)
                    .with_pcf_3x3(pcf)
                    .with_receiver_depth_bias_m(0.0)
                    .with_hardware_depth_bias(0, 0.0)
                    .with_normal_bias_texels(nbias),
            );
            let (_, _, _, rgba_on, _) = render_external(&mut renderer, &world, &res, vp_size, true);
            let worst_diff = max_ground_acne_diff(&rgba_on);
            assert!(
                worst_diff <= 3,
                "Grazing 14° normal-offset bias pin failed (pcf={pcf}, normal_bias={nbias}): max self-shadow acne delta = {worst_diff} LSBs"
            );
        }
        assets = res.remove::<AssetServer>().unwrap();
    }

    // --- Part E (Item 4 + Nit 10): `6 cm` Low Plate @ `depth_padding = 200 m` & Final-10% Distance Fade ---
    {
        let sun = DirectionalLight::from_angles(90.0, 55.0).with_intensity(1.35);
        let sky = SkyLight::new(Vec3::new(0.22, 0.32, 0.48), Vec3::new(0.14, 0.14, 0.14))
            .with_intensity(0.38);
        let ground_h = assets.insert(plane(Vec2::new(18.0, 36.0)));
        let ground_mat = assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(230, 228, 224, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        });
        // Thin `0.80 m x 0.01 m x 1.6 m` plate hovering just `6 cm` (`y = 0.06 m`) above `y = 0.0`
        // at `x = +0.42` (`x in [+0.02, +0.82]`), casting its `55°` shadow onto `x in [-0.025, +0.775]`.
        // From camera `(-2.0, 1.2, 0.0)`, the ray to `(0.08, 0.0, -4.5)` passes `y = 0.065` at
        // `x = -0.033 < +0.02` (unobstructed!) while landing `10.5 cm` (`~6` texels) deep inside umbra!
        let part_e_size = UVec2::new(640, 360);
        let part_e_vp = viewport_for(part_e_size, Color::from_rgba8(14, 18, 28, 255));
        let low_plate_h = assets.insert(box_mesh(Vec3::new(0.80, 0.01, 1.6)));
        // Nit 4 (#2129) + #2147 Pin (a): Second `10 cm` low plate in Cascade 1 (`x in [+2.62, +3.82]`,
        // `z in [-10.80, -8.40]`, centered at `(+3.22, 0.10, -9.60)`, well past Cascade 0's `~4.0 m`
        // split and `< 14.4 m` fade start, unobstructed by `fade_wall_h` at `x = +0.80, z in [-21, -11]`).
        // From camera `(-2.0, 1.2, 0)` looking `-Z`, the ray to `(+2.80, 0.0, -9.60)` passes
        // `y in [0.095, 0.105]` at `x in [+2.40, +2.44] < +2.62` (completely West of the plate!)
        // while landing deep inside its Cascade-1 umbra!
        let low_plate_c1_h = assets.insert(box_mesh(Vec3::new(1.20, 0.01, 2.40)));
        // Long shadow wall along `-Z` (`z in [-11.0, -21.0]`) at `x = 0.8` casting umbra across `x = -0.5`!
        let fade_wall_h = assets.insert(box_mesh(Vec3::new(0.4, 2.6, 10.0)));
        let caster_mat = assets.insert(StandardMaterial3d::default());

        // Camera at `(-2.0, 1.2, 0)` looking horizontal `-Z` (`Quat::IDENTITY`) so `view_depth == -world_pos.z`!
        let cam = Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 52.0f32.to_radians(),
                near: 0.2,
                far: 40.0,
            },
            ..Camera3d::default()
        };
        let cam_tf = Transform::from_xyz(-2.0, 1.2, 0.0);

        let mut world = World::new();
        world.spawn((cam.clone(), cam_tf));
        world.spawn((sun,));
        world.spawn((
            Transform::from_xyz(-1.0, 0.0, -14.0),
            Mesh3d::single(ground_h, ground_mat),
        ));
        world.spawn((
            Transform::from_xyz(0.42, 0.06, -2.8),
            Mesh3d::single(low_plate_h, caster_mat.clone()),
        ));
        let c1_plate_entity = world.spawn((
            Transform::from_xyz(3.22, 0.10, -9.60),
            Mesh3d::single(low_plate_c1_h, caster_mat.clone()),
        ));
        world.spawn((
            Transform::from_xyz(0.80, 1.3, -16.0),
            Mesh3d::single(fade_wall_h, caster_mat),
        ));

        let mut res = Resources::new();
        res.insert(part_e_vp);
        res.insert(assets);
        res.insert(sky);
        res.insert(LookSettings {
            quality: LookQuality::High,
            lighting: LightingSettings {
                enabled: true,
                ..LightingSettings::default()
            },
            ..LookSettings::default()
        });
        res.insert(LightReference::new(&sun, sky));
        // `max_distance = 16.0` -> fade band is `[14.4 m, 16.0 m]`, `depth_padding = 200.0 m`!
        let part_e_cfg = DirectionalShadowSettings3d::two_cascades()
            .with_resolution(512)
            .with_max_distance(16.0)
            .with_depth_padding(200.0);
        let plan_e = compute_stabilized_directional_cascades(
            &cam,
            &cam_tf,
            part_e_size.x as f32 / part_e_size.y as f32,
            Vec3::new(55.0f32.to_radians().cos(), 55.0f32.to_radians().sin(), 0.0),
            &part_e_cfg.config,
        )
        .unwrap();
        assert!(
            plan_e.cascades[0].split_far < 6.0,
            "Expected z = -9.6 plate umbra to sit deep inside Cascade 1 (split_0 = {})",
            plan_e.cascades[0].split_far
        );
        res.insert(part_e_cfg);

        let (_, s3d, _, rgba, _) = render_external(&mut renderer, &world, &res, part_e_size, true);
        assert_eq!(s3d.shadow_passes, 2);

        let p_lit = world_to_pixel(Vec3::new(-3.2, 0.0, -2.8), &cam, &cam_tf, part_e_size).unwrap();
        let p_plate_umb =
            world_to_pixel(Vec3::new(0.08, 0.0, -2.8), &cam, &cam_tf, part_e_size).unwrap();
        let p_lit_c1 =
            world_to_pixel(Vec3::new(-4.8, 0.0, -9.6), &cam, &cam_tf, part_e_size).unwrap();

        let p_plate_c1_umb =
            world_to_pixel(Vec3::new(2.80, 0.0, -9.60), &cam, &cam_tf, part_e_size).unwrap();
        {
            let ray = cam.screen_to_ray(
                &cam_tf,
                Vec2::new(p_plate_c1_umb.0 as f32 + 0.5, p_plate_c1_umb.1 as f32 + 0.5),
                part_e_size.as_vec2(),
            );
            let t_095 = (0.095 - ray.origin.y) / ray.direction.y;
            assert!(
                ray.point_at(t_095).x < 2.61,
                "Camera ray must clear West lip (x=2.62) of Cascade-1 10 cm plate"
            );
        }

        let p_fade_full =
            world_to_pixel(Vec3::new(-0.5, 0.0, -12.5), &cam, &cam_tf, part_e_size).unwrap();
        let p_fade_mid =
            world_to_pixel(Vec3::new(-0.5, 0.0, -15.2), &cam, &cam_tf, part_e_size).unwrap();
        let p_fade_beyond =
            world_to_pixel(Vec3::new(-0.5, 0.0, -17.2), &cam, &cam_tf, part_e_size).unwrap();

        let l_lit = luma_linear(pixel_at(&rgba, part_e_size.x, p_lit.0, p_lit.1));
        let l_plate = luma_linear(pixel_at(&rgba, part_e_size.x, p_plate_umb.0, p_plate_umb.1));
        let l_lit_c1 = luma_linear(pixel_at(&rgba, part_e_size.x, p_lit_c1.0, p_lit_c1.1));
        let l_plate_c1 = luma_linear(pixel_at(
            &rgba,
            part_e_size.x,
            p_plate_c1_umb.0,
            p_plate_c1_umb.1,
        ));
        let l_full = luma_linear(pixel_at(&rgba, part_e_size.x, p_fade_full.0, p_fade_full.1));
        let l_mid = luma_linear(pixel_at(&rgba, part_e_size.x, p_fade_mid.0, p_fade_mid.1));
        let l_beyond = luma_linear(pixel_at(
            &rgba,
            part_e_size.x,
            p_fade_beyond.0,
            p_fade_beyond.1,
        ));

        assert!(
            l_plate < l_lit * 0.45,
            "Cascade-0 6 cm low plate must still cast crisp shadow at depth_padding=200 m: plate_shadow={l_plate:.4} vs lit={l_lit:.4}"
        );
        assert!(
            (l_lit_c1 - l_lit).abs() < 0.02,
            "Unoccluded Cascade-1 ground must remain clean (no self-shadow acne): lit_c1={l_lit_c1:.4} vs lit={l_lit:.4}"
        );
        assert!(
            l_plate_c1 < l_lit_c1 * 0.45,
            "Cascade-1 10 cm low plate must cast crisp shadow at depth_padding=200 m: plate_c1={l_plate_c1:.4} vs lit_c1={l_lit_c1:.4}"
        );
        assert!(
            l_full < l_lit * 0.45,
            "view_depth=12.5 (< 0.9*16=14.4) must have full shadow strength: {l_full:.4} vs {l_lit:.4}"
        );
        assert!(
            l_mid > l_full + 0.20 * (l_lit - l_full) && l_mid < l_lit - 0.20 * (l_lit - l_full),
            "view_depth=15.2 (midpoint of [14.4, 16.0] fade band) must fade smoothly: full={l_full:.4}, mid={l_mid:.4}, lit={l_lit:.4}"
        );
        assert!(
            (l_beyond - l_lit).abs() < 0.02,
            "view_depth=17.2 (> max_distance=16.0) must fade cleanly to unoccluded lit: beyond={l_beyond:.4} vs lit={l_lit:.4}"
        );

        // #2147 Pin (a): Non-golden Cascade-1 `receiver_depth_bias_m` wiring pin:
        // Raising `receiver_depth_bias_m` from `0.015 m` to `0.30 m` suppresses the `10 cm`
        // Cascade-1 low-plate shadow (`(l_plate_c1_hi - l_lit_c1_hi).abs() < 0.03`) while the
        // tall `2.6 m` Cascade-1 caster at `p_fade_full` still casts a full crisp shadow!
        res.insert(part_e_cfg.with_receiver_depth_bias_m(0.30));
        let (_, s3d_hi_bias, _, rgba_hi_bias, _) =
            render_external(&mut renderer, &world, &res, part_e_size, true);
        assert_eq!(s3d_hi_bias.shadow_passes, 2);
        let l_lit_c1_hi = luma_linear(pixel_at(
            &rgba_hi_bias,
            part_e_size.x,
            p_lit_c1.0,
            p_lit_c1.1,
        ));
        let l_plate_c1_hi = luma_linear(pixel_at(
            &rgba_hi_bias,
            part_e_size.x,
            p_plate_c1_umb.0,
            p_plate_c1_umb.1,
        ));
        let l_full_hi = luma_linear(pixel_at(
            &rgba_hi_bias,
            part_e_size.x,
            p_fade_full.0,
            p_fade_full.1,
        ));
        assert!(
            (l_plate_c1_hi - l_lit_c1_hi).abs() < 0.03,
            "Cascade-1 receiver_depth_bias_m=0.30 must suppress 10 cm plate shadow: plate_hi={l_plate_c1_hi:.4} vs lit_c1_hi={l_lit_c1_hi:.4}"
        );
        assert!(
            l_full_hi < l_lit_c1_hi * 0.45,
            "Tall 2.6 m Cascade-1 caster must still cast crisp shadow at receiver_depth_bias_m=0.30: full_hi={l_full_hi:.4} vs lit_c1_hi={l_lit_c1_hi:.4}"
        );

        // #2169 Item 8 (`C1-from-C0` Cascade-1 receiver-bias mutant kill):
        // At `depth_padding = 4.0` and `max_distance = 32.0`, `span_c1 / span_c0 >= 2.2`
        // (`ndc_bias_c0 / ndc_bias_c1 ≈ 2.86`). With hardware & normal bias zeroed
        // (`with_hardware_depth_bias(0, 0.0)`, `normal_bias_texels = 0.0`),
        // `receiver_depth_bias_m = 0.12`, and the Cascade-1 plate raised to `y = 0.22 m` (`55°`
        // top-face slant depth `0.225 / sin(55°) = 0.275 m`), true Cascade-1 bias (`0.12 m << 0.275 m`
        // across all `3x3` PCF taps) casts a crisp dark shadow, whereas copying Cascade-0's NDC bias
        // into Cascade 1 (`0.12 * 2.86 = 0.343 m > 0.275 m`) erases it completely!
        {
            let mut tr_c1 = world.get::<&mut Transform>(c1_plate_entity).unwrap();
            tr_c1.position.y = 0.22;
        }
        let c1_ratio_cfg = DirectionalShadowSettings3d::two_cascades()
            .with_resolution(512)
            .with_max_distance(32.0)
            .with_depth_padding(4.0)
            .with_hardware_depth_bias(0, 0.0)
            .with_normal_bias_texels(0.0)
            .with_receiver_depth_bias_m(0.12);
        let plan_ratio = compute_stabilized_directional_cascades(
            &cam,
            &cam_tf,
            part_e_size.x as f32 / part_e_size.y as f32,
            Vec3::new(55.0f32.to_radians().cos(), 55.0f32.to_radians().sin(), 0.0),
            &c1_ratio_cfg.config,
        )
        .unwrap();
        let bias_ratio_c0_over_c1 = plan_ratio.cascades[0].receiver_depth_bias_ndc
            / plan_ratio.cascades[1].receiver_depth_bias_ndc.max(1e-9);
        assert!(
            bias_ratio_c0_over_c1 >= 2.2,
            "Expected span_c1 / span_c0 >= 2.2 at depth_padding=4.0, max_distance=32.0; got {bias_ratio_c0_over_c1:.3}"
        );
        assert!(
            plan_ratio.cascades[0].split_far < 8.0,
            "Expected z=-9.6 plate umbra to remain in Cascade 1 (split_0={})",
            plan_ratio.cascades[0].split_far
        );
        res.insert(c1_ratio_cfg);
        let (_, s3d_ratio, _, rgba_ratio, _) =
            render_external(&mut renderer, &world, &res, part_e_size, true);
        assert_eq!(s3d_ratio.shadow_passes, 2);
        let l_c1_ratio_lit =
            luma_linear(pixel_at(&rgba_ratio, part_e_size.x, p_lit_c1.0, p_lit_c1.1));
        let l_c1_ratio_umb = luma_linear(pixel_at(
            &rgba_ratio,
            part_e_size.x,
            p_plate_c1_umb.0,
            p_plate_c1_umb.1,
        ));
        assert!(
            l_c1_ratio_umb < l_c1_ratio_lit * 0.50,
            "True Cascade-1 receiver_depth_bias_m=0.12 (span ratio {bias_ratio_c0_over_c1:.2}x) must preserve y=0.22m shadow (umb={l_c1_ratio_umb:.4} vs lit={l_c1_ratio_lit:.4}); C1-from-C0 mutant erases it"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. AlphaMode3d::Mask Cutout, 5-Quad Open-Quad Winding/Culling Truth Table (Mutant 1b), & Overrides
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_alpha_mask_cutout_mirrored_cw_glb_and_shadow_caster_override_pins() {
    let gpu = gpu();
    let vp_size = UVec2::new(280, 175);
    let vp = viewport_for(vp_size, Color::from_rgba8(16, 20, 30, 255));
    let mut renderer = Renderer::new(gpu, None, &vp);

    // Sun from due South (`compass azimuth = 180°`, `elevation = 45°`):
    // `L_yup = (0, +1/sqrt(2), +1/sqrt(2))` -> `+Z` open quads face toward `+L`, casting North (`-Z`)!
    let sun = DirectionalLight::from_angles(180.0, 45.0)
        .with_color(Vec3::ONE)
        .with_intensity(1.40);
    let sky = SkyLight::new(Vec3::new(0.22, 0.30, 0.45), Vec3::new(0.14, 0.13, 0.12))
        .with_intensity(0.38);

    let mut assets = AssetServer::new("");

    let mut window_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let is_border = !(7..25).contains(&x) || !(7..25).contains(&y);
            window_rgba.extend_from_slice(&if is_border {
                [216, 158, 82, 255]
            } else {
                [0, 0, 0, 0]
            });
        }
    }
    let window_tex = assets.insert(ImageAsset {
        width: 32,
        height: 32,
        rgba8: window_rgba,
    });

    let floor_mesh = assets.insert(plane(Vec2::new(14.0, 12.0)));
    let floor_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(230, 228, 222, 255),
        shading_model: ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.0,
            rim_strength: 0.0,
        },
        ..StandardMaterial3d::default()
    });

    let cutout_wall_mesh = assets.insert(single_sided_plus_z_open_quad(0.75, 0.75));
    let cutout_wall_mat = assets.insert(StandardMaterial3d {
        base_color: Color::WHITE,
        base_color_texture: Some(window_tex),
        alpha_mode: AlphaMode3d::Mask(0.5),
        double_sided: false,
        shading_model: ShadingModel3d::Pbr,
        ..StandardMaterial3d::default()
    });

    // Mutant 1b: Multi-node `.glb` built from SINGLE-SIDED OPEN QUADS (`0` back faces, `double_sided: false`)!
    // - Node 0 (`SingleMirrorOpenQuadCw` at `x = -1.1, y = 0.70, z = 0.2`): `scale = (-1, 1, 1)` (`det < 0`,
    //   `FrontFace::Cw`, `+Z` normal facing `+L`) -> MUST cast shadow!
    // - Node 1 (`DoubleMirrorOpenQuadCcw` child at local `x = -1.3` -> world `x = +0.2, y = 0.70, z = 0.2`):
    //   `scale = (-1, 1, 1)` under `scale = (-1, 1, 1)` (`det > 0`, `FrontFace::Ccw`, `+Z` normal facing `+L`) -> MUST cast shadow!
    let open_quad_raw = single_sided_plus_z_open_quad(0.45, 0.70);
    let glb_meshes = [GlbMeshEntry::pbr(
        &open_quad_raw,
        Color::from_rgba8(96, 168, 224, 255),
        0.55,
        None,
    )];
    let glb_nodes = [
        GlbNodeEntry::trs(
            "SingleMirrorOpenQuadCw",
            Some(0),
            Transform {
                position: Vec3::new(-1.1, 0.70, 0.2),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(-1.0, 1.0, 1.0),
            },
            vec![1],
        ),
        GlbNodeEntry::trs(
            "DoubleMirrorOpenQuadCcw",
            Some(0),
            Transform {
                position: Vec3::new(-1.3, 0.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(-1.0, 1.0, 1.0),
            },
            vec![],
        ),
    ];
    let glb_bytes = encode_multi_node_glb(&glb_meshes, &glb_nodes, &[0]);
    let glb_scene =
        load_glb_from_bytes(&glb_bytes, &mut assets).expect("decode M4 open-quad mirrored .glb");

    let open_quad_h = assets.insert(single_sided_plus_z_open_quad(0.45, 0.70));
    let single_sided_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(200, 120, 90, 255),
        double_sided: false,
        ..StandardMaterial3d::default()
    });
    let double_sided_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(120, 200, 140, 255),
        double_sided: true,
        ..StandardMaterial3d::default()
    });

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 50.0f32.to_radians(),
            near: 0.2,
            far: 30.0,
        },
        ..Camera3d::default()
    };
    let cam_tf = transform_looking_at(
        Vec3::new(0.0, 7.2, -3.8),
        Vec3::new(0.0, 0.0, -1.2),
        -Vec3::Z,
    );

    let mut world = World::new();
    world.spawn((cam.clone(), cam_tf));
    world.spawn((sun,));
    world.spawn((
        Transform::from_xyz(0.0, 0.0, -1.4),
        Mesh3d::single(floor_mesh, floor_mat),
    ));
    // Cutout wall at `x = -2.8, y = 0.75, z = 0.2` -> shadow covers `z in [-1.3, +0.2]`
    world.spawn((
        Transform::from_xyz(-2.8, 0.75, 0.2),
        Mesh3d::single(cutout_wall_mesh, cutout_wall_mat),
    ));
    spawn_gltf_scene(&mut world, &glb_scene, Transform::IDENTITY);

    // Additional open-quad culling truth-table row at `z = 0.2`:
    // 3) Back-facing unmirrored (`rotation_y = PI`, `det > 0`, `double_sided = false`) at `x = +1.4` -> NO shadow!
    world.spawn((
        Transform {
            position: Vec3::new(1.4, 0.70, 0.2),
            rotation: Quat::from_rotation_y(std::f32::consts::PI),
            scale: Vec3::ONE,
        },
        Mesh3d::single(open_quad_h.clone(), single_sided_mat.clone()),
    ));
    // 4) Back-facing single-mirror (`rotation_y = PI`, `scale.x = -1`, `det < 0`, `double_sided = false`) at `x = +2.6` -> NO shadow!
    world.spawn((
        Transform {
            position: Vec3::new(2.6, 0.70, 0.2),
            rotation: Quat::from_rotation_y(std::f32::consts::PI),
            scale: Vec3::new(-1.0, 1.0, 1.0),
        },
        Mesh3d::single(open_quad_h.clone(), single_sided_mat.clone()),
    ));
    // 5) Back-facing `double_sided = true` (`rotation_y = PI`) at `x = +3.8` -> CASTS shadow!
    world.spawn((
        Transform {
            position: Vec3::new(3.8, 0.70, 0.2),
            rotation: Quat::from_rotation_y(std::f32::consts::PI),
            scale: Vec3::ONE,
        },
        Mesh3d::single(open_quad_h, double_sided_mat),
    ));

    // Second row (`z = -1.8`) for `AlphaMode3d::Blend` & `ShadowCaster3d` overrides:
    let small_panel = assets.insert(box_mesh(Vec3::new(0.85, 1.1, 0.14)));
    let blend_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(120, 220, 180, 110),
        alpha_mode: AlphaMode3d::Blend,
        ..StandardMaterial3d::default()
    });
    world.spawn((
        Transform::from_xyz(-1.2, 0.55, -1.8),
        Mesh3d::single(small_panel.clone(), blend_mat.clone()),
    ));
    world.spawn((
        Transform::from_xyz(0.2, 0.55, -1.8),
        Mesh3d::single(small_panel.clone(), blend_mat),
        ShadowCaster3d(true),
    ));
    world.spawn((
        Transform::from_xyz(1.6, 0.55, -1.8),
        Mesh3d::single(small_panel.clone(), single_sided_mat.clone()),
        ShadowCaster3d(false),
    ));
    // #2147 Pin (b): `Mesh3d { cast_shadows: false, .. }` beats `ShadowCaster3d(true)`:
    let mut non_casting_mesh = Mesh3d::single(small_panel, single_sided_mat);
    non_casting_mesh.cast_shadows = false;
    world.spawn((
        Transform::from_xyz(3.0, 0.55, -1.8),
        non_casting_mesh,
        ShadowCaster3d(true),
    ));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);
    res.insert(sky);
    res.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            ..LightingSettings::default()
        },
        ..LookSettings::default()
    });
    res.insert(LightReference::new(&sun, sky));
    res.insert(
        DirectionalShadowSettings3d::one_cascade()
            .with_resolution(1024)
            .with_max_distance(18.0),
    );

    let (_st, s3d, _sb, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d.shadow_passes, 1);

    let lit_ref_pt = world_to_pixel(Vec3::new(-4.1, 0.0, -0.6), &cam, &cam_tf, vp_size).unwrap();
    let lit_luma = luma_linear(pixel_at(&rgba, vp_size.x, lit_ref_pt.0, lit_ref_pt.1));

    // (a) Cutout window shadow frame (`z = -1.16`) vs sunlit center hole (`z = -0.55`) at `x = -2.8`:
    let p_mask_frame = world_to_pixel(Vec3::new(-2.8, 0.0, -1.16), &cam, &cam_tf, vp_size).unwrap();
    let p_mask_hole = world_to_pixel(Vec3::new(-2.8, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();
    assert!(
        luma_linear(pixel_at(&rgba, vp_size.x, p_mask_frame.0, p_mask_frame.1)) < lit_luma * 0.45
    );
    assert!(
        luma_linear(pixel_at(&rgba, vp_size.x, p_mask_hole.0, p_mask_hole.1)) > lit_luma * 0.90
    );

    // (b) Mutant 1b 5-quad open-quad winding & backface-culling truth table (`z_probe = -0.55`):
    let p_cw_front = world_to_pixel(Vec3::new(-1.1, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();
    let p_ccw_front = world_to_pixel(Vec3::new(0.2, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();
    let p_ccw_back = world_to_pixel(Vec3::new(1.4, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();
    let p_cw_back = world_to_pixel(Vec3::new(2.6, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();
    let p_ds_back = world_to_pixel(Vec3::new(3.8, 0.0, -0.55), &cam, &cam_tf, vp_size).unwrap();

    let px_cw_front = pixel_at(&rgba, vp_size.x, p_cw_front.0, p_cw_front.1);
    let px_ccw_front = pixel_at(&rgba, vp_size.x, p_ccw_front.0, p_ccw_front.1);
    let l_ccw_back = luma_linear(pixel_at(&rgba, vp_size.x, p_ccw_back.0, p_ccw_back.1));
    let l_cw_back = luma_linear(pixel_at(&rgba, vp_size.x, p_cw_back.0, p_cw_back.1));
    let l_ds_back = luma_linear(pixel_at(&rgba, vp_size.x, p_ds_back.0, p_ds_back.1));

    assert!(
        luma_linear(px_cw_front) < lit_luma * 0.45,
        "Single-mirror FrontFace::Cw open quad facing +L MUST cast shadow: {:.4} vs {lit_luma:.4}",
        luma_linear(px_cw_front)
    );
    assert!(
        luma_linear(px_ccw_front) < lit_luma * 0.45,
        "Double-mirror FrontFace::Ccw open quad facing +L MUST cast shadow: {:.4} vs {lit_luma:.4}",
        luma_linear(px_ccw_front)
    );
    assert!(max_channel_abs_diff(px_cw_front, px_ccw_front) <= 3);
    assert!(
        l_ccw_back > lit_luma * 0.90,
        "Back-facing single-sided Ccw open quad MUST be culled and cast NO shadow: {l_ccw_back:.4} vs {lit_luma:.4}"
    );
    assert!(
        l_cw_back > lit_luma * 0.90,
        "Back-facing single-sided mirrored Cw open quad MUST be culled and cast NO shadow: {l_cw_back:.4} vs {lit_luma:.4}"
    );
    assert!(
        l_ds_back < lit_luma * 0.45,
        "Back-facing double_sided=true open quad MUST cast shadow: {l_ds_back:.4} vs {lit_luma:.4}"
    );

    // (c) `ShadowCaster3d` overrides (`z_probe = -2.50`):
    let p_blend_def = world_to_pixel(Vec3::new(-1.2, 0.0, -2.50), &cam, &cam_tf, vp_size).unwrap();
    let p_blend_opt = world_to_pixel(Vec3::new(0.2, 0.0, -2.50), &cam, &cam_tf, vp_size).unwrap();
    let p_opaque_off = world_to_pixel(Vec3::new(1.6, 0.0, -2.50), &cam, &cam_tf, vp_size).unwrap();
    assert!(
        luma_linear(pixel_at(&rgba, vp_size.x, p_blend_def.0, p_blend_def.1)) > lit_luma * 0.90
    );
    assert!(
        luma_linear(pixel_at(&rgba, vp_size.x, p_blend_opt.0, p_blend_opt.1)) < lit_luma * 0.45
    );
    assert!(
        luma_linear(pixel_at(&rgba, vp_size.x, p_opaque_off.0, p_opaque_off.1)) > lit_luma * 0.90
    );
    let p_cast_false_beats_override =
        world_to_pixel(Vec3::new(3.0, 0.0, -2.50), &cam, &cam_tf, vp_size).unwrap();
    assert!(
        luma_linear(pixel_at(
            &rgba,
            vp_size.x,
            p_cast_false_beats_override.0,
            p_cast_false_beats_override.1,
        )) > lit_luma * 0.90,
        "Mesh3d {{ cast_shadows: false }} must beat ShadowCaster3d(true) and cast zero shadow"
    );
}

// ---------------------------------------------------------------------------
// 3. High-Sensitivity Zero-Swimming Camera-Motion Pin (`0.5` & `2.0` Texel Probes — Mutant 1a)
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_zero_swimming_camera_motion_stability_pin() {
    let gpu = gpu();
    // High screen-to-shadow magnification (`360x200`, `distance = 2.4 m`, `fov_y = 32°` over a
    // `256²` `22 m` cascade -> `1` shadow texel on the ground spans ~42 screen pixels!) so screen
    // pixel discretization is `< 0.025` shadow texels and any `±0.5`-texel light-grid crawl (Mutant 1a)
    // is caught immediately at `±0.5` and `±2.0` shadow-texel probes!
    let vp_size = UVec2::new(360, 200);
    let vp = viewport_for(vp_size, Color::from_rgba8(12, 16, 24, 255));
    let mut renderer = Renderer::new(gpu, None, &vp);

    let sun = DirectionalLight::from_angles(90.0, 45.0)
        .with_color(Vec3::ONE)
        .with_intensity(1.30);
    let sky = SkyLight::new(Vec3::new(0.24, 0.32, 0.48), Vec3::new(0.14, 0.14, 0.14))
        .with_intensity(0.40);

    let mut assets = AssetServer::new("");
    let ground_h = assets.insert(plane(Vec2::new(14.0, 14.0)));
    let ground_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(232, 232, 228, 255),
        shading_model: ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.0,
            rim_strength: 0.0,
        },
        ..StandardMaterial3d::default()
    });
    let monolith_h = assets.insert(box_mesh(Vec3::new(1.0, 1.6, 2.4)));
    let monolith_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(180, 96, 76, 255),
        ..StandardMaterial3d::default()
    });

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 32.0f32.to_radians(),
            near: 0.2,
            far: 40.0,
        },
        ..Camera3d::default()
    };
    let base_orbit = OrbitFlyCameraController {
        target: Vec3::new(-1.10, 0.0, 0.0),
        distance: 2.4,
        yaw_rad: 0.0,
        pitch_rad: -0.95,
    };

    let shadow_cfg = DirectionalShadowSettings3d {
        enabled: true,
        config: DirectionalShadowConfig3d {
            cascades: ShadowCascadeCount3d::One,
            cascade_resolution: 256,
            max_distance: 22.0,
            normal_bias_texels: 0.0,
            ..DirectionalShadowConfig3d::default()
        },
    };
    let ref_plan = compute_stabilized_directional_cascades(
        &cam,
        &base_orbit.to_transform(),
        vp_size.x as f32 / vp_size.y as f32,
        Vec3::new(
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
        ),
        &shadow_cfg.config,
    )
    .unwrap();
    let texel_m = ref_plan.cascades[0].world_texel_size;
    let ground_x_per_shadow_texel = texel_m * std::f32::consts::SQRT_2;

    let mut world = World::new();
    let cam_entity = world.spawn((cam.clone(), base_orbit.to_transform()));
    world.spawn((sun,));
    world.spawn((Transform::IDENTITY, Mesh3d::single(ground_h, ground_mat)));
    world.spawn((
        Transform::from_xyz(1.0, 0.8, 0.0),
        Mesh3d::single(monolith_h, monolith_mat),
    ));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);
    res.insert(sky);
    res.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            ..LightingSettings::default()
        },
        ..LookSettings::default()
    });
    res.insert(LightReference::new(&sun, sky));

    let mut poses: Vec<Transform> = Vec::with_capacity(20);
    poses.push(base_orbit.to_transform());
    for &(fx, fy, fz) in &[
        (0.15f32, -0.05, 0.12),
        (0.31, 0.08, -0.22),
        (0.49, -0.11, 0.38),
        (0.66, 0.14, -0.47),
        (0.83, -0.06, 0.69),
        (-0.27, 0.09, -0.34),
        (-0.52, -0.12, 0.44),
        (1.37, -0.22, 0.85),
        (-1.65, 0.25, -0.92),
        (2.43, 0.18, -0.71),
        (-2.81, -0.21, 0.64),
        (3.39, 0.24, 0.58),
        (-3.76, -0.19, -0.67),
    ] {
        let mut tf = base_orbit.to_transform();
        tf.position += Vec3::new(fx, fy, fz) * texel_m;
        poses.push(tf);
    }
    for &(dyaw, dpitch) in &[
        (-0.08f32, 0.0),
        (0.08, 0.0),
        (-0.05, -0.04),
        (0.06, 0.04),
        (-0.09, 0.03),
        (0.09, -0.03),
    ] {
        let mut orb = base_orbit;
        orb.yaw_rad += dyaw;
        orb.pitch_rad += dpitch;
        poses.push(orb.to_transform());
    }
    assert_eq!(poses.len(), 20);

    // (a) `pcf_3x3 = true`: track ALL 9 world-space probes including `±0.5` and `±2.0` shadow texels
    //     right inside the steep PCF penumbra ramp!
    let x_edge = -1.10f32;
    let pcf_offsets_texels: [f32; 9] = [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0];
    {
        let mut cfg = shadow_cfg;
        cfg.config.pcf_3x3 = true;
        res.insert(cfg);

        let mut base_rgba_probes: Option<[[u8; 4]; 9]> = None;
        for (pose_idx, &pose_tf) in poses.iter().enumerate() {
            {
                let mut tr = world.get::<&mut Transform>(cam_entity).unwrap();
                *tr = pose_tf;
            }
            let (_, s3d, _, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
            assert_eq!(s3d.shadow_passes, 1);

            let mut cur = [[0u8; 4]; 9];
            for (i, &off_t) in pcf_offsets_texels.iter().enumerate() {
                let wp = Vec3::new(x_edge + off_t * ground_x_per_shadow_texel, 0.0, 0.0);
                let (px, py) =
                    world_to_pixel(wp, &cam, &pose_tf, vp_size).expect("PCF probe visible");
                cur[i] = pixel_at(&rgba, vp_size.x, px, py);
            }
            assert!(
                luma_linear(cur[7]) < luma_linear(cur[1]) * 0.45,
                "+2.0 texel umbra ({:.4}) must be dark vs -2.0 texel lit ({:.4})",
                luma_linear(cur[7]),
                luma_linear(cur[1])
            );
            if let Some(base) = base_rgba_probes {
                for (i, &off_t) in pcf_offsets_texels.iter().enumerate() {
                    let diff = max_channel_abs_diff(base[i], cur[i]);
                    assert!(
                        diff <= 4,
                        "PCF shadow swimming at offset={off_t:+.2} texels on pose {pose_idx}: base={:?} vs got={:?} (diff={diff})",
                        base[i],
                        cur[i]
                    );
                }
            } else {
                base_rgba_probes = Some(cur);
            }
        }
    }

    // (b) `pcf_3x3 = false` (1-tap texel-snapped): locate the exact snapped step boundary on pose 0,
    //     then pin probes at `±0.40` (sub-texel `< 0.5`!) and `±2.0` shadow texels from that snapped
    //     step across all 20 poses (`0` binary flips)!
    {
        let mut cfg = shadow_cfg;
        cfg.config.pcf_3x3 = false;
        res.insert(cfg);

        {
            let mut tr = world.get::<&mut Transform>(cam_entity).unwrap();
            *tr = poses[0];
        }
        let (_, _, _, rgba0, _) = render_external(&mut renderer, &world, &res, vp_size, true);
        let lit_ref = {
            let (px, py) = world_to_pixel(
                Vec3::new(x_edge - 3.0 * ground_x_per_shadow_texel, 0.0, 0.0),
                &cam,
                &poses[0],
                vp_size,
            )
            .unwrap();
            luma_linear(pixel_at(&rgba0, vp_size.x, px, py))
        };
        let umb_ref = {
            let (px, py) = world_to_pixel(
                Vec3::new(x_edge + 3.0 * ground_x_per_shadow_texel, 0.0, 0.0),
                &cam,
                &poses[0],
                vp_size,
            )
            .unwrap();
            luma_linear(pixel_at(&rgba0, vp_size.x, px, py))
        };
        let mid_thresh = 0.5 * (lit_ref + umb_ref);

        // Locate the exact world `x_step` where the 1-tap shadow transitions on pose 0 (within 0.02 texel):
        let mut x_step = x_edge;
        for s in -100..=100 {
            let x_try = x_edge + (s as f32 * 0.02) * ground_x_per_shadow_texel;
            let (px, py) =
                world_to_pixel(Vec3::new(x_try, 0.0, 0.0), &cam, &poses[0], vp_size).unwrap();
            if luma_linear(pixel_at(&rgba0, vp_size.x, px, py)) < mid_thresh {
                x_step = x_try;
                break;
            }
        }

        let hard_offsets: [f32; 4] = [-2.0, -0.40, 0.40, 2.0];
        let mut base_hard: Option<[[u8; 4]; 4]> = None;
        for (pose_idx, &pose_tf) in poses.iter().enumerate() {
            {
                let mut tr = world.get::<&mut Transform>(cam_entity).unwrap();
                *tr = pose_tf;
            }
            let (_, _, _, rgba, _) = render_external(&mut renderer, &world, &res, vp_size, true);
            let mut cur = [[0u8; 4]; 4];
            for (i, &off_t) in hard_offsets.iter().enumerate() {
                let wp = Vec3::new(x_step + off_t * ground_x_per_shadow_texel, 0.0, 0.0);
                let (px, py) =
                    world_to_pixel(wp, &cam, &pose_tf, vp_size).expect("hard probe visible");
                cur[i] = pixel_at(&rgba, vp_size.x, px, py);
            }
            assert!(luma_linear(cur[1]) > mid_thresh && luma_linear(cur[2]) < mid_thresh);
            if let Some(base) = base_hard {
                for (i, &off_t) in hard_offsets.iter().enumerate() {
                    let diff = max_channel_abs_diff(base[i], cur[i]);
                    assert!(
                        diff <= 2,
                        "1-tap shadow swimming flip at offset={off_t:+.2} texels from step on pose {pose_idx}: base={:?} vs got={:?}",
                        base[i],
                        cur[i]
                    );
                }
            } else {
                base_hard = Some(cur);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-Work/Zero-Atlas Disabled Lifecycle (Item 5), STRICT 3D Shadow Golden (Item 1f),
//    Two-Frame 5-Digest 2D Round-Trip & M4 3-Panel Proof Strip
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_deterministic_shadow_golden_disabled_lifecycle_and_2d_round_trip() {
    let (vp_2d, world_2d, res_2d) = build_canonical_2d_fixture();
    let (gpu, adapter_info) = gpu_with_info();
    let strict_pinned = resolve_pinned_sha256_policy_from_env(&adapter_info);
    let mut renderer = Renderer::new(gpu, None, &vp_2d);

    let run_2d_pass = |renderer: &mut Renderer| -> (Vec<u8>, Vec<u8>) {
        let mut rw = Resources::new();
        extract_look(&world_2d, &res_2d, &mut rw);
        extract_lighting(&world_2d, &res_2d, &mut rw);
        extract_sprites(&world_2d, &res_2d, &mut rw);
        extract_view_zoom(&world_2d, &res_2d, &mut rw);
        extract_mesh3d(&world_2d, &res_2d, &mut rw);
        assert!(rw.get::<ExtractedScene3d>().is_none());

        let out_size = UVec2::new(128, 72);
        let out_tex = renderer
            .gpu()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gpu_3d_m4_2d_pin_out"),
                size: wgpu::Extent3d {
                    width: out_size.x,
                    height: out_size.y,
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
            size: out_size,
            format: wgpu::TextureFormat::Rgba8Unorm,
        });
        let stats = renderer.render_frame(&rw, &res_2d, &target);
        assert!(stats.rendered);
        assert_eq!(stats.sprites.drawn, 4);
        assert_eq!(renderer.mesh3d_stats(), RenderStats3d::default());
        assert!(
            !renderer.has_resident_shadow_atlas_3d(),
            "Pure-2D frame must not retain a resident 3D directional shadow atlas"
        );
        assert!(
            renderer.shadow_bind_group_uses_fallback_3d(),
            "Pure-2D frame must rebind the 1x1 fallback shadow depth view"
        );
        let sb =
            read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
        let ob = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();
        assert_conformant_canonical_2d_frame(&sb, &ob);
        (sb, ob)
    };

    let (_vp_d2, world_d2, res_d2) = build_fractional_density2_2d_fixture();
    let run_2d_frac_d2_pass = |renderer: &mut Renderer| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut rw = Resources::new();
        extract_look(&world_d2, &res_d2, &mut rw);
        extract_lighting(&world_d2, &res_d2, &mut rw);
        extract_sprites(&world_d2, &res_d2, &mut rw);
        extract_view_zoom(&world_d2, &res_d2, &mut rw);
        extract_mesh3d(&world_d2, &res_d2, &mut rw);
        assert!(rw.get::<ExtractedScene3d>().is_none());

        let mk_tex = |renderer: &Renderer, size: UVec2| {
            renderer
                .gpu()
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("gpu_3d_m4_frac_d2_out"),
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
        };

        let int_tex = mk_tex(renderer, FRAC_D2_INT_OUTPUT_SIZE);
        let int_target = RenderTarget::External(ExternalTarget {
            view: int_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            size: FRAC_D2_INT_OUTPUT_SIZE,
            format: wgpu::TextureFormat::Rgba8Unorm,
        });
        let st_int = renderer.render_frame(&rw, &res_d2, &int_target);
        assert_eq!(st_int.shift, FRAC_D2_EXPECTED_SHIFT);
        assert_eq!(renderer.mesh3d_stats(), RenderStats3d::default());
        let sb =
            read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
        let ib = read_texture_rgba8(renderer.gpu(), &int_tex).unwrap();

        let filt_tex = mk_tex(renderer, FRAC_D2_FILT_OUTPUT_SIZE);
        let filt_target = RenderTarget::External(ExternalTarget {
            view: filt_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            size: FRAC_D2_FILT_OUTPUT_SIZE,
            format: wgpu::TextureFormat::Rgba8Unorm,
        });
        let _st_filt = renderer.render_frame(&rw, &res_d2, &filt_target);
        let fb = read_texture_rgba8(renderer.gpu(), &filt_tex).unwrap();
        assert_conformant_fractional_density2_2d_frame(&sb, &ib, &fb);
        (sb, ib, fb)
    };

    let (pre_scene, pre_out) = run_2d_pass(&mut renderer);
    let (pre_d2_scene, pre_d2_int, pre_d2_filt) = run_2d_frac_d2_pass(&mut renderer);

    let panel_logical = UVec2::new(320, 180);
    let vp_3d = viewport_for(panel_logical, Color::from_rgba8(18, 24, 38, 255));

    let mut assets_3d = AssetServer::new("");
    let mut checker_64 = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let major = ((x / 4) + (y / 4)).is_multiple_of(2);
            let fine = ((x + y) & 1) == 0;
            let c = match (major, fine) {
                (true, true) => [216, 208, 192, 255],
                (true, false) => [200, 192, 176, 255],
                (false, true) => [156, 162, 172, 255],
                (false, false) => [140, 146, 158, 255],
            };
            checker_64.extend_from_slice(&c);
        }
    }
    let floor_png = encode_rgba8_png(64, 64, &checker_64);

    let mut banner_16 = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let stripe = x < 5 || (y < 5 && x < 12);
            let c = if stripe {
                [242, 184, 72, 255]
            } else {
                [48, 118, 188, 255]
            };
            banner_16.extend_from_slice(&c);
        }
    }
    let banner_png = encode_rgba8_png(16, 16, &banner_16);

    let mut lattice_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let bar = !(4..28).contains(&x)
                || (14..18).contains(&x)
                || !(4..28).contains(&y)
                || (14..18).contains(&y);
            if bar {
                lattice_rgba.extend_from_slice(&[228, 174, 96, 255]);
            } else {
                lattice_rgba.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let lattice_tex = assets_3d.insert(ImageAsset {
        width: 32,
        height: 32,
        rgba8: lattice_rgba,
    });

    let floor_m = plane(Vec2::new(16.0, 24.0));
    let pedestal_m = cylinder(0.42, 0.60, 20);
    let arm_m = box_mesh(Vec3::new(2.1, 0.18, 0.22));
    let orb_m = uv_sphere(0.40, 24, 16);
    let ring_m = torus(0.56, 0.12, 24, 12);
    let banner_m = box_mesh(Vec3::new(0.75, 1.15, 0.14));

    let glb_meshes = [
        GlbMeshEntry::pbr(&floor_m, Color::WHITE, 0.80, Some(&floor_png)),
        GlbMeshEntry::pbr(
            &pedestal_m,
            Color::from_rgba8(214, 202, 184, 255),
            0.52,
            None,
        ),
        GlbMeshEntry::pbr(&arm_m, Color::from_rgba8(232, 162, 86, 255), 0.34, None),
        GlbMeshEntry::pbr(&orb_m, Color::from_rgba8(88, 204, 170, 255), 0.28, None),
        GlbMeshEntry::pbr(&ring_m, Color::from_rgba8(238, 196, 98, 255), 0.30, None),
        GlbMeshEntry::pbr(&banner_m, Color::WHITE, 0.45, Some(&banner_png)),
    ];
    let glb_nodes = [
        GlbNodeEntry::trs(
            "CourtyardFloor",
            Some(0),
            Transform::from_xyz(0.0, 0.0, -4.5),
            vec![],
        ),
        GlbNodeEntry::trs(
            "Pedestal",
            Some(1),
            Transform::from_xyz(0.0, 0.30, -0.4),
            vec![2],
        ),
        GlbNodeEntry::trs(
            "BoomArm",
            Some(2),
            Transform {
                position: Vec3::new(0.0, 0.56, 0.0),
                rotation: Quat::from_rotation_y(0.28),
                scale: Vec3::ONE,
            },
            vec![3, 4],
        ),
        GlbNodeEntry::trs(
            "JadeOrb",
            Some(3),
            Transform::from_xyz(1.05, 0.34, 0.0),
            vec![],
        ),
        GlbNodeEntry::trs(
            "GoldRing",
            Some(4),
            Transform {
                position: Vec3::new(-1.05, 0.38, 0.0),
                rotation: Quat::from_rotation_x(1.10),
                scale: Vec3::ONE,
            },
            vec![],
        ),
        GlbNodeEntry::trs(
            "SingleMirrorBannerCw",
            Some(5),
            Transform {
                position: Vec3::new(-2.15, 0.72, -1.8),
                rotation: Quat::from_rotation_y(0.20),
                scale: Vec3::new(-1.0, 1.0, 1.0),
            },
            vec![6],
        ),
        GlbNodeEntry::trs(
            "DoubleMirrorBannerCcw",
            Some(5),
            Transform {
                position: Vec3::new(-4.30, 0.0, 0.0),
                rotation: Quat::from_rotation_y(-0.40),
                scale: Vec3::new(-1.0, 1.0, 1.0),
            },
            vec![],
        ),
    ];
    let glb_bytes = encode_multi_node_glb(&glb_meshes, &glb_nodes, &[0, 1, 5]);
    let glb_scene =
        load_glb_from_bytes(&glb_bytes, &mut assets_3d).expect("decode M4 showcase .glb");

    let col_mesh = assets_3d.insert(cylinder(0.30, 1.85, 20));
    let sph_mesh = assets_3d.insert(uv_sphere(0.46, 24, 16));
    let lattice_mesh = assets_3d.insert(box_mesh(Vec3::new(1.30, 1.30, 0.08)));
    let obelisk_mesh = assets_3d.insert(box_mesh(Vec3::new(0.85, 3.10, 0.85)));

    let pbr_col_mat = assets_3d.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(224, 112, 90, 255),
        metallic: 0.10,
        roughness: 0.38,
        shading_model: ShadingModel3d::Pbr,
        ..StandardMaterial3d::default()
    });
    let sty_col_mat = assets_3d.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(92, 184, 232, 255),
        shading_model: ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.16,
            rim_strength: 0.14,
        },
        ..StandardMaterial3d::default()
    });
    let lattice_mat = assets_3d.insert(StandardMaterial3d {
        base_color: Color::WHITE,
        base_color_texture: Some(lattice_tex),
        alpha_mode: AlphaMode3d::Mask(0.5),
        double_sided: true,
        shading_model: ShadingModel3d::Pbr,
        ..StandardMaterial3d::default()
    });
    let obelisk_mat = assets_3d.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(216, 188, 128, 255),
        shading_model: ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.12,
            rim_strength: 0.10,
        },
        ..StandardMaterial3d::default()
    });

    let mut world_3d = World::new();
    let orbit = OrbitFlyCameraController {
        target: Vec3::new(0.0, 0.55, -1.35),
        distance: 6.1,
        yaw_rad: -0.06,
        pitch_rad: -0.42,
    };
    world_3d.spawn((
        Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 43.0f32.to_radians(),
                near: 0.15,
                far: 55.0,
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::ProceduralAtmosphere,
            exposure: 1.06,
            active: true,
            order: 0,
        },
        orbit.to_transform(),
    ));
    let showcase_sun = DirectionalLight::from_angles(34.0, 40.0)
        .with_color(Vec3::new(1.0, 0.94, 0.84))
        .with_intensity(1.28);
    let showcase_sky = SkyLight::new(Vec3::new(0.24, 0.38, 0.64), Vec3::new(0.15, 0.14, 0.13))
        .with_intensity(0.46);
    world_3d.spawn((showcase_sun,));
    spawn_gltf_scene(&mut world_3d, &glb_scene, Transform::IDENTITY);

    world_3d.spawn((
        Transform::from_xyz(-1.45, 0.925, 0.35),
        Mesh3d::single(col_mesh.clone(), pbr_col_mat.clone()),
    ));
    world_3d.spawn((
        Transform::from_xyz(-0.55, 0.46, 0.85),
        Mesh3d::single(sph_mesh.clone(), pbr_col_mat),
    ));
    world_3d.spawn((
        Transform::from_xyz(1.55, 0.925, 0.35),
        Mesh3d::single(col_mesh, sty_col_mat.clone()),
    ));
    world_3d.spawn((
        Transform::from_xyz(0.55, 0.46, 0.85),
        Mesh3d::single(sph_mesh, sty_col_mat),
    ));
    world_3d.spawn((
        Transform {
            position: Vec3::new(2.25, 0.72, -0.55),
            rotation: Quat::from_rotation_y(-0.35),
            scale: Vec3::ONE,
        },
        Mesh3d::single(lattice_mesh, lattice_mat),
    ));
    world_3d.spawn((
        Transform::from_xyz(-1.8, 1.55, -10.2),
        Mesh3d::single(obelisk_mesh.clone(), obelisk_mat.clone()),
    ));
    world_3d.spawn((
        Transform::from_xyz(2.1, 1.55, -10.2),
        Mesh3d::single(obelisk_mesh, obelisk_mat),
    ));

    let mut res_3d = Resources::new();
    res_3d.insert(vp_3d);
    res_3d.insert(assets_3d);
    res_3d.insert(showcase_sky);
    res_3d.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            exposure: 1.0,
            wrap: 0.14,
            sun_bands: 3,
            ..LightingSettings::default()
        },
        ..LookSettings::default()
    });
    res_3d.insert(LightReference::new(&showcase_sun, showcase_sky));

    // (a) Item 5: First 3D frame on this `Renderer` with `DirectionalShadowSettings3d` ABSENT:
    //     MUST compile `0` shadow pipelines, allocate `0` atlas bytes, and perform `0` shadow UBO writes!
    let (_st_abs, s3d_abs, sb_absent, out_absent, has_3d_abs) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert!(has_3d_abs);
    assert_eq!(s3d_abs.shadow_passes, 0);
    assert_eq!(s3d_abs.shadow_caster_draws, 0);
    assert!(
        !s3d_abs.shadow_pipelines_compiled,
        "Unshadowed 3D startup must NOT compile shadow3d.wgsl pipelines eagerly"
    );
    assert_eq!(s3d_abs.shadow_pipeline_variants_compiled, 0);
    assert_eq!(s3d_abs.shadow_atlas_bytes, 0);
    assert_eq!(s3d_abs.shadow_ubo_writes, 0);
    assert!(renderer.shadow_bind_group_uses_fallback_3d());

    // Explicitly `disabled()` before shadows ever ran -> still `0` pipelines, `0` atlas bytes, `0` UBO writes!
    res_3d.insert(DirectionalShadowSettings3d::disabled());
    let (_, s3d_dis0, _, out_dis0, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert!(!s3d_dis0.shadow_pipelines_compiled);
    assert_eq!(s3d_dis0.shadow_pipeline_variants_compiled, 0);
    assert_eq!(s3d_dis0.shadow_atlas_bytes, 0);
    assert_eq!(s3d_dis0.shadow_ubo_writes, 0);
    assert_eq!(out_dis0, out_absent);

    // (b) Panel 2 (`1 Square Cascade, 3x3 PCF`, `512²` over `32 m`): lazily compiles pipelines & allocates `512x512`!
    res_3d.insert(
        DirectionalShadowSettings3d::one_cascade()
            .with_resolution(512)
            .with_max_distance(32.0),
    );
    let (_st_p2, s3d_p2, _sb_p2, panel_1c, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert_eq!(s3d_p2.shadow_passes, 1);
    assert!(s3d_p2.shadow_caster_draws >= 8);
    assert!(s3d_p2.shadow_pipelines_compiled);
    assert!(s3d_p2.shadow_pipeline_variants_compiled >= 2);
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(s3d_p2.shadow_atlas_bytes, 4 * 512 * 512);
    assert_eq!(s3d_p2.shadow_ubo_writes, 2);

    // Panel 3 (`2 Texel-Snapped Cascades, 3x3 PCF`, `1024²` over `32 m` -> `2048x1024` atlas):
    res_3d.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(1024)
            .with_max_distance(32.0),
    );
    let (_st_p3, s3d_p3, _sb_p3, panel_2c, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert_eq!(s3d_p3.shadow_passes, 2);
    assert!(s3d_p3.shadow_caster_draws >= 12);
    assert!(s3d_p3.shadow_pipelines_compiled);
    assert!(s3d_p3.shadow_pipeline_variants_compiled >= 2);
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(s3d_p3.shadow_atlas_bytes, 4 * 2048 * 1024);
    assert_eq!(s3d_p3.shadow_ubo_writes, 3);

    // (c) Transition back to `DirectionalShadowSettings3d::disabled()` (Panel 1: `Shadows Off`):
    //     MUST drop resident atlas VRAM immediately (`shadow_atlas_bytes == 0`), write disabled UBO
    //     once (`shadow_ubo_writes == 1`), and perform `0` UBO writes on the next steady-state frame!
    res_3d.insert(DirectionalShadowSettings3d::disabled());
    let (_st_dis, s3d_dis, sb_disabled, panel_off, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert_eq!(s3d_dis.shadow_passes, 0);
    assert_eq!(s3d_dis.shadow_caster_draws, 0);
    assert_eq!(
        s3d_dis.shadow_atlas_bytes, 0,
        "Disabling shadows must immediately drop resident Depth24Plus atlas VRAM"
    );
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(s3d_dis.shadow_ubo_writes, 1);
    assert_eq!(sb_absent, sb_disabled);
    assert_eq!(out_absent, panel_off);

    let (_, s3d_dis_steady, _, panel_off_steady, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert_eq!(s3d_dis_steady.shadow_atlas_bytes, 0);
    assert_eq!(
        s3d_dis_steady.shadow_ubo_writes, 0,
        "Steady-state disabled frames must perform 0 shadow UBO write_buffer calls"
    );
    assert_eq!(panel_off_steady, out_absent);

    assert_ne!(panel_off, panel_1c);
    assert_ne!(panel_1c, panel_2c);
    assert_ne!(panel_off, panel_2c);

    if let Ok(strip_path) = std::env::var("M4_PROOF_PNG")
        && !strip_path.trim().is_empty()
    {
        let panels = [&panel_off, &panel_1c, &panel_2c];
        let pw = 640usize;
        let ph = 360usize;
        let gap = 4usize;
        let total_w = pw * 3 + gap * 2;
        let mut strip = vec![14u8; total_w * ph * 4];
        for px in strip.as_chunks_mut::<4>().0 {
            *px = [12, 15, 22, 255];
        }
        for (pi, panel) in panels.iter().enumerate() {
            let x_off = pi * (pw + gap);
            for y in 0..ph {
                let sy = y / 2;
                for x in 0..pw {
                    let sx = x / 2;
                    let src_i = (sy * 320 + sx) * 4;
                    let dst_i = (y * total_w + x_off + x) * 4;
                    strip[dst_i..dst_i + 4].copy_from_slice(&panel[src_i..src_i + 4]);
                }
            }
        }
        let png_bytes = encode_rgba8_png(total_w as u32, ph as u32, &strip);
        let backend_tag = match adapter_info.backend {
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Gl => "gl",
            other => panic!("unexpected GPU backend {other:?}"),
        };
        std::fs::write(&strip_path, &png_bytes).expect("write M4_PROOF_PNG");
        println!(
            "[gpu_3d_m4] wrote M4 3-panel cascaded shadow proof strip to {} (backend={}, {}x{}, {} bytes)",
            strip_path,
            backend_tag,
            total_w,
            ph,
            png_bytes.len()
        );
    }

    // Nit 5 (#2129): Re-activate a live `1024x512` shadow atlas right before transitioning to pure
    // 2D so `run_2d_pass` proves directly that pure-2D frames (`ExtractedScene3d` absent) drop any
    // resident 3D `shadow_atlas` immediately while preserving 2D byte-identity!
    res_3d.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(512)
            .with_max_distance(32.0),
    );
    let (_, s3d_pre_2d, _, _, _) =
        render_external(&mut renderer, &world_3d, &res_3d, panel_logical, true);
    assert_eq!(s3d_pre_2d.shadow_atlas_bytes, 4 * 1024 * 512);
    assert!(renderer.has_resident_shadow_atlas_3d());

    // (d) Round-trip back to BOTH pure-2D frames on the SAME `Renderer`:
    let (post_scene, post_out) = run_2d_pass(&mut renderer);
    let (post_d2_scene, post_d2_int, post_d2_filt) = run_2d_frac_d2_pass(&mut renderer);
    assert_eq!(pre_scene, post_scene);
    assert_eq!(pre_out, post_out);
    assert_eq!(pre_d2_scene, post_d2_scene);
    assert_eq!(pre_d2_int, post_d2_int);
    assert_eq!(pre_d2_filt, post_d2_filt);

    let shadow_3d_sha = sha256_hex(&panel_2c);
    let scene_sha = sha256_hex(&post_scene);
    let out_sha = sha256_hex(&post_out);
    let d2_scene_sha = sha256_hex(&post_d2_scene);
    let d2_out_sha = sha256_hex(&post_d2_int);
    let d2_filt_sha = sha256_hex(&post_d2_filt);
    if strict_pinned {
        let expected_3d_shadow_sha = match adapter_info.backend {
            wgpu::Backend::Gl => EXPECTED_3D_M4_SHADOW_GL_SHA256,
            _ => EXPECTED_3D_M4_SHADOW_VULKAN_SHA256,
        };
        assert_eq!(
            shadow_3d_sha, expected_3d_shadow_sha,
            "gpu_3d_m4 3D 2-cascade PCF shadow golden SHA-256 mismatch on pinned driver backend={:?}: got {shadow_3d_sha}",
            adapter_info.backend
        );
        assert_eq!(scene_sha, EXPECTED_2D_SCENE_SHA256);
        assert_eq!(out_sha, EXPECTED_2D_OUTPUT_SHA256);
        assert_eq!(d2_scene_sha, EXPECTED_2D_FRAC_D2_SCENE_SHA256);
        assert_eq!(d2_out_sha, EXPECTED_2D_FRAC_D2_OUTPUT_SHA256);
        assert_eq!(d2_filt_sha, EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256);
        println!(
            "[gpu_3d_m4] STRICT 3D shadow golden SHA-256 verified on pinned driver: backend={:?} name={:?} shadow_3d_output_sha256={shadow_3d_sha}",
            adapter_info.backend, adapter_info.name
        );
        println!(
            "[gpu_3d_m4] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend={:?} name={:?} scene_sha256={scene_sha} output_sha256={out_sha}",
            adapter_info.backend, adapter_info.name
        );
        println!(
            "[gpu_3d_m4] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend={:?} name={:?} scene_sha256={d2_scene_sha} output_sha256={d2_out_sha} filt_output_sha256={d2_filt_sha}",
            adapter_info.backend, adapter_info.name
        );
    } else {
        println!(
            "{}",
            format_unpinned_3d_m4_shadow_sha256_skip_banner(
                "gpu_3d_m4",
                &adapter_info,
                &shadow_3d_sha,
                "3D 2-cascade 3x3 PCF shadow conformant invariants verified",
            )
        );
        println!(
            "{}",
            format_unpinned_2d_sha256_skip_banner(
                "gpu_3d_m4",
                &adapter_info,
                true,
                &scene_sha,
                &out_sha,
                "frame=canonical_d1 conformant invariants + M4->2D round-trip byte-identity verified",
            )
        );
        println!(
            "{}",
            format_unpinned_2d_frac_d2_sha256_skip_banner(
                "gpu_3d_m4",
                &adapter_info,
                true,
                (&d2_scene_sha, &d2_out_sha, &d2_filt_sha),
                "frame=frac_d2 conformant shift/sub_texel_frac invariants + M4->2D round-trip byte-identity verified",
            )
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Condition 1 (`m12b` — Real `2048`-Limit `downlevel_webgl2_defaults` GPU Device Clamp Pin)
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_downlevel_webgl2_2048_limit_clamps_without_validation_errors() {
    let base_gpu = gpu();
    let (device_2048, queue_2048) =
        pollster::block_on(base_gpu.adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_3d_m4_webgl2_2048_limit_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("request 2048-limit downlevel_webgl2_defaults device");
    assert_eq!(
        device_2048.limits().max_texture_dimension_2d,
        2048,
        "downlevel_webgl2_defaults device must enforce max_texture_dimension_2d == 2048"
    );

    let uncaptured_errors = Arc::new(AtomicUsize::new(0));
    let err_counter = Arc::clone(&uncaptured_errors);
    device_2048.on_uncaptured_error(Arc::new(move |err| {
        eprintln!("[gpu_3d_m4_2048_limit] uncaptured wgpu error: {err}");
        err_counter.fetch_add(1, Ordering::SeqCst);
    }));

    let vp_size = UVec2::new(240, 135);
    let vp = viewport_for(vp_size, Color::from_rgba8(14, 18, 28, 255));
    let gpu_2048 = GpuContext {
        instance: base_gpu.instance,
        adapter: base_gpu.adapter,
        device: device_2048,
        queue: queue_2048,
    };
    let mut renderer = Renderer::new(gpu_2048, None, &vp);

    let sun = DirectionalLight::from_angles(90.0, 45.0)
        .with_color(Vec3::new(1.0, 0.96, 0.90))
        .with_intensity(1.35);
    let sky = SkyLight::new(Vec3::new(0.24, 0.34, 0.52), Vec3::new(0.14, 0.13, 0.12))
        .with_intensity(0.40);

    let mut assets = AssetServer::new("");
    let ground_h = assets.insert(plane(Vec2::new(14.0, 14.0)));
    let box_h = assets.insert(box_mesh(Vec3::new(1.0, 1.5, 1.2)));
    let ground_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(228, 226, 220, 255),
        metallic: 0.0,
        roughness: 0.92,
        shading_model: ShadingModel3d::Pbr,
        ..StandardMaterial3d::default()
    });
    let box_mat = assets.insert(StandardMaterial3d::default());

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 44.0f32.to_radians(),
            near: 0.2,
            far: 45.0,
        },
        ..Camera3d::default()
    };
    let cam_tf = transform_looking_at(Vec3::new(0.0, 4.2, 3.6), Vec3::new(0.0, 0.0, -1.2), Vec3::Y);

    let mut world = World::new();
    let cam_entity = world.spawn((cam.clone(), cam_tf));
    world.spawn((sun,));
    world.spawn((
        Transform::from_xyz(0.0, 0.0, -1.2),
        Mesh3d::single(ground_h, ground_mat),
    ));
    world.spawn((
        Transform::from_xyz(1.1, 0.75, -1.2),
        Mesh3d::single(box_h, box_mat),
    ));

    let mut res = Resources::new();
    res.insert(vp);
    res.insert(assets);
    res.insert(sky);

    let p_umb = world_to_pixel(Vec3::new(-0.20, 0.0, -1.2), &cam, &cam_tf, vp_size).unwrap();
    let p_lit = world_to_pixel(Vec3::new(-1.80, 0.0, -1.2), &cam, &cam_tf, vp_size).unwrap();

    // (a) `two_cascades().with_resolution(2048)` on a `2048`-limit device MUST clamp per-cascade
    //     resolution to `1024` (`2048x1024` atlas = `8,388,608` B) with `0` wgpu validation errors!
    res.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(2048)
            .with_max_distance(28.0),
    );
    let (_, s3d_2c, _, rgba_2c, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(
        uncaptured_errors.load(Ordering::SeqCst),
        0,
        "2-cascade 2048->1024 clamp on 2048-limit device emitted uncaptured wgpu validation errors"
    );
    assert_eq!(s3d_2c.shadow_passes, 2);
    assert!(s3d_2c.shadow_caster_draws > 0);
    assert_eq!(s3d_2c.shadow_atlas_bytes, 2048 * 1024 * 4);
    let l_umb_2c = luma_linear(pixel_at(&rgba_2c, vp_size.x, p_umb.0, p_umb.1));
    let l_lit_2c = luma_linear(pixel_at(&rgba_2c, vp_size.x, p_lit.0, p_lit.1));
    assert!(
        l_umb_2c < l_lit_2c * 0.45,
        "Clamped 2048x1024 2-cascade shadow must darken umbra: umb={l_umb_2c:.4} vs lit={l_lit_2c:.4}"
    );

    // (b) `one_cascade().with_resolution(4096)` on a `2048`-limit device MUST clamp per-cascade
    //     resolution to `2048` (`2048x2048` atlas = `16,777,216` B) with `0` wgpu validation errors!
    res.insert(
        DirectionalShadowSettings3d::one_cascade()
            .with_resolution(4096)
            .with_max_distance(28.0),
    );
    let (_, s3d_1c, _, rgba_1c, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(
        uncaptured_errors.load(Ordering::SeqCst),
        0,
        "1-cascade 4096->2048 clamp on 2048-limit device emitted uncaptured wgpu validation errors"
    );
    assert_eq!(s3d_1c.shadow_passes, 1);
    assert!(s3d_1c.shadow_caster_draws > 0);
    assert_eq!(s3d_1c.shadow_atlas_bytes, 2048 * 2048 * 4);
    let l_umb_1c = luma_linear(pixel_at(&rgba_1c, vp_size.x, p_umb.0, p_umb.1));
    let l_lit_1c = luma_linear(pixel_at(&rgba_1c, vp_size.x, p_lit.0, p_lit.1));
    assert!(
        l_umb_1c < l_lit_1c * 0.45,
        "Clamped 2048x2048 1-cascade shadow must darken umbra: umb={l_umb_1c:.4} vs lit={l_lit_1c:.4}"
    );

    // (c) Nit 6 (#2129) + #2147 Pins (f) & (g) + #2169 `log::Log` record capture:
    //     Unplannable degenerate camera (`near > far`) while shadows are enabled with an eligible
    //     light drops the resident atlas cleanly (`0` passes, `0` atlas bytes, rebinds
    //     `fallback_shadow_view` with `0` `on_uncaptured_error` validation errors), fires BOTH
    //     `unplannable_shadow_warning_count_3d` AND real `log::Level::Warn` records edge-triggered
    //     (`0 -> 1` without spam across consecutive degenerate frames), recovers cleanly (`1`), and
    //     re-arms (`1 -> 2`) on a second degenerate transition!
    let logger_active = ensure_unplannable_warn_recorder_installed();
    assert!(
        logger_active,
        "gpu_3d_m4 dedicated test binary must own log::set_logger to capture real log::warn! records"
    );
    let warn_records_base = captured_unplannable_warn_records();
    assert_eq!(renderer.unplannable_shadow_warning_count_3d(), 0);
    {
        let mut c = world.get::<&mut Camera3d>(cam_entity).unwrap();
        c.projection = Projection3d::Perspective {
            fov_y_radians: 44.0f32.to_radians(),
            near: 10.0,
            far: 1.0,
        };
    }
    let (_, s3d_unplan1, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(renderer.unplannable_shadow_warning_count_3d(), 1);
    assert_eq!(captured_unplannable_warn_records(), warn_records_base + 1);
    let (_, s3d_unplan2, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(
        renderer.unplannable_shadow_warning_count_3d(),
        1,
        "consecutive unplannable shadow frames must not spam warnings"
    );
    assert_eq!(
        captured_unplannable_warn_records(),
        warn_records_base + 1,
        "consecutive unplannable shadow frames must not emit duplicate log::warn! records"
    );
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(
        uncaptured_errors.load(Ordering::SeqCst),
        0,
        "degenerate-camera shadow fallback emitted uncaptured wgpu validation errors"
    );
    assert_eq!(s3d_unplan1.shadow_passes, 0);
    assert_eq!(s3d_unplan1.shadow_atlas_bytes, 0);
    assert_eq!(s3d_unplan2.shadow_passes, 0);
    assert_eq!(s3d_unplan2.shadow_atlas_bytes, 0);
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());

    {
        let mut c = world.get::<&mut Camera3d>(cam_entity).unwrap();
        c.projection = cam.projection;
    }
    let (_, s3d_recov, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(
        uncaptured_errors.load(Ordering::SeqCst),
        0,
        "shadow atlas re-creation after degenerate camera emitted uncaptured wgpu validation errors"
    );
    assert_eq!(s3d_recov.shadow_passes, 1);
    assert_eq!(s3d_recov.shadow_atlas_bytes, 2048 * 2048 * 4);
    assert!(renderer.has_resident_shadow_atlas_3d());
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(renderer.unplannable_shadow_warning_count_3d(), 1);
    assert_eq!(captured_unplannable_warn_records(), warn_records_base + 1);

    // Second degenerate transition after recovery MUST re-arm and increment `1 -> 2` (once):
    {
        let mut c = world.get::<&mut Camera3d>(cam_entity).unwrap();
        c.projection = Projection3d::Perspective {
            fov_y_radians: 44.0f32.to_radians(),
            near: 12.0,
            far: 0.5,
        };
    }
    let (_, s3d_unplan3, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(renderer.unplannable_shadow_warning_count_3d(), 2);
    assert_eq!(captured_unplannable_warn_records(), warn_records_base + 2);
    let (_, s3d_unplan4, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(renderer.unplannable_shadow_warning_count_3d(), 2);
    assert_eq!(captured_unplannable_warn_records(), warn_records_base + 2);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(
        uncaptured_errors.load(Ordering::SeqCst),
        0,
        "second degenerate-camera transition emitted uncaptured wgpu validation errors"
    );
    assert_eq!(s3d_unplan3.shadow_passes, 0);
    assert_eq!(s3d_unplan4.shadow_passes, 0);
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
}

struct UnplannableWarnRecorder {
    records: Mutex<Vec<String>>,
}

impl log::Log for UnplannableWarnRecorder {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.level() == log::Level::Warn {
            let msg = format!("{}: {}", record.target(), record.args());
            if msg.contains("directional shadows enabled with an eligible DirectionalLight, but cascade planning returned None")
                && let Ok(mut guard) = self.records.lock()
            {
                guard.push(msg);
            }
        }
    }

    fn flush(&self) {}
}

static UNPLANNABLE_WARN_RECORDER: UnplannableWarnRecorder = UnplannableWarnRecorder {
    records: Mutex::new(Vec::new()),
};
static WARN_RECORDER_INIT: OnceLock<bool> = OnceLock::new();
static WARN_RECORDER_READY: AtomicBool = AtomicBool::new(false);

fn ensure_unplannable_warn_recorder_installed() -> bool {
    let ok = *WARN_RECORDER_INIT.get_or_init(|| {
        if log::set_logger(&UNPLANNABLE_WARN_RECORDER).is_ok() {
            log::set_max_level(log::LevelFilter::Warn);
            WARN_RECORDER_READY.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    });
    ok && WARN_RECORDER_READY.load(Ordering::SeqCst)
}

fn captured_unplannable_warn_records() -> usize {
    UNPLANNABLE_WARN_RECORDER
        .records
        .lock()
        .map_or(0, |g| g.len())
}

// ---------------------------------------------------------------------------
// 6. #2147 Pins (c), (d), (e) + #2169 Item 9: High-Limit `4096` Atlas (`m12c` Kill), Cascade-1
//    Exclusive `FrontFace::Cw` + `AlphaMode3d::Mask` Variant Compilation, & Fallback Bind-Group
//    Rebind + Vulkan `generate_allocator_report()` Physical VRAM Deallocation Proof
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn gpu_m4_high_limit_4096_atlas_cascade1_variant_and_fallback_rebind_pins() {
    let (gpu_ctx, adapter_info) = gpu_with_info();
    let max_dim = gpu_ctx.device.limits().max_texture_dimension_2d;
    assert!(
        max_dim >= 4096,
        "Default GPU device must support >= 4096 2D texture dimension, got {max_dim}"
    );

    let uncaptured_errors = Arc::new(AtomicUsize::new(0));
    let err_counter = Arc::clone(&uncaptured_errors);
    gpu_ctx.device.on_uncaptured_error(Arc::new(move |err| {
        eprintln!("[gpu_3d_m4_high_limit] uncaptured wgpu error: {err}");
        err_counter.fetch_add(1, Ordering::SeqCst);
    }));

    let vp_size = UVec2::new(320, 180);
    let vp = viewport_for(vp_size, Color::from_rgba8(14, 18, 28, 255));
    let mut renderer = Renderer::new(gpu_ctx, None, &vp);

    // Sun from due East (`azimuth = 90°`, `elevation = 45°` -> `L_yup = (+1/sqrt(2), +1/sqrt(2), 0)`),
    // aligning light-space `Y_light` purely with world `+Z` so a caster at `z = -12.5` lies strictly
    // outside Cascade 0's `Z_world` slab (`split_0 ≈ 4.835 m`) and casts West (`-X`) onto `y = 0`.
    let sun = DirectionalLight::from_angles(90.0, 45.0)
        .with_color(Vec3::ONE)
        .with_intensity(1.40);
    let sky = SkyLight::new(Vec3::new(0.22, 0.30, 0.45), Vec3::new(0.14, 0.13, 0.12))
        .with_intensity(0.38);

    let mut assets = AssetServer::new("");
    let mut frame_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let border = !(8..24).contains(&x) || !(8..24).contains(&y);
            frame_rgba.extend_from_slice(&if border {
                [220, 164, 86, 255]
            } else {
                [0, 0, 0, 0]
            });
        }
    }
    let frame_tex = assets.insert(ImageAsset {
        width: 32,
        height: 32,
        rgba8: frame_rgba,
    });

    let floor_h = assets.insert(plane(Vec2::new(16.0, 32.0)));
    let mut floor_m3d = Mesh3d::single(
        floor_h,
        assets.insert(StandardMaterial3d {
            base_color: Color::from_rgba8(230, 228, 224, 255),
            shading_model: ShadingModel3d::StylizedBanded {
                bands: 3,
                wrap: 0.0,
                rim_strength: 0.0,
            },
            ..StandardMaterial3d::default()
        }),
    );
    floor_m3d.cast_shadows = false;

    let near_box_h = assets.insert(box_mesh(Vec3::new(0.9, 1.2, 0.4)));
    let opaque_ccw_mat = assets.insert(StandardMaterial3d {
        base_color: Color::from_rgba8(204, 118, 88, 255),
        double_sided: false,
        ..StandardMaterial3d::default()
    });

    // Single-sided open quad (`+Z` local normal rotated `+90°` around `+Y` -> `+X` outward world
    // normal facing the East sun) with `AlphaMode3d::Mask(0.5)` and `double_sided: false`, placed
    // EXCLUSIVELY in Cascade 1 (`z = -12.5`, well outside Cascade 0's `Z_world` slab!) with
    // mirrored `scale = (-1, 1, 1)` (`det < 0` -> `FrontFace::Cw`):
    let c1_mask_quad_h = assets.insert(single_sided_plus_z_open_quad(1.10, 1.10));
    let c1_mask_mat = assets.insert(StandardMaterial3d {
        base_color: Color::WHITE,
        base_color_texture: Some(frame_tex),
        alpha_mode: AlphaMode3d::Mask(0.5),
        double_sided: false,
        ..StandardMaterial3d::default()
    });

    let cam = Camera3d {
        projection: Projection3d::Perspective {
            fov_y_radians: 48.0f32.to_radians(),
            near: 0.2,
            far: 40.0,
        },
        ..Camera3d::default()
    };
    let cam_tf = transform_looking_at(Vec3::new(0.0, 5.2, 2.0), Vec3::new(0.0, 0.0, -9.0), Vec3::Y);

    let mut world = World::new();
    world.spawn((cam.clone(), cam_tf));
    world.spawn((sun,));
    world.spawn((Transform::from_xyz(0.0, 0.0, -10.0), floor_m3d));
    // Cascade-0-only caster (`z = -1.8`): `Opaque`, `Ccw`, `double_sided: false`
    world.spawn((
        Transform::from_xyz(-1.2, 0.6, -1.8),
        Mesh3d::single(near_box_h, opaque_ccw_mat),
    ));
    // Cascade-1-exclusive caster (`z = -12.5`): `Mask(0.5)`, `Cw` (`scale.x = -1`), `double_sided: false`
    world.spawn((
        Transform {
            position: Vec3::new(1.4, 1.10, -12.5),
            rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            scale: Vec3::new(-1.0, 1.0, 1.0),
        },
        Mesh3d::single(c1_mask_quad_h, c1_mask_mat),
    ));

    let mut res = Resources::new();
    res.insert(vp.clone());
    res.insert(assets);
    res.insert(sky);
    res.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            ..LightingSettings::default()
        },
        ..LookSettings::default()
    });
    res.insert(LightReference::new(&sun, sky));

    // (0) #2175 #3 / #2176 #3 + #2169 Item 9 (`no-rebind` kill on BOTH Vulkan AND GL):
    //     Verify exact backend-neutral `FrameShadowBinding3d` `wgpu::BindGroup` constructor
    //     generation transitions `0 -> 1 (steady 1) -> 2 (disable) -> 3 (re-enable) -> 4 (pure-2D reset)`
    //     on a fresh `Renderer` alongside Vulkan's `generate_allocator_report()` `>= 12 MiB`
    //     physical `2048x2048` `Depth24Plus` deallocation proof!
    assert_eq!(renderer.shadow_frame_bind_group_generation_3d(), 0);
    res.insert(DirectionalShadowSettings3d::disabled());
    let (_, s3d_off0, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    let _ = renderer
        .gpu()
        .device
        .poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(s3d_off0.shadow_atlas_bytes, 0);
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        0,
        "Initial fallback bind group before any shadow atlas bind must remain at generation 0"
    );
    assert_eq!(uncaptured_errors.load(Ordering::SeqCst), 0);

    if adapter_info.backend == wgpu::Backend::Vulkan {
        assert!(
            renderer.gpu().device.generate_allocator_report().is_some(),
            "Vulkan backend must expose wgpu::Device::generate_allocator_report() for physical shadow-atlas release proof"
        );
    }
    let alloc_bytes = |r: &Renderer| -> Option<u64> {
        let _ = r.gpu().device.poll(wgpu::PollType::wait_indefinitely());
        r.gpu()
            .device
            .generate_allocator_report()
            .map(|rep| rep.total_allocated_bytes)
    };
    let bytes_base_disabled = alloc_bytes(&renderer);

    // Use `with_hardware_depth_bias(1, 1.0)` here so step (1) below (default `(2, 1.75)`)
    // cleanly invalidates and re-counts its exact 2 active `(C0 Opaque/Ccw + C1 Mask/Cw)` variants.
    let rebind_2048_cfg = DirectionalShadowSettings3d::one_cascade()
        .with_resolution(2048)
        .with_max_distance(20.0)
        .with_hardware_depth_bias(1, 1.0);
    res.insert(rebind_2048_cfg);
    let (_, s3d_2048_on, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_2048_on.shadow_atlas_bytes, 2048 * 2048 * 4);
    assert!(renderer.has_resident_shadow_atlas_3d());
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        1,
        "First 2048x2048 shadow atlas bind must increment generation 0 -> 1"
    );
    // Steady-state frame at the same `2048x2048` atlas size MUST NOT rebuild `frame_bind_group`:
    let (_, s3d_2048_steady, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_2048_steady.shadow_atlas_bytes, 2048 * 2048 * 4);
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        1,
        "Steady-state 2048x2048 shadow frame must keep generation steady at 1"
    );
    let bytes_with_2048_atlas = alloc_bytes(&renderer);
    if let (Some(base_b), Some(active_b)) = (bytes_base_disabled, bytes_with_2048_atlas) {
        assert!(
            active_b >= base_b + 12_000_000,
            "Allocating 2048x2048 Depth24Plus shadow atlas must raise Vulkan total_allocated_bytes by >= 12 MB (base={base_b}, active={active_b})"
        );
    }

    res.insert(DirectionalShadowSettings3d::disabled());
    let (_, s3d_off, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_off.shadow_atlas_bytes, 0);
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        2,
        "Disabling shadows must invoke create_frame_bind_group(fallback_view) and advance generation 1 -> 2 (no-rebind kill on Vulkan & GL)"
    );
    // Steady-state disabled frame MUST keep generation at `2`:
    let (_, _, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(renderer.shadow_frame_bind_group_generation_3d(), 2);
    let bytes_after_disable = alloc_bytes(&renderer);
    if let (Some(active_b), Some(after_off_b)) = (bytes_with_2048_atlas, bytes_after_disable) {
        assert!(
            active_b.saturating_sub(after_off_b) >= 12_000_000,
            "Disabling shadows must rebind fallback_shadow_view and free >= 12 MB of Vulkan shadow-atlas memory (active={active_b}, after_disable={after_off_b})"
        );
    }
    assert_eq!(uncaptured_errors.load(Ordering::SeqCst), 0);

    res.insert(rebind_2048_cfg);
    let (_, s3d_rearm, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_rearm.shadow_atlas_bytes, 2048 * 2048 * 4);
    assert!(renderer.has_resident_shadow_atlas_3d());
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        3,
        "Re-enabling shadows must rebuild frame_bind_group and advance generation 2 -> 3"
    );
    let bytes_rearmed = alloc_bytes(&renderer);
    if let (Some(after_off_b), Some(rearm_b)) = (bytes_after_disable, bytes_rearmed) {
        assert!(
            rearm_b >= after_off_b + 12_000_000,
            "Re-arming 2048x2048 shadow atlas must re-allocate >= 12 MB on Vulkan (before={after_off_b}, rearmed={rearm_b})"
        );
    }

    let empty_2d_world = World::new();
    let mut res_2d_only = Resources::new();
    res_2d_only.insert(vp.clone());
    let (_, s3d_pure2d, _, _, has_3d) =
        render_external(&mut renderer, &empty_2d_world, &res_2d_only, vp_size, true);
    assert!(!has_3d);
    assert_eq!(s3d_pure2d, RenderStats3d::default());
    assert!(!renderer.has_resident_shadow_atlas_3d());
    assert!(renderer.shadow_bind_group_uses_fallback_3d());
    assert_eq!(
        renderer.shadow_frame_bind_group_generation_3d(),
        4,
        "Pure-2D reset_inactive_frame must invoke create_frame_bind_group(fallback_view) and advance generation 3 -> 4 (no-rebind kill on Vulkan & GL)"
    );
    let (_, _, _, _, _) =
        render_external(&mut renderer, &empty_2d_world, &res_2d_only, vp_size, true);
    assert_eq!(renderer.shadow_frame_bind_group_generation_3d(), 4);
    let bytes_after_pure2d = alloc_bytes(&renderer);
    if let (Some(rearm_b), Some(pure2d_b)) = (bytes_rearmed, bytes_after_pure2d) {
        assert!(
            rearm_b.saturating_sub(pure2d_b) >= 12_000_000,
            "Pure-2D reset_inactive_frame must rebind fallback_shadow_view and free >= 12 MB of Vulkan shadow-atlas memory (rearmed={rearm_b}, pure2d={pure2d_b})"
        );
    }
    assert_eq!(uncaptured_errors.load(Ordering::SeqCst), 0);

    // (1) Pin (d): Cascade 1 (`ci = 1 > 0`) MUST compile & draw its exclusive `Cw` + `Mask` variant!
    let c1_variant_cfg = DirectionalShadowSettings3d::two_cascades()
        .with_resolution(512)
        .with_max_distance(20.0);
    let plan_c1 = compute_stabilized_directional_cascades(
        &cam,
        &cam_tf,
        vp_size.x as f32 / vp_size.y as f32,
        Vec3::new(
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
        ),
        &c1_variant_cfg.config,
    )
    .unwrap();
    let c1_caster_aabb =
        engine_mesh::Aabb3d::new(Vec3::new(1.35, 0.0, -13.60), Vec3::new(1.45, 2.20, -11.40));
    assert!(
        !plan_c1.cascades[0].intersects_aabb_shadow_caster(&c1_caster_aabb)
            && plan_c1.cascades[1].intersects_aabb_shadow_caster(&c1_caster_aabb),
        "Mirrored Mask caster must lie exclusively in Cascade 1 (split_0={})",
        plan_c1.cascades[0].split_far
    );

    res.insert(c1_variant_cfg);
    let (_, s3d_c1, _, rgba_c1, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_c1.shadow_passes, 2);
    assert_eq!(
        s3d_c1.shadow_pipeline_variants_compiled, 2,
        "Expected exactly 2 compiled variants (1 C0 Opaque/Ccw + 1 C1 Mask/Cw), got {}",
        s3d_c1.shadow_pipeline_variants_compiled
    );
    assert!(renderer.has_resident_shadow_atlas_3d());
    assert!(!renderer.shadow_bind_group_uses_fallback_3d());

    let p_lit_c1 = world_to_pixel(Vec3::new(-2.2, 0.0, -12.5), &cam, &cam_tf, vp_size).unwrap();
    // At `45°` East sun (`L_yup = (+s, +s, 0)`), height `y` on `x = 1.4` casts West (`-X`) onto `1.4 - y`:
    // - Bottom border (`y in [0.0, 0.55]`) casts onto `x in [0.85, 1.40]` -> probe `x = 1.12`
    // - Open centre hole (`y in [0.55, 1.65]`) casts onto `x in [-0.25, 0.85]` -> probe `x = 0.30`
    let p_c1_frame = world_to_pixel(Vec3::new(1.12, 0.0, -12.5), &cam, &cam_tf, vp_size).unwrap();
    let p_c1_hole = world_to_pixel(Vec3::new(0.30, 0.0, -12.5), &cam, &cam_tf, vp_size).unwrap();
    let l_lit_c1 = luma_linear(pixel_at(&rgba_c1, vp_size.x, p_lit_c1.0, p_lit_c1.1));
    let l_frame_c1 = luma_linear(pixel_at(&rgba_c1, vp_size.x, p_c1_frame.0, p_c1_frame.1));
    let l_hole_c1 = luma_linear(pixel_at(&rgba_c1, vp_size.x, p_c1_hole.0, p_c1_hole.1));
    assert!(
        l_frame_c1 < l_lit_c1 * 0.45 && l_hole_c1 > l_lit_c1 * 0.90,
        "Cascade-1-exclusive mirrored Mask(0.5) cutout failed: frame={l_frame_c1:.4}, hole={l_hole_c1:.4}, lit={l_lit_c1:.4}"
    );

    // (2) Pin (c) (`m12c` kill): On a `>= 4096`-limit device, `two_cascades().with_resolution(2048)`
    //     MUST allocate the full `4096x2048` (`33,554,432` B) atlas (`atlas_width = 4096 > 2048`,
    //     killing any `max_tex_dim = 2048` hardcode!), while `one_cascade().with_resolution(4096)`
    //     clamps per-cascade `S` at `MAX_SHADOW_CASCADE_RESOLUTION = 2048` (`2048x2048` = `16,777,216` B)!
    res.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(2048)
            .with_max_distance(20.0),
    );
    let (_, s3d_4096_2c, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_4096_2c.shadow_passes, 2);
    assert_eq!(
        s3d_4096_2c.shadow_atlas_bytes,
        4096 * 2048 * 4,
        "2-cascade 2048 resolution on >=4096 device must not hardcode-clamp to 2048x1024"
    );

    res.insert(
        DirectionalShadowSettings3d::one_cascade()
            .with_resolution(4096)
            .with_max_distance(20.0),
    );
    let (_, s3d_4096_1c, _, _, _) = render_external(&mut renderer, &world, &res, vp_size, true);
    assert_eq!(s3d_4096_1c.shadow_passes, 1);
    let max_s = u64::from(engine_mesh::MAX_SHADOW_CASCADE_RESOLUTION);
    assert_eq!(
        s3d_4096_1c.shadow_atlas_bytes,
        max_s * max_s * 4,
        "1-cascade 4096 request must clamp per-cascade S at MAX_SHADOW_CASCADE_RESOLUTION (2048x2048)"
    );
    assert_eq!(uncaptured_errors.load(Ordering::SeqCst), 0);
}
