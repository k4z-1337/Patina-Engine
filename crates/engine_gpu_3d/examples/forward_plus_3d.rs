//! Dual-target native + browser Wasm proof for `engine_gpu_3d`
//! (Clustered Forward+ Textured Normal-Mapped PBR + Cel + Outlines + HDR Bloom + GPU-Skinned GLB).

use engine_gpu_3d::{
    AnimationClip3d, Camera3d, DebugView3d, DirectionalLight3d, DrawItem3d, Fog3dSettings,
    InstancedBatch3d, Material3d, MaterialTexturesHandle3d, MeshHandle3d, MeshInstance3d,
    PointLight3d, PostFx3dSettings, Renderer3d, Scene3d, Skeleton3d, SkinPalette3d, TonemapMode,
    encode_glb_with_textures, generate_articulated_pillar, generate_box,
    generate_brushed_stone_textures, generate_ground_plane, generate_painted_cel_textures,
    generate_riveted_metal_textures, generate_uv_sphere, parse_glb,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

#[derive(Clone)]
struct ShowcaseAssets {
    floor: MeshHandle3d,
    pedestal: MeshHandle3d,
    hero: MeshHandle3d,
    accent: MeshHandle3d,
    skinned_totem: MeshHandle3d,
    skeleton: Skeleton3d,
    clip: AnimationClip3d,
    stone_tex: MaterialTexturesHandle3d,
    metal_tex: MaterialTexturesHandle3d,
    cel_tex: MaterialTexturesHandle3d,
    totem_glb_tex: MaterialTexturesHandle3d,
}

fn upload_showcase_assets(
    renderer: &mut Renderer3d,
    gpu: &mut engine_gpu::GpuDevice,
) -> Result<ShowcaseAssets, engine_gpu::GpuError> {
    let floor = renderer.upload_mesh(gpu, "floor", &generate_ground_plane(8.5, 8.5))?;
    let pedestal = renderer.upload_mesh(gpu, "pedestal", &generate_box([1.05, 0.15, 1.05]))?;
    let hero = renderer.upload_mesh(gpu, "hero_sphere", &generate_uv_sphere(0.88, 32, 20))?;
    let accent = renderer.upload_mesh(gpu, "accent_sphere", &generate_uv_sphere(0.42, 24, 16))?;

    let (raw_totem, raw_skel, raw_clip) = generate_articulated_pillar(1.85, 0.22, 20, 14);
    let totem_png_set = generate_painted_cel_textures(64);
    let glb_bytes = encode_glb_with_textures(
        "skinned_totem",
        &raw_totem,
        &Material3d::pbr([0.92, 0.34, 0.72], 0.0, 0.4),
        Some(&totem_png_set),
        Some(&raw_skel),
        Some(&raw_clip),
    );
    let parsed_glb =
        parse_glb(&glb_bytes).map_err(|e| engine_gpu::GpuError::InvalidDescriptor {
            field: "glb",
            detail: e.to_string(),
        })?;
    let decoded_totem_tex = parsed_glb.build_pbr_texture_set(0).ok_or_else(|| {
        engine_gpu::GpuError::InvalidDescriptor {
            field: "glb.images",
            detail: "expected embedded PNG textures in GLB".to_owned(),
        }
    })?;
    let skinned_totem =
        renderer.upload_mesh(gpu, "glb_skinned_totem", &parsed_glb.primitives[0].mesh)?;
    let skeleton = parsed_glb.skeleton.unwrap_or(raw_skel);
    let clip = parsed_glb.animations.into_iter().next().unwrap_or(raw_clip);

    let stone_tex =
        renderer.upload_pbr_texture_set(gpu, "stone", &generate_brushed_stone_textures(64))?;
    let metal_tex =
        renderer.upload_pbr_texture_set(gpu, "metal", &generate_riveted_metal_textures(64))?;
    let cel_tex =
        renderer.upload_pbr_texture_set(gpu, "cel_paint", &generate_painted_cel_textures(64))?;
    let totem_glb_tex =
        renderer.upload_pbr_texture_set(gpu, "glb_totem_png", &decoded_totem_tex)?;
    Ok(ShowcaseAssets {
        floor,
        pedestal,
        hero,
        accent,
        skinned_totem,
        skeleton,
        clip,
        stone_tex,
        metal_tex,
        cel_tex,
        totem_glb_tex,
    })
}

fn build_showcase_scene(assets: &ShowcaseAssets) -> Scene3d {
    let mut floor_mat = Material3d::pbr([0.36, 0.39, 0.44], 0.05, 0.72);
    floor_mat.checker_scale = 12.0;

    let pbr_pedestal = Material3d::pbr([0.38, 0.42, 0.48], 0.90, 0.65).with_textures(
        assets.metal_tex,
        2.0,
        1.0,
        true,
    );
    let mut cel_pedestal = Material3d::cel([0.32, 0.36, 0.48], [0.65, 0.85, 1.0], 0.25);
    cel_pedestal.outline_width = 0.0;

    let pbr_hero = Material3d::pbr([0.92, 0.38, 0.28], 0.22, 0.58).with_textures(
        assets.stone_tex,
        2.0,
        1.0,
        true,
    );
    let cel_hero = Material3d::cel([0.24, 0.66, 0.94], [0.85, 0.95, 1.0], 0.55).with_textures(
        assets.cel_tex,
        1.5,
        0.45,
        false,
    );

    let mut pbr_gold = Material3d::pbr([0.96, 0.76, 0.26], 0.92, 0.18);
    pbr_gold.emissive_or_rim = [1.8, 1.25, 0.25];
    let cel_emerald = Material3d::cel([0.24, 0.84, 0.48], [0.95, 1.0, 0.75], 0.50);
    let cel_totem = Material3d::cel([0.92, 0.34, 0.72], [1.0, 0.85, 0.96], 0.55).with_textures(
        assets.totem_glb_tex,
        1.5,
        0.55,
        false,
    );

    let mut skin_palette = SkinPalette3d::default();
    let pose = assets.clip.sample_pose(&assets.skeleton, 0.5, true);
    assets
        .skeleton
        .compute_skin_palette(&pose, &mut skin_palette, 0);

    let mut colonnade_instances = Vec::with_capacity(14);
    for idx in 0..12u32 {
        let t = f32::from(u16::try_from(idx).unwrap_or(0)) / 11.0;
        let angle = -1.32 + t * 2.64;
        let x = f64::from(angle.sin()) * 3.65;
        let z = -f64::from(angle.cos()) * 3.10 - 0.35;
        let tint = [
            0.95 - 0.55 * t,
            0.72 + 0.16 * (1.0 - (t - 0.5).abs() * 2.0),
            0.45 + 0.50 * t,
        ];
        colonnade_instances.push(MeshInstance3d::new(
            [x, 0.36, z],
            -angle,
            [0.16, 2.4, 0.16],
            tint,
        ));
    }
    // Two behind-camera bollards culled per-instance before GPU upload.
    colonnade_instances.push(MeshInstance3d::new(
        [0.0, 0.36, 24.0],
        0.0,
        [0.16, 2.4, 0.16],
        [1.0, 1.0, 1.0],
    ));
    colonnade_instances.push(MeshInstance3d::new(
        [3.0, 0.36, 28.0],
        0.0,
        [0.16, 2.4, 0.16],
        [1.0, 1.0, 1.0],
    ));
    let colonnade_mat = Material3d::pbr([0.82, 0.84, 0.88], 0.18, 0.55).with_textures(
        assets.stone_tex,
        1.5,
        0.75,
        true,
    );

    Scene3d {
        camera: Camera3d {
            position_world: [0.0, 2.05, 6.2],
            target_world: [0.0, 0.92, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 42.0_f32.to_radians(),
            near: 0.2,
            far: 80.0,
        },
        projection: engine_gpu_3d::ProjectionMode3d::Perspective,
        sun: DirectionalLight3d {
            direction_to_light: [0.55, 0.92, 0.36],
            color: [1.0, 0.96, 0.88],
            intensity: 2.5,
            shadow_extent: 4.5,
            shadow_far_extent: 13.0,
            csm_split_distance: 7.2,
            csm_max_distance: 28.0,
            shadow_distance: 14.0,
            shadow_focus_world: [0.0, 0.6, 0.0],
            stabilize_texels: true,
        },
        sky_horizon: [0.46, 0.68, 0.95],
        sky_zenith: [0.08, 0.22, 0.60],
        ground_ambient: [0.12, 0.13, 0.17],
        exposure: 1.05,
        tonemap_mode: TonemapMode::AcesFitted,
        post_fx: PostFx3dSettings::default(),
        bloom_threshold: 0.95,
        bloom_intensity: 0.42,
        ssao_radius: 0.90,
        ssao_intensity: 1.15,
        ssr_max_distance: 14.0,
        ssr_intensity: 0.85,
        ssr_thickness: 0.65,
        ssr_max_roughness: 0.55,
        debug_view: DebugView3d::Lit,
        custom_sh_irradiance: None,
        skin_palette,
        point_lights: vec![
            PointLight3d {
                position_world: [-2.7, 1.35, 1.4],
                color: [1.0, 0.56, 0.22],
                intensity: 5.5,
                radius: 3.4,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: [2.7, 1.35, 1.4],
                color: [0.24, 0.82, 1.0],
                intensity: 5.5,
                radius: 3.4,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: [-0.8, 0.65, 2.0],
                color: [0.98, 0.25, 0.68],
                intensity: 3.6,
                radius: 2.6,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
            PointLight3d {
                position_world: [0.9, 0.65, 2.0],
                color: [0.30, 0.98, 0.52],
                intensity: 3.6,
                radius: 2.6,
                casts_shadow: false,
                shadow_bias: 0.0025,
            },
        ],
        spot_lights: Vec::new(),
        fog: Fog3dSettings::default(),
        debug_lines: engine_gpu_3d::DebugLines3d::default(),
        billboards: engine_gpu_3d::BillboardBatch3d::default(),
        decals: engine_gpu_3d::DecalBatch3d::default(),
        water_planes: Vec::new(),
        sky_atmosphere: engine_gpu_3d::SkyAtmosphere3d::default(),
        volumetric_light: engine_gpu_3d::VolumetricLight3dSettings::default(),
        dof: engine_gpu_3d::DepthOfField3dSettings::default(),
        fxaa: engine_gpu_3d::Fxaa3dSettings::default(),
        selection: engine_gpu_3d::SelectionOutline3dSettings::default(),
        foliage_fields: Vec::new(),
        instanced_batches: vec![InstancedBatch3d {
            mesh: assets.pedestal,
            material: colonnade_mat,
            casts_shadow: true,
            instances: colonnade_instances,
        }],
        items: vec![
            DrawItem3d {
                mesh: assets.floor,
                position_world: [0.0, 0.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: floor_mat,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.pedestal,
                position_world: [-1.85, 0.15, 0.0],
                rotation_y_radians: 0.15,
                scale: [1.0, 1.0, 1.0],
                material: pbr_pedestal,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.pedestal,
                position_world: [1.85, 0.15, 0.0],
                rotation_y_radians: -0.15,
                scale: [1.0, 1.0, 1.0],
                material: cel_pedestal,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.hero,
                position_world: [-1.85, 1.18, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_hero,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.hero,
                position_world: [1.85, 1.18, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_hero,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: [-0.68, 0.42, 1.15],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_gold,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: [0.68, 0.42, 1.15],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_emerald,
                casts_shadow: true,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.skinned_totem,
                position_world: [0.0, 0.0, -1.15],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_totem,
                casts_shadow: true,
                skin_joint_base: Some(0),
            },
            // Translucent frosted-crystal PBR orb (back-to-front sorted HDR alpha blend!)
            DrawItem3d {
                mesh: assets.accent,
                position_world: [0.0, 0.56, 1.85],
                rotation_y_radians: 0.0,
                scale: [0.85, 0.85, 0.85],
                material: Material3d::pbr_transparent([0.32, 0.86, 1.0], 0.05, 0.12, 0.42),
                casts_shadow: false,
                skin_joint_base: None,
            },
            // Off-frustum items culled by GPU @compute (WebGPU) or CPU fallback (WebGL2).
            DrawItem3d {
                mesh: assets.hero,
                position_world: [0.0, 1.5, 22.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: pbr_hero,
                casts_shadow: false,
                skin_joint_base: None,
            },
            DrawItem3d {
                mesh: assets.accent,
                position_world: [32.0, 1.0, 0.0],
                rotation_y_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                material: cel_emerald,
                casts_shadow: false,
                skin_joint_base: None,
            },
        ],
        item_transforms: Vec::new(),
        batch_instance_transforms: Vec::new(),
        ..Scene3d::default()
    }
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu =
        engine_gpu::GpuDevice::new_headless_blocking(&engine_gpu::NegotiationPolicy::default())
            .expect("headless GpuDevice init failed");
    println!("{}", gpu.diagnostic_report());

    let mut renderer = Renderer3d::new(
        &mut gpu,
        engine_gpu_3d::Renderer3dConfig {
            width: WIDTH,
            height: HEIGHT,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: true,
            enable_ssr: true,
            enable_cel_outlines: true,
            enable_bloom: true,
            msaa_samples: 4,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let assets = upload_showcase_assets(&mut renderer, &mut gpu).expect("asset upload failed");
    let scene = build_showcase_scene(&assets);

    let (stats, timings) = renderer
        .render_frame(&mut gpu, &scene, None)
        .expect("render_frame failed");
    println!(
        "3D frame stats: {}",
        serde_json::to_string_pretty(&stats).unwrap()
    );
    if let Some(t) = timings {
        println!("3D frame timings: {t:?}");
    }

    let rgba = gpu
        .readback_rgba8(renderer.ldr_output_texture())
        .expect("readback failed");

    if let Some(out_path) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out_path).expect("failed to create output PNG");
        let w = std::io::BufWriter::new(file);
        let mut enc = png::Encoder::new(w, WIDTH, HEIGHT);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("PNG header write failed");
        writer
            .write_image_data(&rgba)
            .expect("PNG data write failed");
        println!("Saved {out_path} ({WIDTH}x{HEIGHT})");
    }

    // The width-independent checks `verify_browser.py --scene forward_plus_3d` enforces: compute
    // cluster culling runs exactly when the tier has compute and storage buffers (WebGPU yes,
    // WebGL2 no), and the cross-width golden digest matches on this pointer width too.
    let caps = gpu.capabilities();
    let expect_compute_clusters = caps.has_compute && caps.has_storage_buffers;
    assert_eq!(
        stats.used_compute_clusters, expect_compute_clusters,
        "forward_plus_3d native proof: used_compute_clusters on {:?} {:?} ({}) with \
         has_compute={} has_storage_buffers={}",
        caps.backend, caps.tier, caps.adapter_name, caps.has_compute, caps.has_storage_buffers,
    );
    let digest = engine_gpu_3d::cross_width_golden_digest();
    assert_eq!(
        digest,
        engine_gpu_3d::EXPECTED_CROSS_WIDTH_DIGEST,
        "forward_plus_3d native proof: cross-width golden digest on {}-bit {:?}: got {digest:#018x}, \
         expected {:#018x}",
        usize::BITS,
        caps.backend,
        engine_gpu_3d::EXPECTED_CROSS_WIDTH_DIGEST,
    );
    println!(
        "forward_plus_3d native proof: used_compute_clusters={} and cross-width digest {digest:#018x} passed",
        stats.used_compute_clusters
    );

    renderer.destroy(&mut gpu).expect("renderer destroy failed");
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod wasm_entry {
    use engine_gpu::{GpuDevice, NegotiationPolicy, SurfaceConfig};
    use engine_gpu_3d::{Renderer3d, Renderer3dConfig};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;

    use super::{HEIGHT, WIDTH, build_showcase_scene, upload_showcase_assets};

    #[wasm_bindgen(start)]
    pub fn start() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
        wasm_bindgen_futures::spawn_local(async {
            if let Err(err) = run_browser_proof().await {
                log::error!("forward_plus_3d browser error: {err}");
                if let Some(canvas) = find_canvas() {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err);
                }
            }
        });
    }

    fn find_canvas() -> Option<web_sys::HtmlCanvasElement> {
        let doc = web_sys::window()?.document()?;
        doc.get_element_by_id("engine-canvas")?
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .ok()
    }

    async fn run_browser_proof() -> Result<(), String> {
        let canvas = find_canvas().ok_or_else(|| "missing #engine-canvas".to_owned())?;
        let surface_cfg = SurfaceConfig {
            width: WIDTH,
            height: HEIGHT,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) =
            GpuDevice::new_for_canvas(canvas.clone(), &surface_cfg, &NegotiationPolicy::default())
                .await
                .map_err(|e| e.to_string())?;

        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: WIDTH,
                height: HEIGHT,
                shadow_map_size: 512,
                enable_shadows: true,
                enable_ssao: true,
                enable_ssr: true,
                enable_cel_outlines: true,
                enable_bloom: true,
                msaa_samples: 1,
                force_cpu_clusters: false,
                force_cpu_culling: false,
                enable_hiz_occlusion: false,
                force_table_mode: None,
                present_format: Some(surface.format()),
            },
        )
        .map_err(|e| e.to_string())?;

        let assets = upload_showcase_assets(&mut renderer, &mut gpu).map_err(|e| e.to_string())?;
        let scene = build_showcase_scene(&assets);

        let frame = surface
            .acquire(&gpu)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "surface did not return a frame".to_owned())?;
        let (stats, _) = renderer
            .render_frame(&mut gpu, &scene, Some(&frame))
            .map_err(|e| e.to_string())?;
        gpu.present(frame);

        // Exercise `encode_to_target` sub-viewport `LoadOp::Load`, `*Srgb` external target pipelines
        // (Tonemap, FXAA, SelectionOutline), `StylizedBanded`, and `bridge25d` on real browser WebGPU & WebGL2.
        {
            let ppm = engine_gpu_3d::PixelsPerMeter3d::DEFAULT_32;
            let (cam_25d, proj_25d) =
                ppm.oblique_camera_from_2d_view([3_200_000.0, 3_200_000.0], 0.0, 36, 1.0);
            let mut bridge_scene = scene.clone();
            bridge_scene.camera = cam_25d;
            bridge_scene.projection = proj_25d;
            bridge_scene.global_lamp_scale = 1.25;
            if let Some(first) = bridge_scene.items.first_mut() {
                first.position_world = ppm.xyh_px_to_yup_meters([3_200_000.0, 3_200_000.0, 16.0]);
                first.material =
                    engine_gpu_3d::Material3d::stylized_banded([0.85, 0.36, 0.24], 4, 0.25, 0.4);
            }
            for fmt in [
                engine_gpu::TextureFormat::Rgba8Unorm,
                engine_gpu::TextureFormat::Rgba8UnormSrgb,
            ] {
                let ext_tex = gpu
                    .create_texture(&engine_gpu::TextureDesc {
                        label: format!("browser_ext_bridge_{fmt:?}"),
                        width: 66,
                        height: 38,
                        mip_levels: 1,
                        format: fmt,
                        usage: engine_gpu::TextureUsage::RENDER_ATTACHMENT
                            | engine_gpu::TextureUsage::SAMPLED,
                        ..engine_gpu::TextureDesc::default()
                    })
                    .map_err(|e| format!("ext_tex {fmt:?}: {e}"))?;
                for mode in 0..3_u8 {
                    let mut mode_scene = bridge_scene.clone();
                    mode_scene.fxaa.enabled = mode >= 1;
                    mode_scene.selection.enabled = mode == 2;
                    if mode == 2 {
                        mode_scene.selection.selected_items = vec![0];
                    }
                    let mut enc = gpu.create_encoder("browser_ext_bridge_enc");
                    renderer
                        .encode_to_target(
                            &mut gpu,
                            &mut enc,
                            &mode_scene,
                            engine_gpu_3d::ExternalTarget3d {
                                texture: ext_tex,
                                format: fmt,
                                target_size_px: [66, 38],
                                viewport_rect_px: [1, 1, 64, 36],
                                load_op: if mode == 0 {
                                    engine_gpu_3d::TargetLoadOp3d::Clear(
                                        engine_gpu::ClearColor::BLACK,
                                    )
                                } else {
                                    engine_gpu_3d::TargetLoadOp3d::Load
                                },
                            },
                        )
                        .map_err(|e| format!("encode_to_target({fmt:?}, mode={mode}): {e}"))?;
                    gpu.try_submit(enc)
                        .map_err(|e| format!("submit({fmt:?}, mode={mode}): {e}"))?;
                }
                gpu.destroy_texture(ext_tex)
                    .map_err(|e| format!("destroy ext_tex {fmt:?}: {e}"))?;
            }

            // Slice 44 Route A1 browser preflight: `encode_oblique_shared_depth` into
            // `(Rgba8Unorm, Some(R8Unorm lamp_share), Depth24PlusStencil8)` at +100 km on WebGPU & WebGL2!
            let sd_color = gpu
                .create_texture(&engine_gpu::TextureDesc {
                    label: "browser_s44_shared_color".to_owned(),
                    width: 66,
                    height: 38,
                    format: engine_gpu::TextureFormat::Rgba8Unorm,
                    usage: engine_gpu::TextureUsage::RENDER_ATTACHMENT
                        | engine_gpu::TextureUsage::SAMPLED,
                    ..engine_gpu::TextureDesc::default()
                })
                .map_err(|e| format!("sd_color: {e}"))?;
            let sd_share = gpu
                .create_texture(&engine_gpu::TextureDesc {
                    label: "browser_s44_shared_share".to_owned(),
                    width: 66,
                    height: 38,
                    format: engine_gpu::TextureFormat::R8Unorm,
                    usage: engine_gpu::TextureUsage::RENDER_ATTACHMENT
                        | engine_gpu::TextureUsage::SAMPLED,
                    ..engine_gpu::TextureDesc::default()
                })
                .map_err(|e| format!("sd_share: {e}"))?;
            let sd_ds = gpu
                .create_texture(&engine_gpu::TextureDesc {
                    label: "browser_s44_shared_ds".to_owned(),
                    width: 66,
                    height: 38,
                    format: engine_gpu::TextureFormat::Depth24PlusStencil8,
                    usage: engine_gpu::TextureUsage::RENDER_ATTACHMENT,
                    ..engine_gpu::TextureDesc::default()
                })
                .map_err(|e| format!("sd_ds: {e}"))?;
            let (sd_cam, sd_proj) = ppm.oblique_camera_for_scene_target_2d(
                [66, 38],
                [3_200_000 - 33, 3_200_000 - 19],
                1,
                1,
            );
            let mut sd_scene = bridge_scene.clone();
            sd_scene.camera = sd_cam;
            sd_scene.projection = sd_proj;
            let mut sd_enc = gpu.create_encoder("browser_s44_shared_depth_enc");
            let op_st = renderer
                .encode_oblique_shared_depth(
                    &mut gpu,
                    &mut sd_enc,
                    &sd_scene,
                    engine_gpu_3d::SharedDepthTarget3d {
                        color: sd_color,
                        lamp_share: Some(sd_share),
                        depth_stencil: sd_ds,
                        target_size_px: [66, 38],
                        viewport_rect_px: None,
                        scissor_rect_px: None,
                        clear_color: Some(engine_gpu::ClearColor::BLACK),
                        clear_depth: Some(1.0),
                    },
                    engine_gpu_3d::SharedDepthPhase3d::OpaqueAndMask,
                )
                .map_err(|e| format!("encode_oblique_shared_depth(OpaqueAndMask): {e}"))?;
            let tr_st = renderer
                .encode_oblique_shared_depth(
                    &mut gpu,
                    &mut sd_enc,
                    &sd_scene,
                    engine_gpu_3d::SharedDepthTarget3d {
                        color: sd_color,
                        lamp_share: Some(sd_share),
                        depth_stencil: sd_ds,
                        target_size_px: [66, 38],
                        viewport_rect_px: None,
                        scissor_rect_px: None,
                        clear_color: None,
                        clear_depth: None,
                    },
                    engine_gpu_3d::SharedDepthPhase3d::Transparent,
                )
                .map_err(|e| format!("encode_oblique_shared_depth(Transparent): {e}"))?;
            gpu.try_submit(sd_enc)
                .map_err(|e| format!("submit(shared_depth): {e}"))?;
            if op_st.forward_draws == 0 || tr_st.shadow_draws != 0 {
                return Err(format!(
                    "Slice 44 shared_depth stats mismatch: op={op_st:?}, tr={tr_st:?}"
                ));
            }
            gpu.destroy_texture(sd_ds)
                .map_err(|e| format!("destroy sd_ds: {e}"))?;
            gpu.destroy_texture(sd_share)
                .map_err(|e| format!("destroy sd_share: {e}"))?;
            gpu.destroy_texture(sd_color)
                .map_err(|e| format!("destroy sd_color: {e}"))?;

            // Slice 45 (`ADR-0011` +100 km 3D forward/inverse pin projection + cross-width `.zip` bundle check):
            let far_cam = engine_gpu_3d::Camera3d {
                position_world: [100_000.0, 50.0, 100_000.0],
                target_world: [100_000.0, 48.0, 99_990.0],
                up: [0.0, 1.0, 0.0],
                fov_y_radians: 60.0_f32.to_radians(),
                near: 0.05,
                far: 2_000_000.0,
            };
            let pt_world = [100_001.25, 49.5, 99_985.0];
            let (px_xy, ndc_z) = engine_gpu_3d::project_world_to_pixel_3d(
                pt_world,
                [640, 360],
                &far_cam,
                engine_gpu_3d::ProjectionMode3d::Perspective,
            )
            .ok_or("project_world_to_pixel_3d returned None")?;
            let round_pt = engine_gpu_3d::unproject_pixel_depth_3d(
                px_xy,
                [640, 360],
                ndc_z,
                &far_cam,
                engine_gpu_3d::ProjectionMode3d::Perspective,
            )
            .ok_or("unproject_pixel_depth_3d returned None")?;
            for c in 0..3 {
                if (round_pt[c] - pt_world[c]).abs() > 1.0e-7 {
                    return Err(format!(
                        "Slice 45 +100km 3D projection round-trip drift: got {round_pt:?}, expected {pt_world:?}"
                    ));
                }
            }
            let mini = engine_gpu::CapturedImageRgba8::new(8, 8, vec![42_u8; 8 * 8 * 4])
                .map_err(|e| format!("CapturedImageRgba8: {e}"))?;
            let ann = mini.annotate_pin(&engine_gpu::CaptureAnnotationSpec {
                kind: engine_gpu::PinMarkerKind::Point,
                anchor_px: [4.0, 4.0],
                region_box_px: None,
                hit_aabb_px: None,
                foot_contact_px: None,
                badge_text: "WASM32".to_owned(),
            });
            let png_bytes = ann
                .encode_png_rgba8()
                .map_err(|e| format!("encode_png_rgba8: {e}"))?;
            let zip_bundle = engine_gpu::encode_capture_bundle_zip(&[
                engine_gpu::CaptureBundleEntry {
                    filename: "frame_annotated.png",
                    bytes: &png_bytes,
                },
                engine_gpu::CaptureBundleEntry {
                    filename: "comment.json",
                    bytes: br#"{"wasm32":true}"#,
                },
            ])
            .map_err(|e| format!("encode_capture_bundle_zip: {e}"))?;
            if zip_bundle.included_files != ["comment.json", "frame_annotated.png"]
                || zip_bundle.sha256.len() != 64
            {
                return Err("Slice 45 wasm32 zip bundle invariant failed".to_owned());
            }

            // Slice 46 (`AsyncTimestampRing`, `GpuDiagnosticsSnapshot`, `FrameBudgetPolicy`, HUD panel rasterizer on wasm32):
            let mut ts_ring = engine_gpu::AsyncTimestampRing::new(2);
            let ts_enc = gpu.create_encoder("browser_s46_ts_enc");
            let _ = ts_ring
                .submit_timed_async(&gpu, 1, ts_enc)
                .map_err(|e| format!("submit_timed_async: {e}"))?;
            let _ = ts_ring
                .poll_completed(&gpu)
                .map_err(|e| format!("poll_completed: {e}"))?;
            ts_ring.destroy();
            let mut prof = engine_gpu::RollingFrameProfiler::new(60);
            prof.record_frame_ns(8_500_000, engine_gpu::TimingSource::CpuOnly);
            let snap =
                prof.snapshot_diagnostics(&gpu, Vec::new(), Vec::new(), stats.total_draw_calls());
            let hud_panel = engine_gpu::diagnostics_hud_panel_rgba8(
                &snap,
                &prof.history_ns(),
                &engine_gpu::FrameBudgetPolicy::webgpu_60hz(),
                &engine_gpu::HudOverlaySpec::default(),
            );
            if hud_panel.width != engine_gpu::DIAGNOSTICS_HUD_BASE_WIDTH_PX
                || hud_panel.height != engine_gpu::DIAGNOSTICS_HUD_BASE_HEIGHT_PX
                || snap.memory.total_live_vram_bytes() == 0
            {
                return Err("Slice 46 wasm32 diagnostics snapshot/HUD check failed".to_owned());
            }
        }
        let _ = canvas.set_attribute("data-patina-3d-bridge", "verified");

        let stats_json = serde_json::to_string(&stats).map_err(|e| e.to_string())?;
        let report_json =
            serde_json::to_string(gpu.diagnostic_report()).map_err(|e| e.to_string())?;

        let digest = engine_gpu_3d::cross_width_golden_digest();
        if digest != engine_gpu_3d::EXPECTED_CROSS_WIDTH_DIGEST {
            return Err(format!(
                "32-bit Wasm golden digest mismatch: got {digest:#018x}, expected {:#018x}",
                engine_gpu_3d::EXPECTED_CROSS_WIDTH_DIGEST
            ));
        }
        let mut ring_alloc = engine_gpu::RingAllocator::new(2u64 << 30, 3, 256)
            .map_err(|e| format!("32-bit RingAllocator >4GiB failed: {e}"))?;
        ring_alloc.begin_frame();
        ring_alloc.begin_frame();
        let (big_offset, _) = ring_alloc
            .allocate("wasm32_big", 512)
            .map_err(|e| format!("32-bit >4GiB allocate failed: {e}"))?;
        if big_offset != (4u64 << 30) {
            return Err(format!(
                "expected 4 GiB offset on 32-bit Wasm, got {big_offset}"
            ));
        }
        let _ = canvas.set_attribute(
            "data-patina-32bit-golden",
            &format!(
                "ptr_bits={}:digest={digest:#018x}:big_off={big_offset}",
                usize::BITS
            ),
        );
        let _ = canvas.set_attribute("data-patina-3d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        Ok(())
    }
}
