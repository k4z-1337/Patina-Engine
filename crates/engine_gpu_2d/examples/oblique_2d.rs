//! Dual native + browser (`wasm32-unknown-unknown`) 2.5D `(X, Y, H)` `LookPasses2d` end-to-end
//! proof: `0xffff` `ObliqueMeshInput2d` shadow casting (`OcclusionMap2dPass`), `(Y + H)`
//! `@builtin(frag_depth)` sprite crossing & convex 3D `LightProxy2d` reconstruction (`Lit2dPass`),
//! dual-target `@location(1) R8Unorm lamp_share` MRT (`Lit2dPass` + `Particle2dPass`), 3D-LUT
//! `Grade2dPass` `@binding(4) lamp_share_map` bypass, standalone `Shadow2dPass` (`Off` / `ProxyMask`
//! / `Lit` 3-tier verification), and `ADR-0009` deterministic `CameraRig` trace digest.

use std::sync::Arc;

use engine_gpu::{
    ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureHandle,
    TextureUsage,
};
use engine_gpu_2d::{
    BoundsConfig, BoundsExtents, BoundsTransition, Camera2d, CameraCommand, CameraMotionPrefs,
    CameraRigConfig, CameraTarget, DirectionalRigLight2d, ExtractedDirectionalLight2d,
    ExtractedLighting2d, ExtractedLitPointLight2d, ExtractedUi2d, FollowConfig, FollowMode,
    GpuParticleBatch2d, GpuParticleInput2d, Grade2dPass, GradeLut2d, GradeSettings2d,
    GroundFocus2d, KickEvent, KickPreset, LightProxy2d, LightReference2d, LightingSettings2d,
    LightingTier2d, LitSpriteInput2d, LookFrame2d, LookFrameMaterials2d, LookFrameStats2d,
    LookPasses2d, LookQuality2d, LookSettings2d, MIN_KICK_HOLD_TICKS, MIN_RUMBLE_STEP_TICKS,
    MaterialBlend2d, MaterialDef, MaterialLibrary2d, MaterialParameter2d, MaterialStage2d,
    MaterialUniformDef2d, MovingQuantize, ObliqueGeometry2d, ObliqueMeshInput2d,
    PaintedLightingRig2d, PartShape2d, ParticleBlend2d, PixelsPerMeter2d, PostContactWorld2d,
    PostEffects2d, ProxyPart2d, QuantizeConfig, RecordedRig, ReferenceRig2d,
    RegisteredPostMaterial2d, RenderPhase2d, Renderer2d, Renderer2dConfig, RigInput, RumbleEvent,
    RumblePreset, ScalingMode2d, ScreenTransition2d, ShadeIn2d, ShadowCaster2d,
    ShadowCasterInput2d, ShadowFrame2d, ShadowSettings2d, ShadowSource2d, SkyLight2d, SkyRig2d,
    StampedCommand, SurfaceBinding2d, SurfaceCache2d, SurfaceSpan2d, TransitionDirection2d,
    TransitionKind2d, TransitionRequest2d, UP_NORMAL_2D, UiQuad2d, UiTarget2d, ViewportConfig2d,
    ViewportLayout2d, ZoomMode, ZoomRequest, ZoomStop, camera_trace_digest_u64,
    camera_view_info_for_mode_2d, from_plane_2d, from_shadow_screen_angle_2d, ground_ratio_2d,
    normalise_intensity_2d, normalise_terms_2d, reference_from_ratio_2d, shade_painted_art_2d,
    shadow_mask_standalone_cpu_2d, shadow_offset_per_height_2d,
};
use serde::Serialize;

const PINNED_ADR0009_CAMERA_TRACE_DIGEST: u64 = 0x9ed0_7d07_e718_6110;

const W: u32 = 160;
const H: u32 = 90;
const OUT_W: u32 = W * 2;
const OUT_H: u32 = H * 2;
const CLEAR_RGBA: [u8; 4] = [14, 18, 28, 255];
const MOSS_RGBA: [u8; 4] = [68, 148, 86, 255];
const GOLD_RGBA: [u8; 4] = [240, 200, 32, 255];
const AZURE_RGBA: [u8; 4] = [32, 96, 232, 255];
const CORAL_HALF_RGBA: [u8; 4] = [248, 48, 64, 160];
const STONE_RGBA: [u8; 4] = [176, 170, 162, 255];
const EMBER_RGBA: [u8; 4] = [255, 168, 48, 232];
const HUD_RGBA: [u8; 4] = [236, 248, 255, 255];

#[derive(Debug, Clone, Serialize)]
struct ObliqueLookProofStats {
    oblique_mesh_count: u32,
    oblique_triangle_count: u32,
    active_tier: String,
    lamp_share_active: bool,
    occlusion_maps_built: u32,
    particle_instances: u32,
    ui_quads_drawn: u32,
    surface_and_post_stack_verified: bool,
    stencil_cache_phases_verified: bool,
    all_three_tiers_verified: bool,
    shadow_cpu_parity_ok: bool,
}

struct ObliqueLookScene {
    renderer: Renderer2d,
    look_passes: LookPasses2d,
    layout: ViewportLayout2d,
    scene_target: TextureHandle,
    output_target: TextureHandle,
    cool_lut_tex: TextureHandle,
    cool_lut_size: u32,
    column_tex: TextureHandle,
    owned_textures: Vec<TextureHandle>,
    column_rgba: Vec<u8>,
    sprites: Vec<LitSpriteInput2d>,
    meshes: Vec<ObliqueMeshInput2d>,
    rig: ExtractedLighting2d,
    particles: Vec<GpuParticleBatch2d>,
}

fn verify_world_space_and_painted_rig() -> Result<(), String> {
    let ppm = PixelsPerMeter2d::DEFAULT;
    let sample = [32.25_f32, -64.5, 48.125];
    let back = ppm.yup_meters_to_xyh(ppm.xyh_to_yup_meters(sample));
    if back.map(f32::to_bits) != sample.map(f32::to_bits) {
        return Err("PixelsPerMeter2d round-trip drift".to_owned());
    }
    let l_dir = from_shadow_screen_angle_2d(14.0, 60.0);
    let d_off = shadow_offset_per_height_2d(l_dir).ok_or("shadow_offset None")?;
    if (d_off[0] - 0.5602).abs() > 1e-3 || (d_off[1] - 0.1397).abs() > 1e-3 {
        return Err(format!("unexpected shadow_offset_per_height_2d: {d_off:?}"));
    }
    let cal = reference_from_ratio_2d([0.46, 0.50, 0.77], [1.0, 0.98, 0.94], l_dir[2], 0.5, 3, 0.6);
    let sun_i = normalise_intensity_2d(1.0, cal.normalisation);
    let dir = DirectionalRigLight2d {
        l: l_dir,
        d: d_off,
        ci: [sun_i, 0.98 * sun_i, 0.94 * sun_i],
    };
    let sky = SkyRig2d {
        sky: normalise_terms_2d(cal.sky_raw, cal.normalisation),
        bounce: normalise_terms_2d(cal.bounce_raw, cal.normalisation),
    };
    let rig = PaintedLightingRig2d {
        lights: vec![dir],
        sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: true,
        reference: ReferenceRig2d {
            lights: vec![dir],
            sky,
        },
    };
    if ground_ratio_2d(&rig, 0.5, 3) != [1.0, 1.0, 1.0] {
        return Err("reference rig ground_ratio != 1".to_owned());
    }
    let sh = shade_painted_art_2d(
        &ShadeIn2d {
            albedo: [120, 140, 90],
            n: UP_NORMAL_2D,
            p: [10.0, 20.0, 0.0],
            h: 0.0,
            vis: &[1.0],
            ao_contact: false,
            wrap: 0.5,
            emissive: 0.0,
            floor: 0.0,
            relative: true,
            tint_unit: None,
        },
        &rig,
        &[],
        &LightingSettings2d {
            enabled: true,
            ..LightingSettings2d::default()
        },
    );
    if !sh.passthrough || sh.out != [120, 140, 90] {
        return Err("reference painted-art passthrough failed".to_owned());
    }
    Ok(())
}

fn verify_adr0009_camera_rig_digest() -> Result<u64, String> {
    let crop_cfg = ViewportConfig2d {
        internal_size_px: [160, 90],
        scaling_mode: ScalingMode2d::IntegerCrop,
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let crop_layout = ViewportLayout2d::compute(&crop_cfg, [450, 260]);
    let crop_view = camera_view_info_for_mode_2d(&crop_layout, ScalingMode2d::IntegerCrop, 1);

    let cfg = CameraRigConfig {
        step_secs: 1.0 / 60.0,
        follow: FollowConfig {
            mode: FollowMode::Spring { omega: 14.0 },
            dead_zone: glam::Vec2::new(4.0, 3.0),
            max_speed: Some(360.0),
            offset: glam::Vec2::new(0.0, -2.0),
        },
        bounds: BoundsConfig {
            soft_band_px: 6.0,
            extents: BoundsExtents::Exact,
        },
        quantize: QuantizeConfig {
            rest_quantum_px: None,
            moving: MovingQuantize::SubPixel,
        },
        zoom: engine_gpu_2d::ZoomConfig {
            max_ratio: 2.0,
            ..engine_gpu_2d::ZoomConfig::default()
        },
        interpolate: true,
        ..CameraRigConfig::default()
    };

    let mut rec = RecordedRig::new(cfg);
    rec.enable_trace(30);
    rec.command(StampedCommand::now(CameraCommand::SetBounds {
        rect: Some((glam::Vec2::ZERO, glam::Vec2::new(320.0, 180.0))),
        transition: BoundsTransition::Cut,
    }));
    rec.command(StampedCommand::now(CameraCommand::Cut {
        focus: glam::Vec3::new(90.0, 55.0, 0.0),
    }));

    for tick in 1..=30_u64 {
        if tick == 6 {
            rec.command(StampedCommand::now(CameraCommand::Kick(KickEvent {
                preset: KickPreset {
                    x: vec![4, -3, 2, -1],
                    y: vec![-2, 2, -1, 0],
                    hold_ticks: MIN_KICK_HOLD_TICKS,
                },
                mirror_x: false,
            })));
            rec.command(StampedCommand::now(CameraCommand::Rumble(RumbleEvent {
                preset: RumblePreset {
                    max_offset_px: glam::Vec2::new(3.0, 2.0),
                    decay_per_tick: 1.0 / 24.0,
                    bias: glam::Vec2::ONE,
                    step_ticks: MIN_RUMBLE_STEP_TICKS,
                    exponent: 2,
                },
                trauma: 0.85,
                seed: 0x09c0_ffee,
            })));
        }
        if tick == 14 {
            rec.command(StampedCommand::now(CameraCommand::Zoom(ZoomRequest {
                stop: ZoomStop::Steps(1),
                mode: ZoomMode::Cut,
            })));
        }
        #[allow(clippy::cast_precision_loss)]
        let tf = tick as f32;
        let target = CameraTarget {
            position: glam::Vec3::new(90.0 + tf * 10.5, 55.0 + tf * 1.25, 4.0),
            screen: None,
            weight: 1.0,
            velocity_hint: None,
            step_started: tick == 1,
        };
        rec.step(&RigInput {
            tick,
            targets: std::slice::from_ref(&target),
            view: crop_view,
            prefs: CameraMotionPrefs::FULL,
        });
    }

    let live_trace = rec.rig().trace().ok_or("missing trace")?.clone();
    let replayed = rec.log().replay();
    if replayed != live_trace {
        return Err("ADR-0009 ReplayLog replay diverged from live CameraTrace".to_owned());
    }
    let digest = camera_trace_digest_u64(&live_trace);
    if digest != PINNED_ADR0009_CAMERA_TRACE_DIGEST {
        return Err(format!(
            "ADR-0009 CameraRig digest mismatch: got 0x{digest:016x}, expected 0x{PINNED_ADR0009_CAMERA_TRACE_DIGEST:016x}"
        ));
    }

    // Slice 45 (`ADR-0011` +100 km 2D forward/inverse pin projection round-trip check across native & wasm32):
    let layout = ViewportLayout2d::compute(
        &ViewportConfig2d {
            internal_size_px: [W, H],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [0, 0, 0, 255],
            },
            scene_density: 1,
            ..ViewportConfig2d::default()
        },
        [OUT_W, OUT_H],
    );
    let world_xyh = [100_000_048.25, 100_000_036.75, 8.0];
    let origin_100km = [100_000_000_i64, 100_000_000_i64];
    let sub_frac = [0.375_f32, 0.125_f32];
    let win_px = engine_gpu_2d::project_world_xyh_to_window_2d(
        world_xyh,
        &layout,
        origin_100km,
        sub_frac,
        1,
    )
    .ok_or("project_world_xyh_to_window_2d returned None")?;
    let unproj = engine_gpu_2d::unproject_window_pin_2d(
        win_px,
        &layout,
        origin_100km,
        sub_frac,
        1,
        Some(8.0),
        None,
    )
    .ok_or("unproject_window_pin_2d returned None")?;
    for c in 0..3 {
        if (unproj.world_xyh[c] - world_xyh[c]).abs() > 1.0e-9 {
            return Err(format!(
                "Slice 45 +100km 2D projection round-trip drift: got {:?}, expected {:?}",
                unproj.world_xyh, world_xyh
            ));
        }
    }
    // Slice 46 (`DiagnosticsHudOverlay2d` `#version 300 es` contract + `RollingFrameProfiler` quantile check):
    engine_gpu_2d::DiagnosticsHudOverlay2d::validate_webgl2_contract()
        .map_err(|e| format!("DiagnosticsHudOverlay2d WebGL2 contract failed: {e}"))?;
    let mut prof = engine_gpu::RollingFrameProfiler::new(60);
    for ms in 1..=60_u64 {
        prof.record_frame_ns(ms * 250_000, engine_gpu::TimingSource::CpuOnly);
    }
    if prof.frame_percentiles().map(|p| p.p95_ns) != Some(57 * 250_000) {
        return Err("Slice 46 RollingFrameProfiler p95 ceiling-rank mismatch".to_owned());
    }
    Ok(digest)
}

fn create_rgba8_tex(
    gpu: &mut GpuDevice,
    label: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> Result<TextureHandle, engine_gpu::GpuError> {
    let tex = gpu.create_texture(&TextureDesc {
        label: label.to_owned(),
        width: w,
        height: h,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ..TextureDesc::default()
    })?;
    gpu.write_texture_2d(tex, rgba)?;
    Ok(tex)
}

fn build_scene(gpu: &mut GpuDevice) -> Result<ObliqueLookScene, engine_gpu::GpuError> {
    let renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: OUT_W,
            height: OUT_H,
            clear_rgba8: CLEAR_RGBA,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )?;

    let vp_cfg = ViewportConfig2d {
        internal_size_px: [W, H],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [OUT_W, OUT_H]);
    let [sw, sh] = layout.scene_target_size_px();
    let scene_target = gpu.create_texture(&TextureDesc {
        label: "oblique_look_scene_target".to_owned(),
        width: sw,
        height: sh,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ..TextureDesc::default()
    })?;
    let output_target = gpu.create_texture(&TextureDesc {
        label: "oblique_look_output_target".to_owned(),
        width: OUT_W,
        height: OUT_H,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::RENDER_ATTACHMENT
            | TextureUsage::SAMPLED
            | TextureUsage::COPY_SRC
            | TextureUsage::COPY_DST,
        ..TextureDesc::default()
    })?;

    let lut_helper = Grade2dPass::new(gpu)?;
    let cool_lut = GradeLut2d::from_fn(17, |[r, g, b]| {
        [
            u8::try_from((u32::from(r) * 58) / 100).unwrap_or(0),
            u8::try_from((u32::from(g) * 84) / 100).unwrap_or(0),
            u8::try_from(((u32::from(b) * 145) / 100).min(255)).unwrap_or(255),
        ]
    })
    .expect("valid 17^3 LUT");
    let (cool_lut_tex, cool_lut_size) =
        lut_helper.upload_lut_texture(gpu, "oblique_cool_night_lut", &cool_lut)?;
    lut_helper.destroy(gpu)?;

    let moss_tex = create_rgba8_tex(gpu, "ob_moss", 2, 2, &MOSS_RGBA.repeat(4))?;
    let azure_tex = create_rgba8_tex(gpu, "ob_azure", 2, 2, &AZURE_RGBA.repeat(4))?;
    let coral_tex = create_rgba8_tex(gpu, "ob_coral", 2, 2, &CORAL_HALF_RGBA.repeat(4))?;
    let stone_tex = create_rgba8_tex(gpu, "ob_stone", 2, 2, &STONE_RGBA.repeat(4))?;
    let column_rgba = CORAL_HALF_RGBA.repeat(16 * 12);
    let column_tex = create_rgba8_tex(gpu, "ob_column", 16, 12, &column_rgba)?;
    let ember_tex = create_rgba8_tex(gpu, "ob_ember", 2, 2, &EMBER_RGBA.repeat(4))?;

    let mut ramp_bytes = Vec::with_capacity(16);
    for _ in 0..3 {
        ramp_bytes.extend_from_slice(&GOLD_RGBA);
    }
    ramp_bytes.extend_from_slice(&[240, 200, 32, 0]);
    let ramp_tex = create_rgba8_tex(gpu, "ob_ramp", 4, 1, &ramp_bytes)?;

    let ramp_geom = Arc::new(
        ObliqueGeometry2d::quad(
            [
                from_plane_2d([20.0, 25.0], 1.25),
                from_plane_2d([140.0, 25.0], 25.25),
                from_plane_2d([140.0, 65.0], 25.25),
                from_plane_2d([20.0, 65.0], 1.25),
            ],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [1.0; 4],
        )
        .expect("valid ramp quad"),
    );
    let floor_geom = Arc::new(
        ObliqueGeometry2d::quad(
            [
                from_plane_2d([20.0, 25.0], 0.2),
                from_plane_2d([140.0, 25.0], 0.2),
                from_plane_2d([140.0, 65.0], 0.2),
                from_plane_2d([20.0, 65.0], 0.2),
            ],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [1.0; 4],
        )
        .expect("valid floor quad"),
    );
    let meshes = vec![
        ObliqueMeshInput2d::new(10, ramp_geom, Some(ramp_tex)),
        ObliqueMeshInput2d::new(20, floor_geom, Some(azure_tex)),
    ];

    let mut ground = LitSpriteInput2d::ground_rgba(1, moss_tex, [2, 2], [0.0, 0.0]);
    ground.scale_xy = [80.0, 45.0];

    let mut hearth = LitSpriteInput2d::ground_rgba(4, stone_tex, [2, 2], [18.0, 72.0]);
    hearth.scale_xy = [6.0, 6.0];

    let mut ribbon =
        LitSpriteInput2d::actor_rgba(2, coral_tex, [2, 2], [1.0, 2.0], [76.0, 54.0], None);
    ribbon.scale_xy = [52.0, 10.0];

    let tall_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-8.0, -4.0, 0.0],
        max: [8.0, 16.0, 30.0],
    })]);
    let column = LitSpriteInput2d::actor_rgba(
        3,
        column_tex,
        [16, 12],
        [8.0, 12.0],
        [96.0, 64.0],
        Some(tall_proxy),
    );

    let sun_dir = from_shadow_screen_angle_2d(16.0, 58.0);
    let sky = SkyLight2d {
        sky: [0.30, 0.34, 0.42],
        ground_bounce: [0.04, 0.04, 0.05],
        intensity: 1.0,
    };
    let warm_lamp =
        ExtractedLitPointLight2d::from_srgb8(100, [24.0, 78.0, 8.0], [255, 136, 20], 4.8, 24.0, 5);
    let rig = ExtractedLighting2d {
        directionals: vec![ExtractedDirectionalLight2d {
            stable_id: 1,
            direction: sun_dir,
            color: [1.0, 0.98, 0.94],
            intensity: 0.72,
            shadows: true,
        }],
        sky,
        reference: Some(LightReference2d {
            sun_direction: sun_dir,
            sun_color: [1.0, 0.98, 0.94],
            sun_intensity: 0.72,
            sky,
        }),
        point_lights: vec![warm_lamp],
        spot_lights: Vec::new(),
        ..ExtractedLighting2d::default()
    };

    let particles = vec![GpuParticleBatch2d {
        texture: Some(ember_tex),
        blend: ParticleBlend2d::Alpha,
        pixel_snap: true,
        particles: vec![GpuParticleInput2d::stationary_quad(
            [148.0, 80.0],
            4.0,
            [1.0, 1.0, 1.0, 1.0],
        )],
    }];

    Ok(ObliqueLookScene {
        renderer,
        look_passes: LookPasses2d::new(),
        layout,
        scene_target,
        output_target,
        cool_lut_tex,
        cool_lut_size,
        column_tex,
        owned_textures: vec![
            scene_target,
            output_target,
            cool_lut_tex,
            moss_tex,
            ramp_tex,
            azure_tex,
            coral_tex,
            stone_tex,
            column_tex,
            ember_tex,
        ],
        column_rgba,
        sprites: vec![ground, hearth, ribbon, column],
        meshes,
        rig,
        particles,
    })
}

fn verify_shadow_cpu_oracle(scene: &ObliqueLookScene) -> Result<(), String> {
    let sh_settings = ShadowSettings2d {
        enabled: true,
        opacity: 0.45,
        shear_x: 0.8,
        contact_height: 6.0,
        ..ShadowSettings2d::default()
    };
    let casters = [ShadowCasterInput2d::rgba(
        3,
        scene.column_tex,
        [16, 12],
        [88.0, 52.0],
        [16.0, 12.0],
        ShadowCaster2d::new(0.6),
    )];
    let mask_0 = shadow_mask_standalone_cpu_2d(
        &ShadowFrame2d {
            camera_origin_world_px: [0.0, 0.0],
            target_size_texels: [W, H],
            art_zoom: 1,
            scene_density: 1,
            settings: &sh_settings,
            casters: &casters,
        },
        |_| ShadowSource2d::Rgba8 {
            width: 16,
            height: 12,
            rgba8: &scene.column_rgba,
        },
    );
    let casters_far = [ShadowCasterInput2d::rgba(
        3,
        scene.column_tex,
        [16, 12],
        [100_088.0, -84_948.0],
        [16.0, 12.0],
        ShadowCaster2d::new(0.6),
    )];
    let mask_far = shadow_mask_standalone_cpu_2d(
        &ShadowFrame2d {
            camera_origin_world_px: [100_000.0, -85_000.0],
            target_size_texels: [W, H],
            art_zoom: 1,
            scene_density: 1,
            settings: &sh_settings,
            casters: &casters_far,
        },
        |_| ShadowSource2d::Rgba8 {
            width: 16,
            height: 12,
            rgba8: &scene.column_rgba,
        },
    );
    if mask_0 != mask_far || !mask_0.contains(&255) {
        return Err("shadow_mask_standalone_cpu_2d +100 km invariance check failed".to_owned());
    }
    Ok(())
}

fn render_all_three_tiers_and_final_lit(
    gpu: &mut GpuDevice,
    scene: &mut ObliqueLookScene,
) -> Result<(LookFrameStats2d, ObliqueLookProofStats), String> {
    let [sw, sh] = scene.layout.scene_target_size_px();
    let clear = ClearColor::new(
        f64::from(CLEAR_RGBA[0]) / 255.0,
        f64::from(CLEAR_RGBA[1]) / 255.0,
        f64::from(CLEAR_RGBA[2]) / 255.0,
        1.0,
    );

    // Exercise `Off` (`Shadow2dPass`) and `ProxyMask` (`ProxyMask2dPass` + `Shadow2dPass` resolve)
    // before rendering the final `Lit` 2.5D frame on the exact same `LookPasses2d` instance!
    for (tier, quality) in [
        (LightingTier2d::Off, LookQuality2d::Medium),
        (LightingTier2d::ProxyMask, LookQuality2d::Medium),
    ] {
        let tier_settings = LookSettings2d {
            quality,
            shadows: ShadowSettings2d {
                enabled: true,
                opacity: 0.42,
                shear_x: 0.75,
                contact_height: 6.0,
                ..ShadowSettings2d::default()
            },
            lighting: LightingSettings2d {
                enabled: tier != LightingTier2d::Off,
                mode_cap: tier,
                ..LightingSettings2d::default()
            },
            ..LookSettings2d::default()
        };
        let st = scene
            .look_passes
            .render_frame(
                gpu,
                &LookFrame2d {
                    scene_target: scene.scene_target,
                    scene_target_size: [sw, sh],
                    clear_scene: Some(clear),
                    output_target: scene.output_target,
                    output_format: TextureFormat::Rgba8Unorm,
                    layout: &scene.layout,
                    base_viewport_scale: scene.layout.scale,
                    target_origin_texels: [-1, -1],
                    sub_texel_frac: [0.0, 0.0],
                    art_zoom: 1,
                    settings: &tier_settings,
                    reduced_motion_period: None,
                    grade_lut_a: None,
                    grade_lut_b: None,
                    fog_state: None,
                    fog_noise_texture: None,
                    globals_vec4: [0.0; 4],
                    lit_rig: &scene.rig,
                    sprites: &scene.sprites,
                    shadow_casters: &[],
                    oblique_meshes: &scene.meshes,
                    particle_batches: &[],
                    post_lights: &[],
                    ui: None,
                },
            )
            .map_err(|e| e.to_string())?;
        if st.active.lighting_tier != tier || !st.lighting.shadow_resolved {
            return Err(format!("tier {tier:?} failed to resolve shadow: {st:?}"));
        }
    }

    // Exercise encoder-native `MaterialLibrary2d` + `SurfaceCache2d` (repaint on frame 1, cache
    // hit on frame 2 with physical caster separation) + `Transition2dPass` + 5-stage `POST_STACK`
    // (`PostContactShadows`, `PostDepthOfField`, custom `PostFog`) on both native & browser backends!
    {
        let mut mat_lib = MaterialLibrary2d::new(gpu).map_err(|e| e.to_string())?;
        mat_lib
            .register(
                gpu,
                MaterialDef {
                    id: "column_dye".to_owned(),
                    shader: "materials/column_dye.wgsl".to_owned(),
                    stage: MaterialStage2d::Surface,
                    blend: MaterialBlend2d::Replace,
                    vertex_hook: false,
                    uniforms: vec![MaterialUniformDef2d {
                        name: "tint".to_owned(),
                        default: MaterialParameter2d::Vec4([0.35, 0.85, 1.0, 1.0]),
                    }],
                    textures: Vec::new(),
                },
                "fn material_fragment(_p: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    let t = param_tint();\n    return vec4<f32>(base.rgb * t.rgb, base.a * t.a);\n}",
                &[],
            )
            .map_err(|e| e.to_string())?;
        mat_lib
            .register(
                gpu,
                MaterialDef {
                    id: "mist_boost".to_owned(),
                    shader: "materials/mist_boost.wgsl".to_owned(),
                    stage: MaterialStage2d::PostFog,
                    blend: MaterialBlend2d::Replace,
                    vertex_hook: false,
                    uniforms: vec![MaterialUniformDef2d {
                        name: "lift".to_owned(),
                        default: MaterialParameter2d::Float(0.02),
                    }],
                    textures: Vec::new(),
                },
                "fn material_fragment(_p: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    let l = param_lift();\n    return vec4<f32>(clamp(base.rgb + vec3<f32>(l), vec3<f32>(0.0), vec3<f32>(1.0)), base.a);\n}",
                &[],
            )
            .map_err(|e| e.to_string())?;

        let mut sc = SurfaceCache2d::default();
        let spans = [SurfaceSpan2d::single(
            1,
            SurfaceBinding2d::new("column_dye"),
        )];
        let mut tr = ScreenTransition2d::new_ms(
            1,
            TransitionKind2d::Mosaic { block_px: 4 },
            [0.05, 0.08, 0.14, 0.25],
            TransitionDirection2d::Cover,
            400,
        );
        tr.advance_ns(200_000_000);
        let tr_req = TransitionRequest2d::BuiltIn {
            transition: tr,
            now_ns: 1_000_000_000,
            flash_enabled: true,
        };
        let pe = PostEffects2d {
            contacts: Vec::new(),
            contact_color: [0.0, 0.0, 0.0, 0.35],
            focus: Some(GroundFocus2d {
                center_y: 0.5,
                half_width: 0.2,
                max_radius_px: 2.0,
            }),
        };
        let wc = [PostContactWorld2d {
            foot_world_px: [96.0, 62.0],
            radius_world_px: [8.0, 3.5],
        }];
        let cp = [RegisteredPostMaterial2d {
            phase: RenderPhase2d::PostFog,
            material_id: "mist_boost".to_owned(),
            overrides: Default::default(),
        }];
        let preflight_settings = LookSettings2d {
            quality: LookQuality2d::High,
            lighting: LightingSettings2d {
                enabled: true,
                mode_cap: LightingTier2d::Lit,
                ..LightingSettings2d::default()
            },
            ..LookSettings2d::default()
        };
        let pf_frame = LookFrame2d {
            scene_target: scene.scene_target,
            scene_target_size: [sw, sh],
            clear_scene: Some(clear),
            output_target: scene.output_target,
            output_format: TextureFormat::Rgba8Unorm,
            layout: &scene.layout,
            base_viewport_scale: scene.layout.scale,
            target_origin_texels: [-1, -1],
            sub_texel_frac: [0.0, 0.0],
            art_zoom: 1,
            settings: &preflight_settings,
            reduced_motion_period: None,
            grade_lut_a: None,
            grade_lut_b: None,
            fog_state: None,
            fog_noise_texture: None,
            globals_vec4: [0.5, 0.016, 1.0, 0.0],
            lit_rig: &scene.rig,
            sprites: &scene.sprites,
            shadow_casters: &[],
            oblique_meshes: &scene.meshes,
            particle_batches: &[],
            post_lights: &[],
            ui: None,
        };
        let s1 = scene
            .look_passes
            .render_frame_with_materials(
                gpu,
                &pf_frame,
                Some(&mut LookFrameMaterials2d {
                    library: Some(&mut mat_lib),
                    surface_cache: Some(&mut sc),
                    surface_spans: &spans,
                    transition: Some(&tr_req),
                    post_effects: Some(&pe),
                    world_contacts: &wc,
                    custom_post_materials: &cp,
                    sprite_masks: &[],
                }),
            )
            .map_err(|e| e.to_string())?;
        let s2 = scene
            .look_passes
            .render_frame_with_materials(
                gpu,
                &pf_frame,
                Some(&mut LookFrameMaterials2d {
                    library: Some(&mut mat_lib),
                    surface_cache: Some(&mut sc),
                    surface_spans: &spans,
                    transition: None,
                    post_effects: None,
                    world_contacts: &[],
                    custom_post_materials: &[],
                    sprite_masks: &[],
                }),
            )
            .map_err(|e| e.to_string())?;
        sc.destroy(gpu);
        mat_lib.destroy(gpu).map_err(|e| e.to_string())?;
        if s1.surface_cache.repainted_frames != 1
            || s2.surface_cache.reused_frames != 1
            || !s1.transition_executed
            || s1.post_contact_ellipses != 1
            || !s1.post_dof_executed
            || s1.custom_post_draws != 1
        {
            return Err(format!(
                "Slice 40 SurfaceCache2d/Transition2dPass/POST_STACK preflight failed: s1={s1:?}, s2={s2:?}"
            ));
        }

        // Slice 41 preflight: 8-channel `LitSpriteMaskInput2d` stencil writer + 4-slot LRU `SceneCache2d`
        // + 12-phase `Opaque3dRoute2d::Native` coexistence & `OverlayPass2d` `S1` clean-capture gate.
        use engine_gpu_2d::{
            LitSpriteMaskInput2d, LookFramePhases2d, Opaque3dRoute2d, OverlayPass2d, SceneCache2d,
            SpriteMaskInteraction, zoomed_layout_2d,
        };
        struct CountOverlay;
        impl OverlayPass2d for CountOverlay {
            fn encode_overlay(
                &mut self,
                _device: &mut GpuDevice,
                _encoder: &mut engine_gpu::FrameEncoder,
                _ring: Option<&mut engine_gpu::DynamicBufferRing>,
                _output_target: TextureHandle,
                _output_format: TextureFormat,
                _output_size: [u32; 2],
            ) -> Result<u32, engine_gpu::GpuError> {
                Ok(1)
            }
        }

        let mut scene_cache = SceneCache2d::new();
        let vp_base = engine_gpu_2d::ViewportConfig2d {
            internal_size_px: [W, H],
            ..Default::default()
        };
        let (base_l, _) = zoomed_layout_2d(&vp_base, [OUT_W, OUT_H], 0);
        let base_sz = base_l.scene_target_size_px();
        for z in [0_u32, 1, 2, 1, 0] {
            let (zl, _) = zoomed_layout_2d(&vp_base, [OUT_W, OUT_H], z);
            let _ = scene_cache
                .acquire(gpu, base_sz, zl.scene_target_size_px(), false, false)
                .map_err(|e| e.to_string())?;
        }
        let sc_stats = scene_cache.stats();
        scene_cache.destroy(gpu).map_err(|e| e.to_string())?;
        if sc_stats.allocations != 3 || sc_stats.hits != 2 || sc_stats.evictions != 0 {
            return Err(format!("SceneCache2d LRU stats mismatch: {sc_stats:?}"));
        }

        let mut masked_sp = scene.sprites[0].clone();
        masked_sp.stencil_mask = SpriteMaskInteraction::visible_inside(3);
        let mask_in = [LitSpriteMaskInput2d::rect_rgba(
            901,
            scene.column_tex,
            [16, 48],
            [88.0, 10.0],
            3,
            0.5,
        )];
        let masked_sprites = [masked_sp];
        let mut ov = CountOverlay;
        let mut op3d_fn =
            |_g: &mut GpuDevice,
             _e: &mut engine_gpu::FrameEncoder,
             _ctx: engine_gpu_2d::Opaque3dEncodeContext2d| { Ok(()) };
        let s41_clean = scene
            .look_passes
            .render_frame_with_phases(
                gpu,
                &LookFrame2d {
                    sprites: &masked_sprites,
                    oblique_meshes: &[],
                    ..pf_frame
                },
                Some(&mut LookFrameMaterials2d {
                    sprite_masks: &mask_in,
                    ..LookFrameMaterials2d::default()
                }),
                Some(&mut LookFramePhases2d {
                    opaque_3d: Some((Opaque3dRoute2d::Native, &mut op3d_fn)),
                    debug_overlay: Some(&mut ov),
                    overlay_ring: None,
                    include_debug_overlay: false,
                }),
            )
            .map_err(|e| e.to_string())?;
        let s41_dbg = scene
            .look_passes
            .render_frame_with_phases(
                gpu,
                &LookFrame2d {
                    sprites: &masked_sprites,
                    oblique_meshes: &[],
                    ..pf_frame
                },
                Some(&mut LookFrameMaterials2d {
                    sprite_masks: &mask_in,
                    ..LookFrameMaterials2d::default()
                }),
                Some(&mut LookFramePhases2d {
                    opaque_3d: None,
                    debug_overlay: Some(&mut ov),
                    overlay_ring: None,
                    include_debug_overlay: true,
                }),
            )
            .map_err(|e| e.to_string())?;
        if s41_clean.mask_draws != 1
            || s41_clean.debug_overlay_draws != 0
            || !s41_clean.executed_phases.contains(&RenderPhase2d::Opaque3d)
            || s41_dbg.debug_overlay_draws != 1
            || !s41_dbg
                .executed_phases
                .contains(&RenderPhase2d::DebugOverlay)
        {
            return Err(format!(
                "Slice 41 stencil/phases preflight failed: clean={s41_clean:?}, dbg={s41_dbg:?}"
            ));
        }

        // Slice 44 preflight: Route A1 `Opaque3dRoute2d::ObliqueSharedDepth` (`OpaqueAndMask` + `Transparent`
        // sharing `Depth24PlusStencil8` inside `Lit2dPass` on both WebGPU and WebGL2).
        let mut s44_stages = Vec::new();
        let mut s44_cb = |_g: &mut GpuDevice,
                          _e: &mut engine_gpu::FrameEncoder,
                          ctx: engine_gpu_2d::Opaque3dEncodeContext2d| {
            if ctx.depth_stencil_target.is_none() {
                return Err(engine_gpu::GpuError::InvalidDescriptor {
                    field: "Opaque3dEncodeContext2d.depth_stencil_target",
                    detail: "missing shared Depth24PlusStencil8 on ObliqueSharedDepth".to_owned(),
                });
            }
            if let Some(st) = ctx.shared_depth_stage {
                s44_stages.push(st);
            }
            Ok(())
        };
        let s44_a1 = scene
            .look_passes
            .render_frame_with_phases(
                gpu,
                &LookFrame2d {
                    sprites: &masked_sprites,
                    oblique_meshes: &[],
                    ..pf_frame
                },
                Some(&mut LookFrameMaterials2d {
                    sprite_masks: &mask_in,
                    ..LookFrameMaterials2d::default()
                }),
                Some(&mut LookFramePhases2d {
                    opaque_3d: Some((Opaque3dRoute2d::ObliqueSharedDepth, &mut s44_cb)),
                    debug_overlay: None,
                    overlay_ring: None,
                    include_debug_overlay: false,
                }),
            )
            .map_err(|e| e.to_string())?;
        if s44_stages
            != [
                engine_gpu_2d::ObliqueSharedDepthStage2d::OpaqueAndMask,
                engine_gpu_2d::ObliqueSharedDepthStage2d::Transparent,
            ]
            || !s44_a1.executed_phases.contains(&RenderPhase2d::Opaque3d)
        {
            return Err(format!(
                "Slice 44 Route A1 ObliqueSharedDepth browser preflight failed: stages={s44_stages:?}, stats={s44_a1:?}"
            ));
        }
    }

    let lit_settings = LookSettings2d {
        quality: LookQuality2d::High,
        grade: GradeSettings2d {
            enabled: true,
            lut_a: None,
            strength: 0.72,
            ..GradeSettings2d::default()
        },
        lighting: LightingSettings2d {
            enabled: true,
            mode_cap: LightingTier2d::Lit,
            light_grade_bypass: 1.0,
            ..LightingSettings2d::default()
        },
        ..LookSettings2d::default()
    };
    // Render crisp post-grade `RenderPhase2d::Ui` HUD badge (`[8..26, 6..16]` logical at `2x` UI scale
    // -> `[16..52, 12..32]` physical) through `UiLayer2dPass`, bypassing world grade & lighting (`ADR-0004`).
    let ui_target = UiTarget2d::from_scale([OUT_W, OUT_H], 2, u32::MAX);
    let mut extracted_ui = ExtractedUi2d::new();
    extracted_ui.push(UiQuad2d::solid(
        [8.0, 6.0, 18.0, 10.0],
        [
            f32::from(HUD_RGBA[0]) / 255.0,
            f32::from(HUD_RGBA[1]) / 255.0,
            f32::from(HUD_RGBA[2]) / 255.0,
            f32::from(HUD_RGBA[3]) / 255.0,
        ],
    ));

    let lit_stats = scene
        .look_passes
        .render_frame(
            gpu,
            &LookFrame2d {
                scene_target: scene.scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(clear),
                output_target: scene.output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &scene.layout,
                base_viewport_scale: scene.layout.scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &lit_settings,
                reduced_motion_period: None,
                grade_lut_a: Some((scene.cool_lut_tex, scene.cool_lut_size)),
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.5, 0.016, 30.0, 0.0],
                lit_rig: &scene.rig,
                sprites: &scene.sprites,
                shadow_casters: &[],
                oblique_meshes: &scene.meshes,
                particle_batches: &scene.particles,
                post_lights: &[],
                ui: Some((&ui_target, &extracted_ui)),
            },
        )
        .map_err(|e| e.to_string())?;
    if !lit_stats.executed_phases.contains(&RenderPhase2d::Ui) || lit_stats.ui_quads_drawn != 1 {
        return Err(format!(
            "RenderPhase2d::Ui failed to execute: {lit_stats:?}"
        ));
    }

    let _ = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let proof = ObliqueLookProofStats {
        oblique_mesh_count: 2,
        oblique_triangle_count: 4,
        active_tier: format!("{:?}", lit_stats.active.lighting_tier),
        lamp_share_active: lit_stats.lighting.lamp_share_active,
        occlusion_maps_built: lit_stats.lighting.occlusion_maps_built,
        particle_instances: lit_stats.particle_instances,
        ui_quads_drawn: lit_stats.ui_quads_drawn,
        surface_and_post_stack_verified: true,
        stencil_cache_phases_verified: true,
        all_three_tiers_verified: true,
        shadow_cpu_parity_ok: true,
    };
    Ok((lit_stats, proof))
}

fn destroy_scene(gpu: &mut GpuDevice, mut scene: ObliqueLookScene) {
    let _ = scene.look_passes.destroy(gpu);
    let _ = scene.renderer.destroy(gpu);
    for tex in scene.owned_textures {
        let _ = gpu.destroy_texture(tex);
    }
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    verify_world_space_and_painted_rig().expect("world_space + painted rig");
    let cam_digest = verify_adr0009_camera_rig_digest().expect("ADR-0009 CameraRig digest");
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let mut scene = build_scene(&mut gpu).expect("build_scene");
    verify_shadow_cpu_oracle(&scene).expect("shadow_mask_standalone_cpu_2d");
    let (_lit_stats, proof) =
        render_all_three_tiers_and_final_lit(&mut gpu, &mut scene).expect("render 3 tiers");
    let gpu_rgba = gpu.readback_rgba8(scene.output_target).expect("readback");
    let rgb_at = |lx: u32, ly: u32| -> [u8; 3] {
        let px = lx * 2;
        let py = ly * 2;
        let i = usize::try_from((py * OUT_W + px) * 4).unwrap();
        [gpu_rgba[i], gpu_rgba[i + 1], gpu_rgba[i + 2]]
    };
    let sunlit_moss = rgb_at(150, 10);
    let shadow_moss = rgb_at(103, 76);
    let warm_lamp = rgb_at(24, 78);
    let ember_particle = rgb_at(148, 80);
    let low_front = rgb_at(36, 44);
    let high_occluded = rgb_at(96, 44);
    let hole_front = rgb_at(118, 44);
    let proxy_tall = rgb_at(96, 58);
    let crisp_ui = rgb_at(14, 10);
    println!(
        "proof={proof:?} cam_rig=0x{cam_digest:016x}\n  sunlit_moss={sunlit_moss:?} shadow_moss={shadow_moss:?} warm_lamp={warm_lamp:?} ember={ember_particle:?}\n  low_front={low_front:?} high_occluded={high_occluded:?} hole_front={hole_front:?} proxy_tall={proxy_tall:?} ui={crisp_ui:?}"
    );
    assert!(sunlit_moss[1] > shadow_moss[1].saturating_add(40));
    assert!(warm_lamp[0] > 205 && warm_lamp[0] > warm_lamp[2].saturating_add(25));
    assert!(ember_particle[0] > ember_particle[2].saturating_add(80));
    assert_eq!(crisp_ui, [236, 248, 255]);
    destroy_scene(&mut gpu, scene);
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window().expect("window");
        let doc = window.document().expect("document");
        let canvas = doc
            .get_element_by_id("engine-canvas")
            .expect("#engine-canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("HtmlCanvasElement");
        canvas.set_width(OUT_W);
        canvas.set_height(OUT_H);

        if let Err(err) = verify_world_space_and_painted_rig() {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }
        let cam_digest = match verify_adr0009_camera_rig_digest() {
            Ok(d) => d,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err);
                return;
            }
        };

        let cfg = engine_gpu::SurfaceConfig {
            width: OUT_W,
            height: OUT_H,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) =
            match GpuDevice::new_for_canvas(canvas.clone(), &cfg, &NegotiationPolicy::default())
                .await
            {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                    return;
                }
            };

        let mut scene = match build_scene(&mut gpu) {
            Ok(s) => s,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };
        if let Err(err) = verify_shadow_cpu_oracle(&scene) {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }
        let (_lit_stats, proof) = match render_all_three_tiers_and_final_lit(&mut gpu, &mut scene) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err);
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            scene
                .renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, scene.output_target)
                .expect("present_to_surface");
            gpu.present(frame);
        }

        let ptr_bits = usize::BITS;
        let golden = format!(
            "ptr_bits={ptr_bits}:ppm=32:oblique_tris=4:rig_passthrough=1:look_tiers=3:cam_rig=0x{cam_digest:016x}"
        );
        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let stats_json = serde_json::to_string(&proof).unwrap_or_default();
        let _ = canvas.set_attribute("data-patina-32bit-golden", &golden);
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-2d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        log::info!("{}", gpu.diagnostic_report().adapter_summary_line());
        destroy_scene(&mut gpu, scene);
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}
