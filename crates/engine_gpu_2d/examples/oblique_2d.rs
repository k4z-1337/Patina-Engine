//! Dual native + browser (`wasm32-unknown-unknown`) 2.5D `(X, Y, H)` `ObliqueMesh2d`, `YSort2d`,
//! convex 3D `LightProxy2d` height reconstruction, and `ADR-0007` painted-art relative lighting
//! proof rendered 100% through `engine_gpu_2d` + `engine_gpu` with zero direct `wgpu` dependency.

use std::sync::Arc;

use engine_gpu::{GpuDevice, NegotiationPolicy};
use engine_gpu_2d::{
    BoundsConfig, BoundsExtents, BoundsTransition, Camera2d, CameraCommand, CameraMotionPrefs,
    CameraRigConfig, CameraTarget, DirectionalRigLight2d, FollowConfig, FollowMode, KickEvent,
    KickPreset, Layer2d, LightProxy2d, LightingSettings2d, MIN_KICK_HOLD_TICKS,
    MIN_RUMBLE_STEP_TICKS, MovingQuantize, ObliqueGeometry2d, ObliqueMesh2d, ObliqueSprite2d,
    PaintedLightingRig2d, PartShape2d, PixelsPerMeter2d, ProxyPart2d, QuantizeConfig, RecordedRig,
    ReferenceRig2d, RenderLayer2d, Renderer2d, Renderer2dConfig, RigInput, RumbleEvent,
    RumblePreset, ScalingMode2d, ShadeIn2d, SkyRig2d, Sprite2d, StampedCommand, UP_NORMAL_2D,
    ViewportConfig2d, ViewportLayout2d, ZoomMode, ZoomRequest, ZoomStop, camera_trace_digest_u64,
    camera_view_info_for_mode_2d, from_plane_2d, from_shadow_screen_angle_2d, ground_ratio_2d,
    normalise_intensity_2d, normalise_terms_2d, rasterize_oblique_scene_cpu_2d,
    reference_from_ratio_2d, shade_painted_art_2d, shadow_offset_per_height_2d,
};

const PINNED_ADR0009_CAMERA_TRACE_DIGEST: u64 = 0x9ed0_7d07_e718_6110;

const W: u32 = 160;
const H: u32 = 90;
const CLEAR_RGBA: [u8; 4] = [14, 18, 28, 255];
const MOSS_RGBA: [u8; 4] = [28, 68, 42, 255];
const GOLD_RGBA: [u8; 4] = [240, 200, 32, 255];
const AZURE_RGBA: [u8; 4] = [32, 96, 232, 255];
const CORAL_HALF_RGBA: [u8; 4] = [248, 48, 64, 160];
const HUD_RGBA: [u8; 4] = [236, 248, 255, 255];

struct ObliqueDemoScene {
    renderer: Renderer2d,
    camera: Camera2d,
    meshes: Vec<ObliqueMesh2d>,
    sprites: Vec<ObliqueSprite2d>,
    moss_tex: engine_gpu::TextureSlotHandle,
    ramp_tex: engine_gpu::TextureSlotHandle,
    azure_tex: engine_gpu::TextureSlotHandle,
    coral_tex: engine_gpu::TextureSlotHandle,
    hud_tex: engine_gpu::TextureSlotHandle,
    moss_bytes: Vec<u8>,
    ramp_bytes: Vec<u8>,
    azure_bytes: Vec<u8>,
    coral_bytes: Vec<u8>,
    hud_bytes: Vec<u8>,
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
    Ok(digest)
}

fn build_scene(gpu: &mut GpuDevice) -> Result<ObliqueDemoScene, engine_gpu::GpuError> {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR_RGBA,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )?;

    let moss_bytes = MOSS_RGBA.repeat(4);
    let azure_bytes = AZURE_RGBA.repeat(4);
    let coral_bytes = CORAL_HALF_RGBA.repeat(4);
    let hud_bytes = HUD_RGBA.repeat(4);
    // 4x1 gold ramp texture with right-quarter alpha hole (`x in [110, 140]`).
    let mut ramp_bytes = Vec::new();
    for _ in 0..3 {
        ramp_bytes.extend_from_slice(&GOLD_RGBA);
    }
    ramp_bytes.extend_from_slice(&[240, 200, 32, 0]);

    let moss_tex = renderer.register_rgba8_texture(gpu, "ob_moss", 2, 2, &moss_bytes)?;
    let ramp_tex = renderer.register_rgba8_texture(gpu, "ob_ramp", 4, 1, &ramp_bytes)?;
    let azure_tex = renderer.register_rgba8_texture(gpu, "ob_azure", 2, 2, &azure_bytes)?;
    let coral_tex = renderer.register_rgba8_texture(gpu, "ob_coral", 2, 2, &coral_bytes)?;
    let hud_tex = renderer.register_rgba8_texture(gpu, "ob_hud", 2, 2, &hud_bytes)?;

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
    let ramp_mesh = ObliqueMesh2d::new(ramp_geom, Some(ramp_tex)).with_stable_id(10);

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
    let floor_mesh = ObliqueMesh2d::new(floor_geom, Some(azure_tex)).with_stable_id(20);

    let mut ground =
        Sprite2d::new(moss_tex, [0.0, 0.0], [160.0, 90.0]).with_render_layer(RenderLayer2d(-100));
    ground.stable_id = 1;

    // Crossing translucent coral ribbon (`x in 24..128, y in 34..54`, foot y = 54.0 -> card H = 10 at y = 44).
    let mut ribbon = Sprite2d::new(coral_tex, [24.0, 34.0], [104.0, 20.0]);
    ribbon.layer = Layer2d::ACTORS;
    ribbon.stable_id = 2;

    // Tall convex `LightProxy2d` column actor (`x in 88..104, y in 52..64`, foot = [96, 64], Box H = 30.0)
    // standing in front of the high ramp (`H_ramp ~ 17`) where an unproxied card (`H = 6`) would be hidden!
    let mut column_sp = Sprite2d::new(coral_tex, [88.0, 52.0], [16.0, 12.0]);
    column_sp.layer = Layer2d::ACTORS;
    column_sp.stable_id = 3;
    let tall_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-8.0, -4.0, 0.0],
        max: [8.0, 16.0, 30.0],
    })]);

    let mut hud = Sprite2d::new(hud_tex, [8.0, 6.0], [18.0, 10.0]);
    hud.layer = Layer2d::UI;
    hud.stable_id = 4;

    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    Ok(ObliqueDemoScene {
        renderer,
        camera,
        meshes: vec![ramp_mesh, floor_mesh],
        sprites: vec![
            ObliqueSprite2d::new(ground),
            ObliqueSprite2d::new(ribbon),
            ObliqueSprite2d::new(column_sp).with_proxy(tall_proxy),
            ObliqueSprite2d::new(hud),
        ],
        moss_tex,
        ramp_tex,
        azure_tex,
        coral_tex,
        hud_tex,
        moss_bytes,
        ramp_bytes,
        azure_bytes,
        coral_bytes,
        hud_bytes,
    })
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    verify_world_space_and_painted_rig().expect("world_space + painted rig");
    verify_adr0009_camera_rig_digest().expect("ADR-0009 CameraRig digest");
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let mut scene = build_scene(&mut gpu).expect("build_scene");
    let (tex, stats) = scene
        .renderer
        .render_with_oblique(&mut gpu, &scene.camera, &scene.meshes, &scene.sprites)
        .expect("render_with_oblique");
    let gpu_rgba = gpu.readback_rgba8(tex).expect("readback");
    let mut cpu_rgba = vec![0u8; usize::try_from(W * H * 4).unwrap()];
    rasterize_oblique_scene_cpu_2d(
        &scene.camera,
        CLEAR_RGBA,
        &scene.meshes,
        &scene.sprites,
        |slot| {
            if slot == scene.moss_tex {
                Some((2, 2, &scene.moss_bytes))
            } else if slot == scene.ramp_tex {
                Some((4, 1, &scene.ramp_bytes))
            } else if slot == scene.azure_tex {
                Some((2, 2, &scene.azure_bytes))
            } else if slot == scene.coral_tex {
                Some((2, 2, &scene.coral_bytes))
            } else if slot == scene.hud_tex {
                Some((2, 2, &scene.hud_bytes))
            } else {
                None
            }
        },
        &mut cpu_rgba,
        W,
        H,
    );
    let mismatches = gpu_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_rgba.as_chunks::<4>().0.iter())
        .filter(|(g, c)| (0..3).any(|k| g[k].abs_diff(c[k]) > 2))
        .count();
    let rgb_at = |x: u32, y: u32| -> [u8; 3] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [gpu_rgba[i], gpu_rgba[i + 1], gpu_rgba[i + 2]]
    };
    println!(
        "stats={stats:?} cpu_mismatches={mismatches} moss={:?} low_front={:?} high_occluded={:?} hole_front={:?} proxy_tall={:?} ui={:?}",
        rgb_at(150, 10),
        rgb_at(36, 44),
        rgb_at(96, 44),
        rgb_at(118, 44),
        rgb_at(96, 58),
        rgb_at(14, 10)
    );
    assert_eq!(mismatches, 0);
    assert_eq!(stats.oblique_mesh_count, 2);
    assert_eq!(stats.oblique_triangle_count, 4);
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
        let cw = W * 2;
        let ch = H * 2;
        canvas.set_width(cw);
        canvas.set_height(ch);

        if let Err(err) = verify_world_space_and_painted_rig() {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }

        let cfg = engine_gpu::SurfaceConfig {
            width: cw,
            height: ch,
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

        // Zero-cost empty oblique frame check first.
        match scene
            .renderer
            .render_with_oblique(&mut gpu, &scene.camera, &[], &[])
        {
            Ok((_, idle)) if idle.oblique_mesh_count == 0 && idle.oblique_triangle_count == 0 => {}
            Ok((_, idle)) => {
                let _ = canvas.set_attribute(
                    "data-patina-gpu-error",
                    &format!("non-zero idle oblique stats: {idle:?}"),
                );
                return;
            }
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        }

        let (out_tex, stats) = match scene.renderer.render_with_oblique(
            &mut gpu,
            &scene.camera,
            &scene.meshes,
            &scene.sprites,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            scene
                .renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, out_tex)
                .expect("present_to_surface");
            gpu.present(frame);
        }

        // Cross-check CPU reference oracle on 32-bit Wasm (`ptr_bits == 32`)!
        let mut cpu_rgba = vec![0u8; usize::try_from(W * H * 4).unwrap()];
        rasterize_oblique_scene_cpu_2d(
            &scene.camera,
            CLEAR_RGBA,
            &scene.meshes,
            &scene.sprites,
            |slot| {
                if slot == scene.moss_tex {
                    Some((2, 2, &scene.moss_bytes))
                } else if slot == scene.ramp_tex {
                    Some((4, 1, &scene.ramp_bytes))
                } else if slot == scene.azure_tex {
                    Some((2, 2, &scene.azure_bytes))
                } else if slot == scene.coral_tex {
                    Some((2, 2, &scene.coral_bytes))
                } else if slot == scene.hud_tex {
                    Some((2, 2, &scene.hud_bytes))
                } else {
                    None
                }
            },
            &mut cpu_rgba,
            W,
            H,
        );
        let hi_occ = usize::try_from((44 * W + 96) * 4).unwrap();
        if cpu_rgba[hi_occ..hi_occ + 3] != [240, 200, 32] {
            let _ = canvas.set_attribute(
                "data-patina-gpu-error",
                "wasm32 CPU oblique oracle mismatch",
            );
            return;
        }

        let cam_digest = match verify_adr0009_camera_rig_digest() {
            Ok(d) => d,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err);
                return;
            }
        };

        let ptr_bits = usize::BITS;
        let golden = format!(
            "ptr_bits={ptr_bits}:ppm=32:oblique_tris=4:rig_passthrough=1:cam_rig=0x{cam_digest:016x}"
        );
        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let stats_json = serde_json::to_string(&stats).unwrap_or_default();
        let _ = canvas.set_attribute("data-patina-32bit-golden", &golden);
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-2d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        log::info!("{}", gpu.diagnostic_report().adapter_summary_line());
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}
