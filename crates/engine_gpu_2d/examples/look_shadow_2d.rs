//! Dual native + browser (`wasm32-unknown-unknown`) 2D Look-stack, `R8Unorm` `Max`-blend
//! cast/contact shadow, `2×2` affine foliage sway shear, GPU-indexed `PaletteStrip2d` cycling,
//! tiled `NineSlice2d`, `meadow_day(32)` 3D-LUT color grade, and WCAG-safe `ScreenTransition2d`
//! proof rendered 100% through `engine_gpu_2d` + `engine_gpu` with zero direct `wgpu` dependency.

use engine_gpu::{GpuDevice, NegotiationPolicy};
#[cfg(not(target_family = "wasm"))]
use engine_gpu_2d::grade_apply_cpu_2d;
use engine_gpu_2d::{
    Camera2d, FLASH_MIN_ONSET_INTERVAL_NS_2D, FlashLimiter2d, FogSettings2d, FogState2d,
    GRADE_LUT_DEFAULT_SIZE_2D, GradeLut2d, GradeLutHandle2d, GradeSettings2d, IndexedImage2d,
    IndexedShadowCaster2d, IndexedSprite2d, Layer2d, MaterialBlend2d, MaterialDef, MaterialImage2d,
    MaterialLibrary2d, MaterialParameter2d, MaterialStage2d, MaterialTextureDef2d,
    MaterialUniformDef2d, NineSlice2d, Palette2d, PaletteStrip2d, RenderLayer2d, Renderer2d,
    Renderer2dConfig, ScreenTransition2d, ShadowCaster2d, ShadowSettings2d, SliceMode2d, Sprite2d,
    SpriteShadowCaster2d, TransitionDirection2d, TransitionKind2d, VignetteSettings2d,
    fog_noise_value_2d, pillow_ellipse_rows_2d, vignette_width_for_zoom_2d,
};

const W: u32 = 160;
const H: u32 = 90;
const CLEAR_RGBA: [u8; 4] = [20, 28, 44, 255];
const STONE_RGBA: [u8; 4] = [180, 172, 148, 255];
const EMERALD_RGBA: [u8; 4] = [44, 188, 96, 255];
const GOLD_RGBA: [u8; 4] = [244, 200, 56, 255];
const HUD_RGBA: [u8; 4] = [236, 248, 255, 255];
const WIPE_RGB: [u8; 3] = [12, 18, 32];
const PINNED_MEADOW_LUT32_SUM: u64 = 1_483_411_827_710;

struct LookShadowScene {
    renderer: Renderer2d,
    camera: Camera2d,
    sprites: Vec<Sprite2d>,
    indexed_sprites: Vec<IndexedSprite2d>,
    shadow_casters: Vec<SpriteShadowCaster2d>,
    indexed_shadow_casters: Vec<IndexedShadowCaster2d>,
    shadow_settings: ShadowSettings2d,
    grade_lut: GradeLut2d,
    grade_handle: GradeLutHandle2d,
    transition: ScreenTransition2d,
}

fn verify_deterministic_invariants(meadow_lut: &GradeLut2d) -> Result<(), String> {
    let lut_sum: u64 = meadow_lut
        .rgba8
        .iter()
        .enumerate()
        .map(|(i, &b)| (u64::try_from(i).unwrap_or(0) + 1) * u64::from(b))
        .sum();
    if lut_sum != PINNED_MEADOW_LUT32_SUM {
        return Err(format!(
            "meadow_day(32) byte sum mismatch: got {lut_sum}, expected {PINNED_MEADOW_LUT32_SUM}"
        ));
    }
    let rows_30x8 = pillow_ellipse_rows_2d(30, 8);
    let expected_30x8 = [
        (8, 21),
        (3, 26),
        (1, 28),
        (0, 29),
        (0, 29),
        (1, 28),
        (3, 26),
        (8, 21),
    ];
    if rows_30x8.as_slice() != expected_30x8 {
        return Err(format!(
            "pillow_ellipse_rows_2d(30, 8) mismatch: got {rows_30x8:?}"
        ));
    }
    let mut limiter = FlashLimiter2d::new();
    let t0 = 1_000_000_000_u64;
    let ok1 = limiter.allow(1, 1.0, t0, true);
    let ok2 = limiter.allow(2, 1.0, t0 + FLASH_MIN_ONSET_INTERVAL_NS_2D, true);
    let ok3 = limiter.allow(3, 1.0, t0 + FLASH_MIN_ONSET_INTERVAL_NS_2D * 2, true);
    let blocked4 = !limiter.allow(
        4,
        1.0,
        t0 + FLASH_MIN_ONSET_INTERVAL_NS_2D * 2 + 10_000,
        true,
    );
    if !(ok1 && ok2 && ok3 && blocked4) {
        return Err(format!(
            "WCAG FlashLimiter2d invariant failed: ({ok1}, {ok2}, {ok3}, {blocked4})"
        ));
    }
    Ok(())
}

fn verify_fog_and_vignette_pass(
    gpu: &mut GpuDevice,
    scene: &mut LookShadowScene,
) -> Result<(), String> {
    let (nw, nh, noise_rgba) = fog_noise_value_2d(32, 8, 0x51c2_2601);
    let noise_slot = scene
        .renderer
        .register_rgba8_texture(gpu, "look_fog_noise_32", nw, nh, &noise_rgba)
        .map_err(|e| e.to_string())?;
    let fog_cfg = FogSettings2d {
        enabled: true,
        color_rgb: [0.84, 0.91, 0.98],
        opacity: 0.48,
        noise: Some(noise_slot),
        noise_world_px: 4.0,
        drift_px_per_sec: [12.0, -8.0],
    };
    let mut fog_state = FogState2d::new();
    fog_state.advance(&fog_cfg, [nw, nh], 1.25, false);
    let snapped = fog_state.snapped_offset(2);
    let vig_cfg = VignetteSettings2d {
        enabled: true,
        color_rgb: [0.05, 0.03, 0.12],
        edge_opacity: 0.65,
        width_px: 18.0,
    };
    let (_, fstats) = scene
        .renderer
        .render_with_look_and_fog(
            gpu,
            &scene.camera,
            &[],
            &[],
            &scene.sprites,
            &scene.indexed_sprites,
            &scene.shadow_casters,
            &scene.indexed_shadow_casters,
            None,
            None,
            Some((&fog_cfg, snapped)),
            Some(&vig_cfg),
            None,
            0,
            true,
        )
        .map_err(|e| e.to_string())?;
    scene
        .renderer
        .unregister_rgba8_texture(gpu, noise_slot)
        .map_err(|e| e.to_string())?;
    if !fstats.fog_active || !fstats.vignette_active {
        return Err(format!(
            "expected fog_active && vignette_active, got fog={} vig={}",
            fstats.fog_active, fstats.vignette_active
        ));
    }
    if (vignette_width_for_zoom_2d(40.0, 3, 4) - 30.0).abs() > 1e-5 {
        return Err("vignette_width_for_zoom_2d(40.0, 3, 4) != 30.0".to_owned());
    }
    Ok(())
}

fn verify_authored_material_pass(gpu: &mut GpuDevice) -> Result<(), String> {
    use std::collections::BTreeMap;

    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};

    let mut lib = MaterialLibrary2d::new(gpu).map_err(|e| e.to_string())?;
    let post_def = MaterialDef {
        id: "browser_post_tint".to_owned(),
        shader: "materials/browser_post_tint.wgsl".to_owned(),
        stage: MaterialStage2d::PostFog,
        blend: MaterialBlend2d::Replace,
        vertex_hook: false,
        uniforms: vec![MaterialUniformDef2d {
            name: "mix_w".to_owned(),
            default: MaterialParameter2d::Float(0.5),
        }],
        textures: vec![MaterialTextureDef2d {
            name: "mask".to_owned(),
            path: "textures/mask.png".to_owned(),
        }],
    };
    let post_wgsl = r#"
fn material_fragment(pixel: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    let m = tex_mask(pixel).r;
    return vec4<f32>(mix(base.rgb, vec3<f32>(0.2, 0.6, 1.0), param_mix_w() * m), base.a);
}
"#;
    lib.register(
        gpu,
        post_def,
        post_wgsl,
        &[MaterialImage2d::new(2, 2, [255_u8; 16].to_vec())],
    )
    .map_err(|e| e.to_string())?;

    let rt = gpu
        .create_texture(&TextureDesc {
            label: "look_mat2d_rt".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .map_err(|e| e.to_string())?;
    gpu.write_texture_2d(rt, &[100_u8, 80, 40, 255].repeat(16))
        .map_err(|e| e.to_string())?;
    lib.apply_post_material(gpu, "browser_post_tint", &BTreeMap::new(), rt, None)
        .map_err(|e| e.to_string())?;

    let surf_def = MaterialDef {
        id: "browser_surface_flash".to_owned(),
        shader: "materials/browser_surface_flash.wgsl".to_owned(),
        stage: MaterialStage2d::Surface,
        blend: MaterialBlend2d::Alpha,
        vertex_hook: false,
        uniforms: Vec::new(),
        textures: Vec::new(),
    };
    let surf_wgsl = r#"
fn material_fragment(_pixel: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 0.5 * base.a);
}
"#;
    lib.register(gpu, surf_def, surf_wgsl, &[])
        .map_err(|e| e.to_string())?;
    let surf_out = gpu
        .create_texture(&TextureDesc {
            label: "look_mat2d_surf_out".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .map_err(|e| e.to_string())?;
    lib.shade_surface_frame(
        gpu,
        "browser_surface_flash",
        &BTreeMap::new(),
        rt,
        None,
        None,
        [0, 0, 2, 2],
        [1, 1],
        surf_out,
    )
    .map_err(|e| e.to_string())?;

    gpu.destroy_texture(surf_out).map_err(|e| e.to_string())?;
    gpu.destroy_texture(rt).map_err(|e| e.to_string())?;
    lib.destroy(gpu).map_err(|e| e.to_string())?;
    Ok(())
}

fn build_scene(gpu: &mut GpuDevice) -> Result<LookShadowScene, engine_gpu::GpuError> {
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

    let stone_tex =
        renderer.register_rgba8_texture(gpu, "meadow_stone", 2, 2, &STONE_RGBA.repeat(4))?;
    let emerald_tex =
        renderer.register_rgba8_texture(gpu, "tree_emerald", 2, 2, &EMERALD_RGBA.repeat(4))?;
    let hud_tex = renderer.register_rgba8_texture(gpu, "hud_panel", 8, 8, &HUD_RGBA.repeat(64))?;

    // GPU-indexed 4x4 statue + cycled Palette2d row (slot 1 rotated into GOLD_RGBA).
    let base_palette = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [60, 120, 220, 255],
            GOLD_RGBA,
            [180, 72, 160, 255],
        ],
    };
    let cycled = base_palette.cycled_subrange(1, 3, 10.0, 12, 60.0);
    let strip = PaletteStrip2d::from_palette(&cycled).expect("valid palette strip");
    let idx_img = IndexedImage2d {
        width: 4,
        height: 4,
        indices: vec![1u8; 16],
    };
    let statue_idx_tex = renderer.register_index_texture(gpu, "statue_idx", &idx_img)?;
    let statue_pal_tex = renderer.register_palette_strip(gpu, "statue_pal", &strip)?;

    let grade_lut =
        GradeLut2d::meadow_day(GRADE_LUT_DEFAULT_SIZE_2D).expect("meadow_day(32) grade LUT");
    let grade_handle = renderer.register_grade_lut(gpu, "meadow_day_32", &grade_lut)?;

    let mut ground = Sprite2d::new(stone_tex, [0.0, 0.0], [160.0, 90.0]);
    ground.layer = Layer2d::GROUND;
    ground.stable_id = 1;

    // Swayed emerald tree (`pivot_uv = [0.5, 1.0]` foot at y = 52.0, `shear_x = -0.35` shifts top right).
    let mut tree = Sprite2d::new(emerald_tex, [56.0, 20.0], [20.0, 32.0])
        .with_pivot_uv([0.5, 1.0])
        .with_sway_shear_x(-0.35);
    tree.layer = Layer2d::ACTORS;
    tree.stable_id = 2;

    // GPU-indexed statue (`[74.0, 36.0]`, `[16.0, 16.0]`, `pivot_uv = [0.5, 1.0]` foot at y = 52.0)
    // whose cast/contact shadow overlaps the tree's cast shadow on Layer2d::GROUND at (78, 56).
    let mut statue = IndexedSprite2d::new(
        statue_idx_tex,
        statue_pal_tex,
        0,
        [74.0, 36.0],
        [16.0, 16.0],
    )
    .with_pivot_uv([0.5, 1.0]);
    statue.layer = Layer2d::ACTORS;
    statue.stable_id = 3;

    // Tiled NineSlice2d HUD badge inside the wipe zone (`x < 40`) on `Layer2d::UI` so it stays
    // crisp and ungraded/unwiped above `GradeSettings2d` and `ScreenTransition2d`.
    let mut sprites = vec![ground, tree];
    let hud_nine = NineSlice2d::new(hud_tex, [8, 8], [2, 2, 2, 2])
        .with_slice_modes(SliceMode2d::Tile, SliceMode2d::Tile);
    let hud_quads = hud_nine.emit_sprites([8.0, 8.0], [24.0, 16.0], 100, &mut sprites);
    assert!(hud_quads >= 9);

    let shadow_casters = vec![SpriteShadowCaster2d::new(
        tree,
        [2, 2],
        ShadowCaster2d::new(0.5),
    )];
    let indexed_shadow_casters = vec![IndexedShadowCaster2d::new(
        statue,
        [4, 4],
        ShadowCaster2d::new(0.5),
    )];

    let shadow_settings = ShadowSettings2d {
        enabled: true,
        color_rgb: [0.05, 0.07, 0.14],
        opacity: 0.45,
        shear_x: 0.9,
        anchor_offset_y: 0.0,
        contact_pad_x: 6.0,
        contact_height: 8.0,
        contact_offset_y: -4.0,
        receivers_below: RenderLayer2d::ACTORS,
        zoom: 1,
        scene_density: 1,
    };

    let mut transition = ScreenTransition2d::new(
        7,
        TransitionKind2d::Wipe,
        [
            f32::from(WIPE_RGB[0]) / 255.0,
            f32::from(WIPE_RGB[1]) / 255.0,
            f32::from(WIPE_RGB[2]) / 255.0,
            1.0,
        ],
        TransitionDirection2d::Cover,
        1_000_000_000,
    );
    transition.elapsed_ns = 250_000_000; // exact 25% left-to-right wipe (`x < 40`).

    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    Ok(LookShadowScene {
        renderer,
        camera,
        sprites,
        indexed_sprites: vec![statue],
        shadow_casters,
        indexed_shadow_casters,
        shadow_settings,
        grade_lut,
        grade_handle,
        transition,
    })
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let mut scene = build_scene(&mut gpu).expect("build_scene");
    verify_deterministic_invariants(&scene.grade_lut).expect("deterministic invariants");
    verify_fog_and_vignette_pass(&mut gpu, &mut scene).expect("fog_and_vignette_pass");
    verify_authored_material_pass(&mut gpu).expect("authored_material_pass");

    let grade = GradeSettings2d {
        enabled: true,
        lut_a: Some(scene.grade_handle),
        lut_b: None,
        blend: 0.0,
        strength: 1.0,
    };
    let (tex, stats) = scene
        .renderer
        .render_with_look(
            &mut gpu,
            &scene.camera,
            &[],
            &[],
            &scene.sprites,
            &scene.indexed_sprites,
            &scene.shadow_casters,
            &scene.indexed_shadow_casters,
            Some(&scene.shadow_settings),
            Some(&grade),
            Some(&scene.transition),
            500_000_000,
            true,
        )
        .expect("render_with_look");
    let pixels = gpu.readback_rgba8(tex).expect("readback");
    let rgb_at = |x: u32, y: u32| -> [u8; 3] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [pixels[i], pixels[i + 1], pixels[i + 2]]
    };
    let expected_lit_ground =
        grade_apply_cpu_2d(&scene.grade_lut, None, 0.0, 1.0, [180, 172, 148]).unwrap();
    let lit_ground = rgb_at(130, 20);
    let single_shadow = rgb_at(66, 60);
    let overlap_shadow = rgb_at(78, 56);
    let sheared_canopy = rgb_at(78, 22);
    let unsheared_gap = rgb_at(57, 22);
    let gold_statue = rgb_at(82, 44);
    let wiped_left = rgb_at(20, 60);
    let crisp_ui = rgb_at(16, 16);
    println!(
        "stats={stats:?} lit={lit_ground:?} (cpu={expected_lit_ground:?}) shadow_single={single_shadow:?} shadow_overlap={overlap_shadow:?} canopy={sheared_canopy:?} gap={unsheared_gap:?} statue={gold_statue:?} wipe={wiped_left:?} ui={crisp_ui:?}"
    );
    for c in 0..3 {
        assert!(lit_ground[c].abs_diff(expected_lit_ground[c]) <= 2);
        assert!(single_shadow[c].abs_diff(overlap_shadow[c]) <= 2);
        assert!(wiped_left[c].abs_diff(WIPE_RGB[c]) <= 2);
        assert!(crisp_ui[c].abs_diff(HUD_RGBA[c]) <= 2);
    }
    assert!(lit_ground[0] > single_shadow[0] + 45);
    assert!(sheared_canopy[1] > sheared_canopy[0] + 60);
    assert!(unsheared_gap[0] > 160);
    assert!(gold_statue[0] > 210 && gold_statue[1] > 170);

    if let Some(out) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out).expect("create PNG");
        let mut enc = png::Encoder::new(file, W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("header");
        w.write_image_data(&pixels).expect("pixels");
        println!("wrote 2D look + shadow PNG to {out}");
    }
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

        if let Err(err) = verify_deterministic_invariants(&scene.grade_lut) {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }

        // Verify zero-cost disabled Look/Shadow frame before active frame.
        if let Err(err) = scene.renderer.render_with_look(
            &mut gpu,
            &scene.camera,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            0,
            true,
        ) {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
            return;
        }

        if let Err(err) = verify_fog_and_vignette_pass(&mut gpu, &mut scene) {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }
        if let Err(err) = verify_authored_material_pass(&mut gpu) {
            let _ = canvas.set_attribute("data-patina-gpu-error", &err);
            return;
        }

        let grade = GradeSettings2d {
            enabled: true,
            lut_a: Some(scene.grade_handle),
            lut_b: None,
            blend: 0.0,
            strength: 1.0,
        };
        let (out_tex, stats) = match scene.renderer.render_with_look(
            &mut gpu,
            &scene.camera,
            &[],
            &[],
            &scene.sprites,
            &scene.indexed_sprites,
            &scene.shadow_casters,
            &scene.indexed_shadow_casters,
            Some(&scene.shadow_settings),
            Some(&grade),
            Some(&scene.transition),
            500_000_000,
            true,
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

        let ptr_bits = usize::BITS;
        let golden = format!(
            "ptr_bits={ptr_bits}:meadow_lut32={PINNED_MEADOW_LUT32_SUM}:wcag_flash_ok=1:fog_vignette_ok=1:material_ok=1"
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
