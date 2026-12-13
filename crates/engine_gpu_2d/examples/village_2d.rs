//! Combined native + browser (`wasm32-unknown-unknown`) standalone 2D engine showcase:
//! frustum-culled stone tilemap chunk, exposed-edge 2D raycast shadows behind a stone pillar,
//! fixed-tick sprite-sheet animation, palette-swapped companion, deterministic ember particles,
//! 9-slice HUD banner, and built-in crisp 5x7 pixel font — zero direct `wgpu` dependency.

use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy};
use engine_gpu_2d::{
    Bone2d, BoneTransform2d, Camera2d, IndexedImage2d, Layer2d, Lighting2dSettings, LoopMode2d,
    NineSlice2d, Palette2d, ParticleEmitterConfig2d, ParticlePool2d, PixelFont2d, PointLight2d,
    PsdBlendMode, PsdCompression, PsdDocument2d, PsdLayer2d, Renderer2d, Renderer2dConfig, Rig2d,
    Spline2d, SplineTerrainStyle2d, Sprite2d, SpriteAnimator2d, SpriteAttachment2d, SpriteClip2d,
    SpriteSheet2d, SpriteSwapOverride2d, SpriteSwapTable2d, TILE_FLIP_X, TextAlign2d, TextStyle2d,
    TilemapChunk2d, TwoBoneIk2d, emit_psd_layer_sprites, emit_spline_terrain_sprites, encode_psd,
    generate_ui_frame_rgba8, parse_psd, solve_two_bone_ik_2d,
};

const W: u32 = 160;
const H: u32 = 90;

/// Generates a 2x1 pixel-art tileset (`32 x 16` RGBA8):
/// tile 1 = weathered cobblestone floor, tile 2 = chiseled dark-stone wall pillar.
fn generate_village_tileset_rgba8() -> (u32, u32, Vec<u8>) {
    let w = 32u32;
    let h = 16u32;
    let mut out = vec![0u8; usize::try_from(w * h * 4).unwrap()];
    for y in 0..h {
        for x in 0..w {
            let px = if x < 16 {
                // Cobblestone tile (two offset rows of stones + mortar lines)
                let row_off = if y >= 8 { 4 } else { 0 };
                let bx = (x + row_off) % 8;
                let by = y % 8;
                if bx == 0 || by == 0 {
                    [74, 82, 96, 255]
                } else if bx == 1 || by == 1 {
                    [138, 148, 164, 255]
                } else {
                    [116, 126, 142, 255]
                }
            } else {
                // Dark castle pillar brick
                let lx = x - 16;
                let border = lx == 0 || lx == 15 || y == 0 || y == 15;
                let mortar = y == 8 || (y < 8 && lx == 8) || (y >= 8 && lx == 4);
                if border {
                    [34, 40, 56, 255]
                } else if mortar {
                    [44, 52, 70, 255]
                } else if lx == 1 || y == 1 {
                    [92, 102, 126, 255]
                } else {
                    [66, 74, 96, 255]
                }
            };
            let idx = usize::try_from((y * w + x) * 4).unwrap();
            out[idx..idx + 4].copy_from_slice(&px);
        }
    }
    (w, h, out)
}

/// Builds a 2-frame `16 x 8` indexed-color pixel-art adventurer sprite sheet (`0` = transparent,
/// `1` = outline, `2` = tunic primary, `3` = skin/visor, `4` = trim/gold).
fn generate_hero_sheet_indexed() -> IndexedImage2d {
    const F0: [&str; 8] = [
        "..1111..", ".122221.", ".133331.", ".124421.", "12222221", ".122221.", ".11..11.",
        ".11..11.",
    ];
    const F1: [&str; 8] = [
        "..1111..", ".122221.", ".133331.", ".124421.", "12244221", ".122221.", "..1111..",
        ".11..11.",
    ];
    let mut indices = vec![0u8; 16 * 8];
    for (frame_i, rows) in [F0, F1].iter().enumerate() {
        for (y, row) in rows.iter().enumerate() {
            for (x, ch) in row.bytes().enumerate() {
                let v = match ch {
                    b'1' => 1,
                    b'2' => 2,
                    b'3' => 3,
                    b'4' => 4,
                    _ => 0,
                };
                let gx = frame_i * 8 + x;
                indices[y * 16 + gx] = v;
            }
        }
    }
    IndexedImage2d {
        width: 16,
        height: 8,
        indices,
    }
}

fn generate_spark_rgba8() -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let core = (1..=2).contains(&x) && (1..=2).contains(&y);
            let px = if core {
                [255, 250, 200, 255]
            } else {
                [255, 170, 60, 120]
            };
            out.extend_from_slice(&px);
        }
    }
    out
}

fn build_village(
    gpu: &mut GpuDevice,
) -> Result<(Renderer2d, Camera2d, Vec<Sprite2d>, Lighting2dSettings, u64), engine_gpu::GpuError> {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            ..Renderer2dConfig::default()
        },
    )?;

    let (ts_w, ts_h, ts_rgba) = generate_village_tileset_rgba8();
    let tex_tiles = renderer.register_rgba8_texture(gpu, "village_tiles", ts_w, ts_h, &ts_rgba)?;

    let hero_indexed = generate_hero_sheet_indexed();
    let pal_crimson = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [24, 22, 34, 255],
            [228, 68, 74, 255],
            [248, 214, 178, 255],
            [250, 208, 92, 255],
        ],
    };
    let pal_emerald = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [20, 30, 34, 255],
            [52, 208, 120, 255],
            [240, 218, 186, 255],
            [175, 245, 255, 255],
        ],
    };
    let tex_hero = renderer.register_rgba8_texture(
        gpu,
        "hero_sheet",
        hero_indexed.width,
        hero_indexed.height,
        &pal_crimson.bake_rgba8(&hero_indexed),
    )?;
    // Prove hot palette swap behind a live slot handle for the emerald ranger!
    let tex_ranger = renderer.register_rgba8_texture(
        gpu,
        "ranger_sheet",
        hero_indexed.width,
        hero_indexed.height,
        &pal_crimson.bake_rgba8(&hero_indexed),
    )?;
    renderer.replace_rgba8_texture(
        gpu,
        tex_ranger,
        "ranger_sheet_emerald",
        hero_indexed.width,
        hero_indexed.height,
        &pal_emerald.bake_rgba8(&hero_indexed),
    )?;

    let tex_spark =
        renderer.register_rgba8_texture(gpu, "ember_spark", 4, 4, &generate_spark_rgba8())?;
    let tex_dirt =
        renderer.register_rgba8_texture(gpu, "spline_dirt", 4, 4, &[86, 58, 42, 255].repeat(16))?;
    let tex_grass = renderer.register_rgba8_texture(
        gpu,
        "spline_grass",
        4,
        4,
        &[68, 186, 86, 255].repeat(16),
    )?;
    let tex_knight_body = renderer.register_rgba8_texture(
        gpu,
        "knight_body",
        4,
        4,
        &[82, 118, 206, 255].repeat(16),
    )?;
    let tex_knight_arm = renderer.register_rgba8_texture(
        gpu,
        "knight_arm",
        4,
        4,
        &[214, 184, 146, 255].repeat(16),
    )?;
    let tex_steel_blade = renderer.register_rgba8_texture(
        gpu,
        "steel_blade",
        4,
        4,
        &[192, 214, 232, 255].repeat(16),
    )?;
    let tex_ruby_blade =
        renderer.register_rgba8_texture(gpu, "ruby_blade", 4, 4, &[248, 72, 92, 255].repeat(16))?;
    let tex_panel = renderer.register_rgba8_texture(
        gpu,
        "hud_panel",
        16,
        16,
        &generate_ui_frame_rgba8(
            16,
            [242, 204, 108, 255],
            [92, 120, 176, 255],
            [22, 28, 48, 236],
        ),
    )?;
    let font = PixelFont2d::upload_builtin(&mut renderer, gpu)?;

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 14x8 tilemap (16x16 tiles) -> 10x6 visible + 52 off-screen frustum-culled!
    let mut chunk = TilemapChunk2d::new([0.0, 0.0], [16.0, 16.0], 14, 8, 2, 1, tex_tiles);
    for r in 0..8 {
        for c in 0..14 {
            let t = if (c + r) % 2 == 0 { 1 } else { 1 | TILE_FLIP_X };
            chunk.set_tile(c, r, t);
        }
    }
    // Stone shadow-casting wall pillar at col=6, row=2..4 (x=96..112, y=32..64)
    chunk.set_tile(6, 2, 2);
    chunk.set_tile(6, 3, 2);

    let mut sprites = Vec::new();
    let _visible_tiles = chunk.emit_visible_sprites(&cam, &mut sprites);
    let occluders = chunk.extract_wall_occluders(&cam, |id| id == 2);

    // Fixed-tick sprite-sheet animation (Hero frame 1, Ranger frame 0)
    let hero_sheet = SpriteSheet2d::from_grid(tex_hero, [16, 8], 2, 1);
    let ranger_sheet = SpriteSheet2d::from_grid(tex_ranger, [16, 8], 2, 1);
    let idle_clip = SpriteClip2d::uniform("idle", &[0, 1], 12, LoopMode2d::PingPong);
    let mut anim = SpriteAnimator2d::default();
    anim.advance_ticks(14);
    let mut hero_sp =
        hero_sheet.sprite_for_frame(anim.current_frame(&idle_clip), [32.0, 44.0], [16.0, 16.0]);
    hero_sp.stable_id = 1001;
    sprites.push(hero_sp);

    let mut ranger_sp = ranger_sheet.sprite_for_frame(0, [124.0, 44.0], [16.0, 16.0]);
    ranger_sp.flip_x = true;
    ranger_sp.stable_id = 1002;
    sprites.push(ranger_sp);

    // Deterministic fixed-tick brazier ember particles at (68, 52)
    let mut embers = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [68.0, 52.0],
            spawn_jitter_px: [4.0, 2.0],
            base_vel_px_per_tick: [0.02, -0.52],
            vel_jitter_px_per_tick: [0.22, 0.16],
            size_start_end_px: [4.0, 1.5],
            ..ParticleEmitterConfig2d::default()
        },
        32,
        0x5041_5449_4E41_3244,
    );
    for _ in 0..28 {
        embers.spawn(1);
        embers.step_tick();
    }
    let sim_digest = embers.state_digest_u64();
    let _ = embers.emit_sprites(tex_spark, 2000, &mut sprites);

    // Brazier glow core
    let mut brazier_core = Sprite2d::new(tex_spark, [62.0, 47.0], [12.0, 12.0]);
    brazier_core.layer = Layer2d::FX;
    brazier_core.blend = BlendMode::Additive;
    brazier_core.tint = [1.0, 0.85, 0.35, 1.0];
    brazier_core.stable_id = 2500;
    sprites.push(brazier_core);

    // Curved 2D Catmull-Rom foreground grassy spline hill across bottom edge (y = 76..88)
    let foreground_hill = Spline2d::open(vec![
        [0.0, 82.0],
        [42.0, 77.0],
        [84.0, 83.0],
        [126.0, 76.0],
        [160.0, 81.0],
    ]);
    let hill_samples = foreground_hill.sample_polyline(8);
    let _ = emit_spline_terrain_sprites(
        &hill_samples,
        &SplineTerrainStyle2d {
            fill_texture: tex_dirt,
            cap_texture: tex_grass,
            fill_column_width_px: 3.0,
            fill_bottom_y_px: 90.0,
            cap_thickness_px: 3.5,
            fill_tint: [1.0, 1.0, 1.0, 1.0],
            cap_tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::ACTORS,
            sort_y: 86.0,
        },
        5000,
        &mut sprites,
    );

    // 2D cutout skeletal knight standing on the left hill slope with 2-bone IK aiming his
    // runtime sprite-swapped ruby blade toward the brazier!
    let knight_rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "torso".to_owned(),
                parent: None,
                length_px: 10.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "upper_arm".to_owned(),
                parent: Some(0),
                length_px: 8.0,
                rest_local: BoneTransform2d {
                    pos_px: [3.0, -2.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "forearm".to_owned(),
                parent: Some(1),
                length_px: 8.0,
                rest_local: BoneTransform2d {
                    pos_px: [8.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "hand".to_owned(),
                parent: Some(2),
                length_px: 3.0,
                rest_local: BoneTransform2d {
                    pos_px: [8.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: vec![
            SpriteAttachment2d {
                slot_name: "torso".to_owned(),
                bone_index: 0,
                texture: tex_knight_body,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [8.0, 12.0],
                pivot_uv: [0.5, 0.5],
                local_offset_px: [0.0, 0.0],
                rotation_offset_rad: 0.0,
                tint: [1.0, 1.0, 1.0, 1.0],
                z_order: 0,
                flip_x: false,
                flip_y: false,
            },
            SpriteAttachment2d {
                slot_name: "upper_arm".to_owned(),
                bone_index: 1,
                texture: tex_knight_arm,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [8.0, 3.0],
                pivot_uv: [0.0, 0.5],
                local_offset_px: [0.0, 0.0],
                rotation_offset_rad: 0.0,
                tint: [1.0, 1.0, 1.0, 1.0],
                z_order: 1,
                flip_x: false,
                flip_y: false,
            },
            SpriteAttachment2d {
                slot_name: "forearm".to_owned(),
                bone_index: 2,
                texture: tex_knight_arm,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [8.0, 3.0],
                pivot_uv: [0.0, 0.5],
                local_offset_px: [0.0, 0.0],
                rotation_offset_rad: 0.0,
                tint: [0.95, 0.90, 0.85, 1.0],
                z_order: 2,
                flip_x: false,
                flip_y: false,
            },
            SpriteAttachment2d {
                slot_name: "weapon".to_owned(),
                bone_index: 3,
                texture: tex_steel_blade,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [11.0, 3.5],
                pivot_uv: [0.0, 0.5],
                local_offset_px: [0.0, 0.0],
                rotation_offset_rad: 0.0,
                tint: [1.0, 1.0, 1.0, 1.0],
                z_order: 3,
                flip_x: false,
                flip_y: false,
            },
        ],
    };
    let knight_x = 18.0f32;
    let knight_y = Spline2d::height_at_x(&hill_samples, knight_x).map_or(72.0, |(gy, _)| gy - 8.0);
    let mut knight_pose = knight_rig.rest_pose();
    let _ = solve_two_bone_ik_2d(
        &knight_rig,
        [knight_x, knight_y],
        false,
        &mut knight_pose,
        TwoBoneIk2d {
            root_bone: 1,
            mid_bone: 2,
            end_bone: 3,
            target_world_px: [34.0, knight_y - 5.0],
            bend_clockwise: false,
            weight: 1.0,
        },
    );
    let mut knight_swaps = SpriteSwapTable2d::default();
    knight_swaps.set_slot(
        "weapon",
        SpriteSwapOverride2d {
            texture: tex_ruby_blade,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: None,
            size_px: None,
        },
    );
    knight_rig.emit_sprites(
        [knight_x, knight_y],
        false,
        &knight_pose,
        Some(&knight_swaps),
        Layer2d::ACTORS,
        knight_y + 6.0,
        6000,
        &mut sprites,
    );

    // PackBits-RLE layered PSD crest emblem parsed & uploaded live (hidden guide layer skipped!)
    let psd_doc = PsdDocument2d {
        width: 12,
        height: 12,
        layers: vec![
            PsdLayer2d {
                name: "shield_base".to_owned(),
                left: 0,
                top: 0,
                width: 12,
                height: 12,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [48, 72, 132, 255].repeat(12 * 12),
            },
            PsdLayer2d {
                name: "shield_sigil".to_owned(),
                left: 3,
                top: 3,
                width: 6,
                height: 6,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [244, 206, 88, 255].repeat(6 * 6),
            },
            PsdLayer2d {
                name: "hidden_guide".to_owned(),
                left: 0,
                top: 0,
                width: 12,
                height: 12,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [255, 0, 255, 255].repeat(12 * 12),
            },
        ],
    };
    let psd_bytes = encode_psd(&psd_doc, PsdCompression::PackBitsRle);
    let psd_parsed = parse_psd(&psd_bytes).expect("RLE village crest PSD must parse");
    let psd_uploaded = psd_parsed.upload_visible_layers(&mut renderer, gpu, "village_crest")?;
    emit_psd_layer_sprites(
        &psd_uploaded,
        [142.0, 28.0],
        Layer2d::ACTORS,
        35.0,
        7000,
        &mut sprites,
    );

    // Crisp 9-slice HUD banner + centered built-in 5x7 PixelFont2d title
    let panel = NineSlice2d::new(tex_panel, [16, 16], [3, 3, 3, 3]);
    let _ = panel.emit_sprites([6.0, 4.0], [148.0, 20.0], 3000, &mut sprites);
    let title_style = TextStyle2d {
        scale: 1,
        color: [1.0, 0.96, 0.78, 1.0],
        align: TextAlign2d::Center,
        max_width_px: Some(140.0),
        ..TextStyle2d::default()
    };
    let _ = font.emit_sprites(
        "PATINA 2D SHADOWS",
        [10.0, 10.0],
        &title_style,
        4000,
        &mut sprites,
    );

    let lighting = Lighting2dSettings {
        ambient_rgb: [0.22, 0.26, 0.38],
        lights: vec![PointLight2d::point(
            [68.0, 50.0],
            88.0,
            1.45,
            [1.0, 0.88, 0.58],
        )],
        occluders,
    };

    Ok((renderer, cam, sprites, lighting, sim_digest))
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let (mut renderer, cam, sprites, lighting, sim_digest) =
        build_village(&mut gpu).expect("build_village");
    let (tex, stats) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting))
        .expect("render");
    let pixels = gpu.readback_rgba8(tex).expect("readback");
    println!("village_2d stats={stats:?} sim_digest={sim_digest:#018x}");
    if let Some(out) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out).expect("create PNG");
        let mut enc = png::Encoder::new(file, W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("header");
        w.write_image_data(&pixels).expect("pixels");
        println!("wrote 2D village PNG to {out}");
    }
    renderer.destroy(&mut gpu).expect("destroy");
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

        let (mut renderer, cam, sprites, lighting, sim_digest) = match build_village(&mut gpu) {
            Ok(s) => s,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        let (out_tex, stats) = match renderer.render(&mut gpu, &cam, &sprites, Some(&lighting)) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, out_tex)
                .expect("present_to_surface");
            gpu.present(frame);
        }

        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let stats_json = serde_json::to_string(&stats).unwrap_or_default();
        let _ = canvas.set_attribute(
            "data-patina-32bit-golden",
            &format!("ptr_bits={}:sim_digest={sim_digest:#018x}", usize::BITS),
        );
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-2d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}
