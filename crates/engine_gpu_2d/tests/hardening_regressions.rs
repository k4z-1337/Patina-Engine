//! Reproduced parser, deserialization, NaN-clamp, overflow, and dimension-cap regression tests for
//! `engine_gpu_2d` (verified failing at `9a44bdf` prior to library fixes).

use engine_gpu::TextureSlotHandle;
use engine_gpu_2d::{
    AseBlendMode, AseCel2d, AseColorDepth, AseError, AseFrame2d, AseLayer2d, AsepriteDoc2d, Bone2d,
    BoneTransform2d, Camera2d, FogOfWarGrid2d, Layer2d, Lighting2dSettings, MeshCage2d,
    ParallaxLayer2d, PointLight2d, PsdBlendMode, PsdCompression, PsdDocument2d, PsdLayer2d, Rig2d,
    ShadowSegment2d, SpriteSheet2d, TileProjection2d, TilemapChunk2d, TtfError, TwoBoneIk2d,
    bake_sdf_from_alpha_mask, encode_aseprite, encode_psd, generate_ui_frame_rgba8,
    pack_raw_lights, parse_aseprite, parse_psd, parse_ttf, segment_penumbra_occlusion_2d,
    solve_two_bone_ik_2d, spot_cone_attenuation_2d,
};

#[test]
fn generate_ui_frame_rgba8_caps_dimension_without_u32_overflow_panic() {
    // At 9a44bdf, `size = 32_769` panicked on `(y * dim + x) * 4` overflowing `u32::MAX`.
    let out = generate_ui_frame_rgba8(
        32_769,
        [10, 20, 30, 255],
        [40, 50, 60, 255],
        [70, 80, 90, 255],
    );
    assert!(!out.is_empty());
    assert!(out.len() <= 1024 * 1024 * 4);
}

#[test]
fn aseprite_composite_frame_handles_short_cel_rgba8_without_panicking() {
    let doc = AsepriteDoc2d {
        width: 4,
        height: 4,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: vec![[0, 0, 0, 0]],
        layers: vec![AseLayer2d {
            index: 0,
            name: "layer0".to_owned(),
            visible: true,
            is_group: false,
            blend_mode: AseBlendMode::Normal,
            opacity: 255,
        }],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![AseCel2d {
                layer_index: 0,
                x: 0,
                y: 0,
                opacity: 255,
                z_index: 0,
                width: 4,
                height: 4,
                rgba8: Vec::new(),
            }],
        }],
        tags: Vec::new(),
        slices: Vec::new(),
    };
    let frame = doc
        .composite_frame(0)
        .expect("frame index 0 exists and must skip malformed short cel safely");
    assert_eq!(frame.len(), 4 * 4 * 4);
    assert!(frame.iter().all(|&b| b == 0));
}

#[test]
fn parse_aseprite_caps_cumulative_decoded_cel_bytes_across_linked_frames() {
    // 1st frame: 1024x1024 compressed RGBA cel (4 MiB uncompressed -> ~4 KiB zlib).
    // Frames 1..20: 20 linked-cel chunks referencing frame 0 (total 21 * 4 MiB = 84 MiB > 64 MiB cap).
    let base_doc = AsepriteDoc2d {
        width: 1024,
        height: 1024,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: vec![[0, 0, 0, 0]],
        layers: vec![AseLayer2d {
            index: 0,
            name: "bg".to_owned(),
            visible: true,
            is_group: false,
            blend_mode: AseBlendMode::Normal,
            opacity: 255,
        }],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![AseCel2d {
                layer_index: 0,
                x: 0,
                y: 0,
                opacity: 255,
                z_index: 0,
                width: 1024,
                height: 1024,
                rgba8: vec![0u8; 1024 * 1024 * 4],
            }],
        }],
        tags: Vec::new(),
        slices: Vec::new(),
    };
    let mut bytes = encode_aseprite(&base_doc, true);
    // Append 20 tiny linked-cel frames (16-byte frame header + 24-byte linked cel chunk = 40 bytes each).
    for _ in 0..20 {
        let mut frame = Vec::with_capacity(40);
        frame.extend_from_slice(&40u32.to_le_bytes()); // frame_bytes
        frame.extend_from_slice(&0xF1FAu16.to_le_bytes()); // magic
        frame.extend_from_slice(&1u16.to_le_bytes()); // old_chunks
        frame.extend_from_slice(&100u16.to_le_bytes()); // duration_ms
        frame.extend_from_slice(&[0u8; 2]); // reserved
        frame.extend_from_slice(&1u32.to_le_bytes()); // new_chunks
        // Linked cel chunk (type 0x2005, cel_type = 1, linked_frame = 0): 6 + 18 = 24 bytes
        frame.extend_from_slice(&24u32.to_le_bytes());
        frame.extend_from_slice(&0x2005u16.to_le_bytes());
        frame.extend_from_slice(&0u16.to_le_bytes()); // layer_index
        frame.extend_from_slice(&0i16.to_le_bytes()); // x
        frame.extend_from_slice(&0i16.to_le_bytes()); // y
        frame.push(255); // opacity
        frame.extend_from_slice(&1u16.to_le_bytes()); // cel_type = 1 (Linked)
        frame.extend_from_slice(&0i16.to_le_bytes()); // z_index
        frame.extend_from_slice(&[0u8; 5]); // reserved
        frame.extend_from_slice(&0u16.to_le_bytes()); // linked_frame = 0
        bytes.extend_from_slice(&frame);
    }
    let total_len = u32::try_from(bytes.len()).unwrap();
    bytes[0..4].copy_from_slice(&total_len.to_le_bytes());
    bytes[6..8].copy_from_slice(&21u16.to_le_bytes()); // frames = 21

    assert!(
        matches!(parse_aseprite(&bytes), Err(AseError::TooLarge { .. })),
        "cumulative linked-cel amplification > 64 MiB must return Err(AseError::TooLarge)"
    );
}

#[test]
fn lighting_2d_and_two_bone_ik_2d_handle_nan_inputs_without_panicking() {
    let seg = ShadowSegment2d::new([50.0, -10.0], [50.0, 10.0]);
    let occ = segment_penumbra_occlusion_2d([0.0, 0.0], f32::NAN, [100.0, 0.0], seg);
    assert!(occ.is_finite());

    let att = spot_cone_attenuation_2d([0.0, 0.0], [10.0, 0.0], 0.0, 0.2, f32::NAN);
    assert!(att.is_finite());

    let settings = Lighting2dSettings {
        ambient_rgb: [0.2, 0.2, 0.2],
        lights: vec![PointLight2d {
            spot_outer_half_angle_rad: f32::NAN,
            spot_inner_half_angle_rad: 0.2,
            ..PointLight2d::default()
        }],
        occluders: Vec::new(),
    };
    let block = pack_raw_lights(&settings, [320, 180]);
    assert!(block.lights[0].spot_dir_cos[2].is_finite());

    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "root".into(),
                parent: None,
                rest_local: BoneTransform2d::default(),
                length_px: 20.0,
            },
            Bone2d {
                name: "mid".into(),
                parent: Some(0),
                rest_local: BoneTransform2d {
                    pos_px: [f32::NAN, 0.0],
                    ..BoneTransform2d::default()
                },
                length_px: 20.0,
            },
            Bone2d {
                name: "end".into(),
                parent: Some(1),
                rest_local: BoneTransform2d {
                    pos_px: [20.0, 0.0],
                    ..BoneTransform2d::default()
                },
                length_px: 10.0,
            },
        ],
        attachments: Vec::new(),
    };
    let mut poses = rig.rest_pose();
    let res = solve_two_bone_ik_2d(
        &rig,
        [0.0, 0.0],
        false,
        &mut poses,
        TwoBoneIk2d {
            root_bone: 0,
            mid_bone: 1,
            end_bone: 2,
            target_world_px: [30.0, 10.0],
            bend_clockwise: true,
            weight: 1.0,
        },
    );
    assert!(!res.solved);
}

#[test]
fn parallax_and_hex_tilemap_picking_handle_extreme_and_non_finite_coords_without_overflow_panic() {
    let cam = Camera2d::default();
    let layer = ParallaxLayer2d {
        texture: TextureSlotHandle::invalid(),
        tile_size_px: [16.0, 16.0],
        scroll_factor: [0.5, 0.5],
        offset_px: [-1.0e11, 1.0e11],
        repeat_x: true,
        repeat_y: true,
        tint: [1.0; 4],
        layer: Layer2d::GROUND,
        sort_y: 0.0,
    };
    let mut sprites = Vec::new();
    let _ = layer.emit_sprites(&cam, 1, &mut sprites);

    let chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [24.0, 16.0],
        8,
        8,
        4,
        4,
        TextureSlotHandle::invalid(),
    );
    for proj in [
        TileProjection2d::Orthogonal,
        TileProjection2d::IsometricDiamond,
        TileProjection2d::HexPointyTop,
        TileProjection2d::HexFlatTop,
    ] {
        assert!(chunk.world_to_cell([1.0e20, -1.0e20], proj).is_none());
        assert!(
            chunk
                .world_to_cell([f32::INFINITY, f32::NEG_INFINITY], proj)
                .is_none()
        );
        assert!(chunk.world_to_cell([f32::NAN, 0.0], proj).is_none());
    }
}

#[test]
fn mesh_cage_2d_and_fog_of_war_grid_2d_deserialize_enforce_caps_and_lengths() {
    assert!(
        serde_json::from_str::<MeshCage2d>(
            r#"{"cols":4294967295,"rows":1,"bounds_min_px":[0.0,0.0],"bounds_size_px":[10.0,10.0],"offsets_px":[]}"#
        )
        .is_err(),
        "MeshCage2d exceeding MAX_MESH_CAGE_CELLS_2D or mismatched offsets must fail deserialization"
    );
    assert!(
        serde_json::from_str::<FogOfWarGrid2d>(
            r#"{"width":1024,"height":1024,"origin_world":[0.0,0.0],"cell_size_px":1.0,"cells":[]}"#
        )
        .is_err(),
        "FogOfWarGrid2d exceeding MAX_FOW_GRID_DIM or mismatched cells must fail deserialization"
    );
}

fn build_sfnt(tables: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let num_tables = u16::try_from(tables.len()).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());

    let dir_end = 12 + tables.len() * 16;
    let mut offset = dir_end;
    let mut offsets = Vec::with_capacity(tables.len());
    for (_, data) in tables {
        offsets.push((offset, data.len()));
        offset += (data.len() + 3) & !3;
    }
    for (i, (tag, _)) in tables.iter().enumerate() {
        let (off, len) = offsets[i];
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&u32::try_from(off).unwrap().to_be_bytes());
        out.extend_from_slice(&u32::try_from(len).unwrap().to_be_bytes());
    }
    for (_, data) in tables {
        out.extend_from_slice(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }
    out
}

#[test]
fn parse_ttf_caps_format12_cmap_entries_and_composite_dag_contours() {
    // 1. Format-12 cmap with 3 groups of 30,000 codepoints (= 90,000 > 65,536 cap).
    let mut head = vec![0u8; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[50..52].copy_from_slice(&1u16.to_be_bytes()); // indexToLocFormat = 1 (32-bit loca)

    let mut maxp = vec![0u8; 6];
    maxp[4..6].copy_from_slice(&65_000u16.to_be_bytes()); // numGlyphs = 65000

    let mut hhea = vec![0u8; 36];
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&1u16.to_be_bytes()); // numOfLongHorMetrics = 1

    let hmtx = vec![0u8; 4 + 64_999 * 2];
    let loca = vec![0u8; 65_001 * 4];
    let glyf = vec![0u8; 4];

    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables = 1
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID
    cmap.extend_from_slice(&10u16.to_be_bytes()); // encodingID
    cmap.extend_from_slice(&12u32.to_be_bytes()); // subtable offset = 12
    // Format 12 subtable header (16 bytes) + 3 groups (36 bytes) = 52 bytes
    cmap.extend_from_slice(&12u16.to_be_bytes()); // format = 12
    cmap.extend_from_slice(&0u16.to_be_bytes()); // reserved
    cmap.extend_from_slice(&52u32.to_be_bytes()); // length
    cmap.extend_from_slice(&0u32.to_be_bytes()); // language
    cmap.extend_from_slice(&3u32.to_be_bytes()); // numGroups = 3
    for g in 0..3u32 {
        let start_c = 0x10000 + g * 40_000;
        let end_c = start_c + 29_999;
        cmap.extend_from_slice(&start_c.to_be_bytes());
        cmap.extend_from_slice(&end_c.to_be_bytes());
        cmap.extend_from_slice(&1u32.to_be_bytes()); // startGlyphID = 1 (all < 65000 via wrapping/clamping? wait: 1..30000 < 65000!)
    }

    let ttf_cmap_bomb = build_sfnt(&[
        (*b"head", head.clone()),
        (*b"maxp", maxp),
        (*b"hhea", hhea.clone()),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"glyf", glyf),
        (*b"cmap", cmap),
    ]);
    assert!(
        matches!(
            parse_ttf(&ttf_cmap_bomb),
            Err(TtfError::SizeLimitExceeded { .. })
        ),
        "Format-12 cmap mapping > 65,536 codepoints must fail with SizeLimitExceeded"
    );

    // 2. Composite glyph 5-level binary DAG (`0 -> [1,1] -> [2,2] -> [3,3] -> [4,4] -> [5,5]`,
    //    where leaf glyph 5 has 10 contours -> 32 * 10 = 320 contours > MAX_TTF_CONTOURS = 256).
    let mut maxp_dag = vec![0u8; 6];
    maxp_dag[4..6].copy_from_slice(&6u16.to_be_bytes());
    let hmtx_dag = vec![0u8; 4 + 5 * 2];

    let mut glyf_dag = Vec::new();
    let mut loca_dag = Vec::new();
    for gid in 0..5u16 {
        loca_dag.extend_from_slice(&u32::try_from(glyf_dag.len()).unwrap().to_be_bytes());
        glyf_dag.extend_from_slice(&(-1i16).to_be_bytes()); // numberOfContours = -1 (composite)
        glyf_dag.extend_from_slice(&[0u8; 8]); // bbox
        // Component 1 referencing gid + 1 with MORE_COMPONENTS (0x0020) | ARGS_ARE_XY_VALUES (0x0002)
        glyf_dag.extend_from_slice(&0x0022u16.to_be_bytes());
        glyf_dag.extend_from_slice(&(gid + 1).to_be_bytes());
        glyf_dag.extend_from_slice(&[0u8, 0u8]);
        // Component 2 referencing gid + 1 without MORE_COMPONENTS (0x0002)
        glyf_dag.extend_from_slice(&0x0002u16.to_be_bytes());
        glyf_dag.extend_from_slice(&(gid + 1).to_be_bytes());
        glyf_dag.extend_from_slice(&[10u8, 0u8]);
        while !glyf_dag.len().is_multiple_of(4) {
            glyf_dag.push(0);
        }
    }
    // Leaf glyph 5: 10 simple triangle contours (30 points total).
    loca_dag.extend_from_slice(&u32::try_from(glyf_dag.len()).unwrap().to_be_bytes());
    glyf_dag.extend_from_slice(&10i16.to_be_bytes()); // 10 contours
    glyf_dag.extend_from_slice(&[0u8; 8]); // bbox
    for c in 0..10u16 {
        glyf_dag.extend_from_slice(&(c * 3 + 2).to_be_bytes()); // endPtsOfContours
    }
    glyf_dag.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
    glyf_dag.extend_from_slice(&[0x01u8; 30]); // on-curve, 16-bit x & y deltas
    for i in 0..30i16 {
        let dx: i16 = if i % 3 == 1 { 20 } else { -10 };
        glyf_dag.extend_from_slice(&dx.to_be_bytes());
    }
    for i in 0..30i16 {
        let dy: i16 = if i % 3 == 2 { 20 } else { -10 };
        glyf_dag.extend_from_slice(&dy.to_be_bytes());
    }
    while !glyf_dag.len().is_multiple_of(4) {
        glyf_dag.push(0);
    }
    loca_dag.extend_from_slice(&u32::try_from(glyf_dag.len()).unwrap().to_be_bytes());

    let mut cmap_min = Vec::new();
    cmap_min.extend_from_slice(&0u16.to_be_bytes());
    cmap_min.extend_from_slice(&1u16.to_be_bytes());
    cmap_min.extend_from_slice(&3u16.to_be_bytes());
    cmap_min.extend_from_slice(&10u16.to_be_bytes());
    cmap_min.extend_from_slice(&12u32.to_be_bytes());
    cmap_min.extend_from_slice(&12u16.to_be_bytes());
    cmap_min.extend_from_slice(&0u16.to_be_bytes());
    cmap_min.extend_from_slice(&28u32.to_be_bytes());
    cmap_min.extend_from_slice(&0u32.to_be_bytes());
    cmap_min.extend_from_slice(&1u32.to_be_bytes());
    cmap_min.extend_from_slice(&65u32.to_be_bytes());
    cmap_min.extend_from_slice(&65u32.to_be_bytes());
    cmap_min.extend_from_slice(&0u32.to_be_bytes());

    let ttf_dag = build_sfnt(&[
        (*b"head", head),
        (*b"maxp", maxp_dag),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx_dag),
        (*b"loca", loca_dag),
        (*b"glyf", glyf_dag),
        (*b"cmap", cmap_min),
    ]);
    let font = parse_ttf(&ttf_dag).expect("6-glyph DAG font header parses");
    assert!(
        matches!(
            font.glyph_outline(0),
            Err(TtfError::SizeLimitExceeded { .. })
        ),
        "composite glyph DAG expanding > MAX_TTF_CONTOURS (256) must fail with SizeLimitExceeded"
    );
}

#[test]
fn sdf_mask_baker_and_encode_psd_reject_oversized_or_short_inputs_cleanly() {
    assert!(
        bake_sdf_from_alpha_mask(4096, 4096, &[], 4.0).is_empty(),
        "short/oversized alpha mask must return empty Vec without multi-MiB/GiB zero allocation"
    );

    let bad_psd = PsdDocument2d {
        width: 8,
        height: 8,
        layers: vec![PsdLayer2d {
            name: "oversized_empty".to_owned(),
            left: 0,
            top: 0,
            width: 5000,
            height: 5000,
            opacity: 255,
            visible: true,
            blend_mode: PsdBlendMode::Normal,
            rgba8: Vec::new(),
        }],
    };
    let encoded = encode_psd(&bad_psd, PsdCompression::PackBitsRle);
    let reparsed = parse_psd(&encoded).expect("clamped/sanitized PSD encode must remain parseable");
    assert!(reparsed.layers[0].width <= 4096 && reparsed.layers[0].height <= 4096);

    let sheet = SpriteSheet2d::from_grid(TextureSlotHandle::invalid(), [64, 64], 5000, 5000);
    assert!(sheet.frames.len() <= 1024 * 1024);

    let capped_chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [16.0, 16.0],
        5000,
        5000,
        4,
        4,
        TextureSlotHandle::invalid(),
    );
    assert!(capped_chunk.cols <= 1024 && capped_chunk.rows <= 1024);
}

#[test]
fn particle_pool_2d_deserialize_repairs_zero_rng_caps_max_particles_and_guards_nan_step() {
    use engine_gpu_2d::{ParticleEmitterConfig2d, ParticlePool2d};

    // Craft JSON bypassing ParticlePool2d::new with rng_state=0 and max_particles=u32::MAX.
    let mut seed_pool = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            spawn_jitter_px: [10.0, 10.0],
            vel_jitter_px_per_tick: [5.0, 5.0],
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    let mut val: serde_json::Value = serde_json::to_value(&seed_pool).unwrap();
    val["rng_state"] = serde_json::json!(0u64);
    val["max_particles"] = serde_json::json!(u32::MAX);
    let mut restored: ParticlePool2d =
        serde_json::from_value(val).expect("sanitized ParticlePool2d deserializes");

    assert!(
        restored.max_particles <= 4096,
        "deserialized max_particles must be capped to <= 4096, got {}",
        restored.max_particles
    );
    restored.spawn(4);
    let d1 = restored.state_digest_u64();
    restored.spawn(4);
    let d2 = restored.state_digest_u64();
    // Verify Xorshift64* did not lock at zero (jittered particles must not all share identical zero offset).
    seed_pool.config.drag_per_tick = f32::NAN;
    seed_pool.config.gravity_px_per_tick2 = [f32::NAN, f32::INFINITY];
    seed_pool.config.spin_rad_per_tick = f32::NAN;
    seed_pool.spawn(4);
    seed_pool.step_tick();
    let mut sprites = Vec::new();
    seed_pool.emit_sprites(TextureSlotHandle::invalid(), 1, &mut sprites);
    assert_ne!(d1, d2);
    assert!(
        sprites.iter().all(|s| {
            s.pos_px[0].is_finite() && s.pos_px[1].is_finite() && s.rotation_rad.is_finite()
        }),
        "NaN/Inf emitter fields must never poison ParticlePool2d positions or rotations to NaN"
    );
}

#[test]
fn color_lut_2d_sample_cpu_handles_non_finite_rgb_without_nan() {
    use engine_gpu_2d::ColorLut2d;

    let lut = ColorLut2d::identity();
    let out = lut.sample_cpu([f32::NAN, 0.5, f32::INFINITY]);
    assert!(
        out[0].is_finite() && out[1].is_finite() && out[2].is_finite(),
        "ColorLut2d::sample_cpu must return finite RGB on non-finite input, got {out:?}"
    );
}

#[test]
fn normal_map_2d_generators_cap_dimensions_without_capacity_overflow_panic() {
    use engine_gpu_2d::{generate_beveled_tile_normal_map_2d, generate_hemisphere_normal_map_2d};

    let hemi = generate_hemisphere_normal_map_2d(u32::MAX);
    assert!(!hemi.is_empty() && hemi.len() <= 1024 * 1024 * 4);
    let bevel = generate_beveled_tile_normal_map_2d(u32::MAX, u32::MAX, 4);
    assert!(!bevel.is_empty() && bevel.len() <= 1024 * 1024 * 4);
}

#[test]
fn pick_sprites_shapes_and_fog_of_war_2d_reject_nan_coordinates_without_false_hits() {
    use engine_gpu_2d::{
        FogOfWarGrid2d, Sprite2d, VectorShape2d,
        shapes::{pick_shapes_2d, pick_sprites_2d},
    };

    let sp = Sprite2d::new(TextureSlotHandle::invalid(), [0.0, 0.0], [32.0, 32.0]);
    assert!(
        pick_sprites_2d([f32::NAN, 10.0], &[sp]).is_empty(),
        "NaN query point must never hit Sprite2d"
    );
    let mut bad_sp = sp;
    bad_sp.pos_px = [f32::NAN, 0.0];
    assert!(
        pick_sprites_2d([10.0, 10.0], &[bad_sp]).is_empty(),
        "Sprite2d with NaN position must never report a hit"
    );

    let sh = VectorShape2d::circle([16.0, 16.0], 12.0, [1.0; 4]);
    assert!(
        pick_shapes_2d([f32::NAN, 16.0], &[sh]).is_empty(),
        "NaN query point must never hit VectorShape2d"
    );

    let mut fog = FogOfWarGrid2d::new(8, 8, [0.0, 0.0], 16.0);
    fog.reveal_circle([8.0, 8.0], 24.0);
    assert!(fog.is_explored_world([8.0, 8.0]));
    assert!(
        !fog.is_explored_world([f32::NAN, f32::NAN]),
        "NaN world query must never alias cell (0, 0) in FogOfWarGrid2d::is_explored_world"
    );
}

#[test]
fn fog_of_war_grid_2d_and_mesh_cage_2d_constructors_preserve_serde_finiteness_invariants() {
    let fog = FogOfWarGrid2d::new(4, 4, [f32::NAN, f32::INFINITY], f32::INFINITY);
    let fog_json = serde_json::to_string(&fog).unwrap();
    let fog_rt: FogOfWarGrid2d =
        serde_json::from_str(&fog_json).expect("FogOfWarGrid2d::new must satisfy serde invariants");
    assert_eq!(fog_rt.dimensions(), [4, 4]);

    let mut cage = MeshCage2d::new(2, 2, [f32::NAN, 0.0], [f32::INFINITY, f32::NAN]);
    cage.set_offset(1, 1, [f32::NAN, f32::INFINITY]);
    let cage_json = serde_json::to_string(&cage).unwrap();
    let cage_rt: MeshCage2d =
        serde_json::from_str(&cage_json).expect("MeshCage2d must satisfy serde invariants");
    assert!(cage_rt.offset(1, 1)[0].is_finite() && cage_rt.offset(1, 1)[1].is_finite());
}

#[test]
fn camera_rig_2d_and_distortion_2d_guard_nan_and_inf_times_zero_poisoning() {
    use engine_gpu_2d::{Camera2dRig, Distortion2d, DistortionShape2d};

    let mut rig = Camera2dRig {
        center: [100.0, 50.0],
        viewport_px: [160, 90],
        follow_stiffness: f32::INFINITY,
        trauma: 0.8,
        trauma_decay_per_sec: f32::INFINITY,
        ..Camera2dRig::default()
    };
    rig.step_follow([120.0, 60.0], 0.0);
    assert!(
        rig.center[0].is_finite() && rig.center[1].is_finite() && rig.trauma.is_finite(),
        "Inf stiffness/decay at dt=0 must not poison Camera2dRig to NaN: center={:?} trauma={}",
        rig.center,
        rig.trauma
    );
    let shake = rig.shake_offset_px();
    assert!(shake[0].is_finite() && shake[1].is_finite());

    let lens = Distortion2d {
        shape: DistortionShape2d::ShockwaveRing,
        ring_radius: f32::NAN,
        ring_thickness: f32::NAN,
        ..Distortion2d::shockwave_ring([80.0, 45.0], 24.0, 0.5, 4.0)
    };
    let m_nan = lens.evaluate_mask_local([f32::NAN, 0.0]);
    let m_center = lens.evaluate_mask_local([0.0, 0.0]);
    assert_eq!(m_nan, 0.0);
    assert!(m_center.is_finite() && (0.0..=1.0).contains(&m_center));
}

#[test]
fn encode_psd_clamps_flattened_tail_to_header_dimensions() {
    // 5000x5000 clamps header to 4096x4096; flattened image tail must also use clamped 4096x4096
    // so encode_psd -> parse_psd roundtrips below MAX_PSD_BYTES (64 MiB) and never overflows capacity.
    let doc = PsdDocument2d {
        width: 5000,
        height: 5000,
        layers: Vec::new(),
    };
    let bytes = encode_psd(&doc, PsdCompression::PackBitsRle);
    let reparsed = parse_psd(&bytes).expect("clamped 5000x5000 encode_psd must stay <= 64 MiB");
    assert_eq!((reparsed.width, reparsed.height), (4096, 4096));
}

#[test]
fn tilemap_emit_visible_sprites_handles_zero_tileset_cols_or_rows_without_div_zero_panic() {
    use engine_gpu_2d::Camera2d;

    let mut chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [16.0, 16.0],
        2,
        2,
        2,
        2,
        TextureSlotHandle::invalid(),
    );
    chunk.set_tile(0, 0, 1);
    chunk.tileset_cols = 0;
    chunk.tileset_rows = 0;
    let mut sprites = Vec::new();
    let count = chunk.emit_visible_sprites(&Camera2d::default(), &mut sprites);
    assert_eq!(count, 1);
    assert!(sprites[0].uv_rect.iter().all(|v| v.is_finite()));
}

#[test]
fn palette_2d_bake_rgba8_enforces_dimension_cap_and_validates_indices_len() {
    use engine_gpu_2d::{IndexedImage2d, Palette2d};

    let pal = Palette2d {
        entries: vec![[10, 20, 30, 255]],
    };
    // Oversized dimensions (> 4096) and short index buffers must return empty Vec cleanly.
    assert!(
        pal.bake_rgba8(&IndexedImage2d {
            width: u32::MAX,
            height: 1_073_741_824,
            indices: Vec::new(),
        })
        .is_empty()
    );
    assert!(
        pal.bake_rgba8(&IndexedImage2d {
            width: 8,
            height: 8,
            indices: vec![0; 4],
        })
        .is_empty()
    );
    assert_eq!(
        pal.bake_rgba8(&IndexedImage2d {
            width: 2,
            height: 2,
            indices: vec![0; 4],
        })
        .len(),
        16
    );
}

#[test]
fn encode_minimal_ttf_with_kerning_caps_bmp_segments_without_u16_overflow() {
    use engine_gpu_2d::ttf_msdf::{TtfGlyphInput2d, encode_minimal_ttf_with_kerning};

    let glyphs: Vec<TtfGlyphInput2d> = (0x0020u32..0x2030u32) // > 8,190 BMP characters
        .filter_map(char::from_u32)
        .map(|ch| TtfGlyphInput2d {
            ch,
            advance_width: 500,
            left_side_bearing: 0,
            contours: Vec::new(),
        })
        .collect();
    let encoded = encode_minimal_ttf_with_kerning(1000, 800, -200, &glyphs, &[]);
    let parsed = parse_ttf(&encoded).expect("capped large BMP TTF must encode & parse cleanly");
    assert_eq!(parsed.units_per_em, 1000);
}

#[test]
fn ttf_glyph_outline_caps_empty_leaf_composite_dag_and_cumulative_points() {
    let mut head = vec![0u8; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // long loca
    let mut hhea = vec![0u8; 36];
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&1u16.to_be_bytes());

    let mut cmap_min = Vec::new();
    cmap_min.extend_from_slice(&0u16.to_be_bytes());
    cmap_min.extend_from_slice(&1u16.to_be_bytes());
    cmap_min.extend_from_slice(&3u16.to_be_bytes());
    cmap_min.extend_from_slice(&10u16.to_be_bytes());
    cmap_min.extend_from_slice(&12u32.to_be_bytes());
    cmap_min.extend_from_slice(&12u16.to_be_bytes());
    cmap_min.extend_from_slice(&0u16.to_be_bytes());
    cmap_min.extend_from_slice(&28u32.to_be_bytes());
    cmap_min.extend_from_slice(&0u32.to_be_bytes());
    cmap_min.extend_from_slice(&1u32.to_be_bytes());
    cmap_min.extend_from_slice(&65u32.to_be_bytes());
    cmap_min.extend_from_slice(&65u32.to_be_bytes());
    cmap_min.extend_from_slice(&0u32.to_be_bytes());

    // 9-glyph empty-leaf composite DAG: glyphs 0..=7 each reference gid+1 6 times (6^8 = 1,679,616
    // component visits > 1024 cap, while leaf glyph 8 has 0 contours so contour count stays 0).
    let mut maxp = vec![0u8; 6];
    maxp[4..6].copy_from_slice(&9u16.to_be_bytes());
    let hmtx = vec![0u8; 4 + 8 * 2];
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for gid in 0..8u16 {
        loca.extend_from_slice(&u32::try_from(glyf.len()).unwrap().to_be_bytes());
        glyf.extend_from_slice(&(-1i16).to_be_bytes());
        glyf.extend_from_slice(&[0u8; 8]);
        for c in 0..6u16 {
            let flags: u16 = if c < 5 { 0x0022 } else { 0x0002 };
            glyf.extend_from_slice(&flags.to_be_bytes());
            glyf.extend_from_slice(&(gid + 1).to_be_bytes());
            glyf.extend_from_slice(&[0u8, 0u8]);
        }
        while !glyf.len().is_multiple_of(4) {
            glyf.push(0);
        }
    }
    // Empty leaf glyph 8 (loca[8] == loca[9])
    let end_off = u32::try_from(glyf.len()).unwrap();
    loca.extend_from_slice(&end_off.to_be_bytes());
    loca.extend_from_slice(&end_off.to_be_bytes());
    if glyf.is_empty() {
        glyf.extend_from_slice(&[0u8; 4]);
    }

    let ttf_empty_dag = build_sfnt(&[
        (*b"head", head),
        (*b"maxp", maxp),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"glyf", glyf),
        (*b"cmap", cmap_min),
    ]);
    let font = parse_ttf(&ttf_empty_dag).unwrap();
    assert!(
        matches!(
            font.glyph_outline(0),
            Err(TtfError::SizeLimitExceeded { .. })
        ),
        "empty-leaf composite DAG exceeding component visit cap must return SizeLimitExceeded"
    );
}

#[test]
fn sprite_sheet_2d_frame_uv_handles_zero_and_large_tex_sizes_without_nan() {
    let sheet_zero = SpriteSheet2d::from_grid(TextureSlotHandle::invalid(), [0, 0], 1, 1);
    let uv0 = sheet_zero.frame_uv(0);
    assert!(
        uv0.iter().all(|v| v.is_finite()),
        "zero tex_size_px must produce finite UVs, got {uv0:?}"
    );

    let sheet_large =
        SpriteSheet2d::from_grid(TextureSlotHandle::invalid(), [131_072, 65_536], 2, 1);
    let uv1 = sheet_large.frame_uv(1);
    assert!(
        (uv1[0] - 0.5).abs() < 1e-5 && (uv1[2] - 1.0).abs() < 1e-5,
        "large u32 tex_size_px must not wrap/collapse through u16::try_from: got {uv1:?}"
    );
}

#[test]
fn skinned_mesh_2d_deform_guards_non_finite_and_overflowing_bone_weights() {
    use engine_gpu_2d::{Bone2d, BoneTransform2d, Layer2d, Rig2d, SkinnedMesh2d};

    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "root".to_owned(),
            parent: None,
            length_px: 16.0,
            rest_local: BoneTransform2d::default(),
        }],
        attachments: Vec::new(),
    };
    let mut mesh = SkinnedMesh2d::from_grid(
        "cape",
        1,
        1,
        [16.0, 16.0],
        [-8.0, -8.0],
        [0.0, 0.0, 1.0, 1.0],
        None,
        Layer2d::ACTORS,
    );
    mesh.auto_bind_to_rig(&rig, &[0], 16.0);
    mesh.vertices[0].bone_weights = [f32::INFINITY, 0.0, 0.0, 0.0];
    mesh.vertices[1].bone_weights = [f32::NAN, 1.0, 0.0, 0.0];
    mesh.vertices[2].bone_weights = [1.0e38, 1.0e38, 1.0e38, 1.0e38];

    let out = mesh.deform(&rig, &rig.rest_pose(), [10.0, 20.0], false, None, 0.0);
    assert!(
        out.vertices
            .iter()
            .all(|v| v.pos_px[0].is_finite() && v.pos_px[1].is_finite()),
        "non-finite or huge bone weights must never emit NaN Mesh2d vertices: {:?}",
        out.vertices
    );
}

#[test]
fn rig_2d_lerp_angle_and_ik_solvers_never_emit_nan_on_extreme_or_non_finite_angles() {
    use engine_gpu_2d::{
        Bone2d, BoneTransform2d, FabrikIk2d, Rig2d, TwoBoneIk2d, lerp_angle_rad,
        solve_fabrik_ik_2d, solve_two_bone_ik_2d,
    };

    assert_eq!(lerp_angle_rad(0.5, f32::INFINITY, 0.0), 0.5);
    assert!(lerp_angle_rad(f32::NAN, 1.0, 0.5).is_finite());

    let extreme_rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "b0".to_owned(),
                parent: None,
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [-2.0e38, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "b1".to_owned(),
                parent: Some(0),
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [2.0e38, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "b2".to_owned(),
                parent: Some(1),
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [2.0e38, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };
    let mut poses = extreme_rig.rest_pose();
    let _ = solve_two_bone_ik_2d(
        &extreme_rig,
        [0.0, 0.0],
        false,
        &mut poses,
        TwoBoneIk2d {
            root_bone: 0,
            mid_bone: 1,
            end_bone: 2,
            target_world_px: [100.0, 0.0],
            bend_clockwise: true,
            weight: 1.0,
        },
    );
    assert!(
        poses.iter().all(|p| p.rotation_rad.is_finite()),
        "solve_two_bone_ik_2d must never write NaN into local_poses: {poses:?}"
    );

    let mut f_poses = extreme_rig.rest_pose();
    let _ = solve_fabrik_ik_2d(
        &extreme_rig,
        [0.0, 0.0],
        false,
        &mut f_poses,
        &FabrikIk2d {
            chain_bones: vec![0, 1, 2],
            target_world_px: [100.0, 0.0],
            ..FabrikIk2d::default()
        },
    );
    assert!(
        f_poses.iter().all(|p| p.rotation_rad.is_finite()),
        "solve_fabrik_ik_2d must never write NaN into local_poses: {f_poses:?}"
    );
}

#[test]
fn water_2d_and_weather_2d_sanitize_non_finite_uniforms_and_canonicalize_signed_zero_digests() {
    use engine_gpu_2d::{Water2dRegion, Weather2dSettings};

    let bad_water = Water2dRegion {
        time_sec: f32::INFINITY,
        wave_speed: 0.0,
        reflection_strength: f32::NAN,
        shimmer_strength: f32::NAN,
        ..Water2dRegion::new([0.0, 50.0], [160.0, 40.0], 0.0)
    };
    let gpu_w = bad_water.to_gpu();
    assert!(
        gpu_w.wave_params.iter().all(|v| v.is_finite())
            && gpu_w.deep_refl.iter().all(|v| v.is_finite())
            && gpu_w.fx_params.iter().all(|v| v.is_finite()),
        "Water2dRegion::to_gpu must never emit NaN lanes: {gpu_w:?}"
    );
    let w_pos0 = Water2dRegion::new([0.0, 50.0], [160.0, 40.0], 0.0);
    let w_neg0 = Water2dRegion::new([-0.0, 50.0], [160.0, 40.0], -0.0);
    assert_eq!(w_pos0.state_digest_u64(), w_neg0.state_digest_u64());

    let bad_weather = Weather2dSettings {
        time_secs: -0.0,
        wind_px_per_sec: f32::NAN,
        rain_intensity: f32::NAN,
        shaft_angle_rad: f32::NAN,
        rain_cell_px: f32::NAN,
        ..Weather2dSettings::rain_storm(0.0)
    };
    let u = bad_weather.to_uniform();
    assert!(
        u.time_wind_rain_snow.iter().all(|v| v.is_finite())
            && u.shaft_params.iter().all(|v| v.is_finite())
            && u.fog_scales.iter().all(|v| v.is_finite()),
        "Weather2dSettings::to_uniform must never emit NaN lanes: {u:?}"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn repro_s26_bug1_render_with_oblique_rejects_stale_recycled_texture_slot_generations() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Camera2d, ObliqueGeometry2d, ObliqueMesh2d, ObliqueSprite2d, ObliqueVertex2d, Renderer2d,
        Renderer2dConfig, Sprite2d,
    };

    if !std::env::var("ENGINE_GPU_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return;
    }

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 16,
            height: 16,
            clear_rgba8: [0, 0, 0, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let cam = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [16, 16],
        snap_to_texels: true,
    };

    let red = [240u8, 20, 20, 255].repeat(16);
    let green = [20u8, 240, 40, 255].repeat(16);
    let slot_old = renderer
        .register_rgba8_texture(&mut gpu, "old_red", 4, 4, &red)
        .unwrap();
    renderer
        .unregister_rgba8_texture(&mut gpu, slot_old)
        .unwrap();
    // Advance TextureTable retirement frames so slot_old.index() is recycled with a new generation.
    for _ in 0..3 {
        let _ = renderer.render(&mut gpu, &cam, &[], None).unwrap();
    }
    let slot_new = renderer
        .register_rgba8_texture(&mut gpu, "new_green", 4, 4, &green)
        .unwrap();
    assert_eq!(
        slot_old.index(),
        slot_new.index(),
        "recycled slot must reuse index with incremented generation"
    );
    assert_ne!(slot_old.generation(), slot_new.generation());

    let geom = std::sync::Arc::new(
        ObliqueGeometry2d::new(
            vec![
                ObliqueVertex2d::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                ObliqueVertex2d::new([8.0, 0.0, 0.0], [1.0, 0.0]),
                ObliqueVertex2d::new([8.0, 16.0, 0.0], [1.0, 1.0]),
                ObliqueVertex2d::new([0.0, 16.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
        .unwrap(),
    );
    // Left half [0..8]: ObliqueMesh2d with STALE slot_old; Right half [8..16]: ObliqueSprite2d with STALE slot_old.
    let stale_mesh = ObliqueMesh2d::new(geom, Some(slot_old));
    let stale_sprite = ObliqueSprite2d::new(Sprite2d::new(slot_old, [8.0, 0.0], [8.0, 16.0]));

    let (tex, _) = renderer
        .render_with_oblique(&mut gpu, &cam, &[stale_mesh], &[stale_sprite])
        .unwrap();
    let rgba = gpu.readback_rgba8(tex).unwrap();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 16 + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    assert_ne!(
        px(2, 2),
        [20, 240, 40, 255],
        "ObliqueMesh2d with stale unregistered TextureSlotHandle must render error checker, never recycled slot_new green!"
    );
    assert_ne!(
        px(10, 2),
        [20, 240, 40, 255],
        "ObliqueSprite2d with stale unregistered TextureSlotHandle must render error checker, never recycled slot_new green!"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn repro_s26_bug3_mosaic_screen_transition_cpu_matches_wgsl_round_ties_even_and_clamps_color() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Camera2d, RenderLayer2d, Renderer2d, Renderer2dConfig, ScreenTransition2d, Sprite2d,
        TransitionDirection2d, TransitionKind2d, screen_transition_cpu_2d,
    };

    if !std::env::var("ENGINE_GPU_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return;
    }

    const W: u32 = 12;
    const H: u32 = 12;
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [0, 0, 0, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let mut world_rgba = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            world_rgba[i..i + 4].copy_from_slice(&[
                (x * 20) as u8,
                (y * 20) as u8,
                ((x + y) * 10) as u8,
                255,
            ]);
        }
    }
    let world_slot = renderer
        .register_rgba8_texture(&mut gpu, "mosaic_tie_world", W, H, &world_rgba)
        .unwrap();
    let cam = Camera2d {
        center: [6.0, 6.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let sp = Sprite2d::new(world_slot, [0.0, 0.0], [12.0, 12.0])
        .with_render_layer(RenderLayer2d::GROUND);

    // coverage = 0.25 with block_px = 10 -> strength * block_px = 2.5 exact half-tie!
    // WGSL `round(2.5)` rounds ties-to-even (2.0), whereas `.round()` rounded to 3.0.
    // Also pass out-of-range color `[2.0, -1.0, 0.5, 0.5]` to verify GPU clamps `effect.color.rgb` like CPU.
    let kind = TransitionKind2d::Mosaic { block_px: 10 };
    let mut tr = ScreenTransition2d::new_ms(
        99,
        kind,
        [2.0, -1.0, 0.5, 0.5],
        TransitionDirection2d::Cover,
        1000,
    );
    tr.advance_ns(250_000_000);
    assert_eq!(tr.coverage(), 0.25);

    let (tex, _) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[sp],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&tr),
            1_000_000_000,
            true,
        )
        .unwrap();
    let gpu_px = gpu.readback_rgba8(tex).unwrap();
    let mut cpu_px = world_rgba;
    screen_transition_cpu_2d(&mut cpu_px, W, H, None, kind, tr.coverage(), tr.color_rgba);
    let max_diff = gpu_px
        .iter()
        .zip(cpu_px.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "Mosaic transition at half-tie 2.5 and unclamped RGB must match between GPU WGSL and CPU (max_diff={max_diff})"
    );
}

#[test]
fn repro_s26_bug4_camera2d_and_rig_sanitize_nan_inf_subtexel_frac_and_signed_zero_digest() {
    use engine_gpu_2d::{Camera2d, Camera2dRig};

    // 1. Camera2d::resolve sub_texel_frac must stay strictly in [0, 1) even at 1.0_f32.next_down().
    let edge_cam = Camera2d {
        center: [1.0_f32.next_down(), 1.0],
        viewport_px: [2, 2],
        snap_to_texels: true,
    };
    let resolved = edge_cam.resolve();
    assert!(
        resolved.sub_texel_frac[0] >= 0.0 && resolved.sub_texel_frac[0] < 1.0,
        "Camera2d::resolve sub_texel_frac must remain strictly < 1.0, got {}",
        resolved.sub_texel_frac[0]
    );

    // 2. Non-finite center / zoom must produce finite uniforms & oblique matrices.
    let bad_cam = Camera2d {
        center: [f32::INFINITY, f32::NAN],
        viewport_px: [160, 90],
        snap_to_texels: true,
    };
    assert!(
        bad_cam
            .to_uniform()
            .origin_inv_size
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        bad_cam
            .view_proj_oblique()
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );
    assert!(
        Camera2d::default()
            .to_uniform_zoomed(f32::NAN)
            .origin_inv_size
            .iter()
            .all(|v| v.is_finite())
    );

    // 3. Camera2dRig with NaN zoom + signed-zero state_digest_u64 canonicalization.
    let mut rig = Camera2dRig {
        zoom: f32::NAN,
        ..Camera2dRig::default()
    };
    rig.step_follow([100.0, 50.0], 1.0 / 60.0);
    assert!(
        rig.zoom.is_finite()
            && rig
                .to_uniform()
                .origin_inv_size
                .iter()
                .all(|v| v.is_finite()),
        "Camera2dRig must repair NaN zoom and emit finite Camera2dUniform"
    );
    let rig_pos0 = Camera2dRig {
        center: [0.0, 0.0],
        trauma: 0.0,
        ..Camera2dRig::default()
    };
    let rig_neg0 = Camera2dRig {
        center: [-0.0, -0.0],
        trauma: -0.0,
        ..Camera2dRig::default()
    };
    assert_eq!(rig_pos0.state_digest_u64(), rig_neg0.state_digest_u64());
}

#[test]
fn repro_s27_bug5_postfx2d_and_sprite_fx2d_sanitize_nan_inf_and_signed_zero_digest() {
    use engine_gpu_2d::{PostFx2dSettings, SpriteFx2d};

    // 1. `PostFx2dSettings` with NaN/Inf fields must report `is_identity() == true` when all non-NaN
    //    effects are neutral, `uses_bloom() == false` on non-finite `bloom_intensity`, and emit strictly
    //    finite `GpuPostFx2dUniform` lanes (preserving neutral `1.0` saturation & contrast on NaN!).
    let pfx_nan = PostFx2dSettings {
        bloom_intensity: f32::NAN,
        bloom_threshold: f32::NAN,
        saturation: f32::NAN,
        contrast: f32::NAN,
        temperature: f32::NAN,
        tint: f32::NAN,
        vignette_intensity: f32::NAN,
        vignette_smoothness: f32::NAN,
        screen_flash_rgba: [f32::NAN; 4],
        lut_intensity: f32::NAN,
        scanline_intensity: f32::NAN,
        scanline_count: f32::NAN,
        crt_curvature: f32::NAN,
        affect_ui: false,
    };
    assert!(
        pfx_nan.is_identity(),
        "all-NaN PostFx2dSettings must fall back to neutral identity instead of running a NaN post-FX pass"
    );
    let pfx_inf = PostFx2dSettings {
        bloom_intensity: f32::INFINITY,
        saturation: f32::INFINITY,
        contrast: f32::INFINITY,
        ..pfx_nan
    };
    let u = pfx_inf.to_uniform();
    let lanes: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&u));
    assert!(
        lanes.iter().all(|v| v.is_finite()),
        "PostFx2dSettings::to_uniform must emit strictly finite lanes: {u:?}"
    );
    let u_nan = pfx_nan.to_uniform();
    assert_eq!(u_nan.bloom_sat_contrast_temp[1], 1.0);
    assert_eq!(u_nan.bloom_sat_contrast_temp[2], 1.0);

    // 2. `SpriteFx2d` constructors (`hit_flash`, `outline`, `dissolve`, `grayscale`) must sanitize
    //    non-finite arguments, and `state_digest_u64` must canonicalize `-0.0` vs `+0.0`.
    let flash = SpriteFx2d::hit_flash([f32::INFINITY, f32::NAN, -1.0], f32::NAN);
    assert!(flash.flash_color.iter().all(|v| v.is_finite()) && flash.flash_amount.is_finite());
    assert!(flash.is_identity());

    let outline = SpriteFx2d::outline([1.0, 1.0, 1.0, f32::NAN], f32::INFINITY);
    assert!(
        outline.outline_color.iter().all(|v| v.is_finite()) && outline.outline_width_px.is_finite()
    );

    let dissolve = SpriteFx2d::dissolve(f32::NAN, f32::NAN, [f32::INFINITY; 3], f32::INFINITY);
    assert!(
        dissolve.dissolve_amount.is_finite()
            && dissolve.dissolve_edge_width.is_finite()
            && dissolve.dissolve_scale.is_finite()
            && dissolve.dissolve_edge_color.iter().all(|v| v.is_finite())
    );

    let gray = SpriteFx2d::grayscale(f32::NAN);
    assert!(gray.desaturate.is_finite() && gray.is_identity());

    let fx_pos = SpriteFx2d::default();
    let fx_neg = SpriteFx2d {
        flash_amount: -0.0,
        dissolve_amount: -0.0,
        ..SpriteFx2d::default()
    };
    assert_eq!(
        fx_pos.state_digest_u64(),
        fx_neg.state_digest_u64(),
        "SpriteFx2d::state_digest_u64 must canonicalize -0.0"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn repro_s27_bug6_lazy_renderer2d_subresources_roll_back_allocated_handles_on_partial_init_error() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Camera2d, FogOfWar2dPass, FogOfWar2dSettings, Layer2d, Mesh2d, Renderer2d,
        Renderer2dConfig, compute_visibility_polygon_2d,
    };

    if !std::env::var("ENGINE_GPU_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return;
    }

    // Policy caps single buffers at 400 KB: `Renderer2d::new` with `max_sprites_per_frame = 32`
    // succeeds cleanly (`sdf_text_ring` is ~328 KB), while lazy `Mesh2dResources::new`
    // (`16384 * 32 = 524,288` B VBO) fails mid-init AFTER allocating `white_tex` + `linear_sampler`!
    let policy = NegotiationPolicy {
        max_requested_buffer_bytes: 400_000,
        ..NegotiationPolicy::default()
    };
    let mut gpu = GpuDevice::new_headless_blocking(&policy).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 32,
            height: 32,
            max_sprites_per_frame: 32,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [32, 32],
        snap_to_texels: true,
    };

    let baseline = gpu.resource_stats();

    // 1. Trigger lazy `Mesh2dResources::new` partial-init failure (`524,288 > 400,000`).
    let tri = Mesh2d::solid_polygon(
        &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]],
        [1.0; 4],
        Layer2d::GROUND,
    );
    let err_mesh = renderer.render_scene_2d_complete(
        &mut gpu,
        &cam,
        &[],
        &[],
        &[],
        std::slice::from_ref(&tri),
        &[],
        &[],
        None,
        None,
    );
    assert!(err_mesh.is_err());
    assert_eq!(
        gpu.resource_stats(),
        baseline,
        "Mesh2dResources::new must roll back white_tex + linear_sampler on mid-init buffer error"
    );

    renderer.destroy(&mut gpu).unwrap();

    // 2. Also test `FogOfWar2dResources::new` partial-init failure under a 110 KB buffer cap on a
    //    second device? Even tighter: `FogOfWar2dResources::new` allocates 3 textures + 1 sampler,
    //    then `vtx_buf` (`8192 * 16 = 131,072` B); and `Renderer2d` with `max_requested_texture_dim_2d = 256`
    //    plus an oversized `300x16` `FogOfWarGrid2d` or `300x32` resize exercises texture-cap rollback too!
    let tex_cap_policy = NegotiationPolicy {
        max_requested_texture_dim_2d: 256,
        ..NegotiationPolicy::default()
    };
    let mut gpu2 = GpuDevice::new_headless_blocking(&tex_cap_policy).unwrap();
    assert_eq!(gpu2.capabilities().max_texture_dimension_2d, 256);
    let mut renderer2 = Renderer2d::new(
        &mut gpu2,
        Renderer2dConfig {
            width: 32,
            height: 32,
            max_sprites_per_frame: 32,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let poly = compute_visibility_polygon_2d([16.0, 16.0], 12.0, &[], None, 0.1);
    let fow = FogOfWar2dPass {
        settings: FogOfWar2dSettings::tactical_rpg(),
        polygons: std::slice::from_ref(&poly),
        explored_grid: None,
    };
    renderer2
        .render_scene_2d_with_fog_of_war(
            &mut gpu2,
            &cam,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&fow),
        )
        .unwrap();
    let after_fow = gpu2.resource_stats();
    assert!(renderer2.resize(&mut gpu2, 300, 32).is_err());
    assert_eq!(
        gpu2.resource_stats(),
        after_fow,
        "oversized resize with active FogOfWar2dResources must roll back without leaking textures"
    );

    renderer2.destroy(&mut gpu2).unwrap();
}

#[test]
fn repro_s28_bug2_lighting2d_ray_penumbra_spot_overflow_shadow2d_nan_and_composite_scissor_clip() {
    use engine_gpu_2d::{
        Camera2d, GpuLight2d, GpuLighting2dBlock, ShadowCaster2d, ShadowQuad2d, ShadowSegment2d,
        ShadowSettings2d, ShadowSource2d, Sprite2d, SpriteShadowCaster2d, build_caster_shadow_2d,
        preprocess_lights_cpu, segment_occludes_ray_2d, segment_penumbra_occlusion_2d,
        shadow_mask_cpu_2d, spot_cone_attenuation_2d,
    };

    // 1. Large finite 2D coordinates (`1e20`) previously overflowed `f32` `dx * ey` / `len2`:
    let bisecting = ShadowSegment2d::new([5.0e19, -1.0e20], [5.0e19, 1.0e20]);
    assert!(
        segment_occludes_ray_2d([0.0, 0.0], [1.0e20, 0.0], bisecting),
        "segment_occludes_ray_2d must detect bisecting occluder at 1e20 without f32 cross-product overflow"
    );
    let pen = segment_penumbra_occlusion_2d([0.0, 0.0], 1.0, [1.0e20, 0.0], bisecting);
    assert!(
        (pen - 1.0).abs() < 1e-4,
        "segment_penumbra_occlusion_2d must report full umbra 1.0 at 1e20, got {pen}"
    );
    let spot = spot_cone_attenuation_2d([0.0, 0.0], [1.0e20, 0.0], 0.0, 0.3, 0.6);
    assert!(
        (spot - 1.0).abs() < 1e-4,
        "spot_cone_attenuation_2d directly on +X spotlight axis at 1e20 must return 1.0, got {spot}"
    );

    // 2. `preprocess_lights_cpu` must sanitize `viewport_pad[0..3]`, `spot_dir_cos`, inactive lights,
    //    occluders, and clamp `color * intensity` overflow (`1e25 * 1e25`) to finite `f32`.
    let raw_block = GpuLighting2dBlock {
        ambient_count: [0.1, 0.1, 0.1, 1.0],
        viewport_pad: [f32::NAN, f32::INFINITY, f32::NAN, f32::NAN],
        lights: {
            let mut arr = [GpuLight2d::default(); 16];
            arr[0].pos_inv_r2_intensity = [0.0, 0.0, 10.0, 1.0e25];
            arr[0].color_source_radius = [1.0e25, 1.0, 1.0, 0.0];
            arr[0].spot_dir_cos = [f32::NAN; 4];
            arr[1].spot_dir_cos = [f32::INFINITY; 4];
            arr
        },
        occluders: [[f32::NAN; 4]; 32],
    };
    let clean_block = preprocess_lights_cpu(&raw_block);
    let block_lanes: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&clean_block));
    assert!(
        block_lanes.iter().all(|v| v.is_finite()),
        "preprocess_lights_cpu must emit strictly finite GpuLighting2dBlock lanes"
    );

    // 3. `build_caster_shadow_2d` with NaN `ShadowSettings2d` fields & `shadow_mask_cpu_2d` with NaN `uv_rect`.
    let dummy_slot = TextureSlotHandle::invalid();
    let caster_in = SpriteShadowCaster2d::new(
        Sprite2d::new(dummy_slot, [10.0, 10.0], [16.0, 16.0]),
        [16, 16],
        ShadowCaster2d::default(),
    );
    let nan_settings = ShadowSettings2d {
        shear_x: f32::NAN,
        ..ShadowSettings2d::enabled_default()
    };
    let built = build_caster_shadow_2d(&caster_in, &nan_settings);
    if let Some(sil) = built.silhouette {
        assert!(
            sil.origin_px.iter().all(|v| v.is_finite())
                && sil.width_px.is_finite()
                && sil.height_px.is_finite()
                && sil.shear_dx_px.is_finite(),
            "build_caster_shadow_2d must never emit NaN ShadowQuad2d vertices: {sil:?}"
        );
    }

    let cam = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [16, 16],
        snap_to_texels: true,
    };
    let opaque_tex = [255u8; 4 * 4 * 4];
    let bad_uv_quad = ShadowQuad2d {
        origin_px: [0.0, 0.0],
        width_px: 16.0,
        shear_dx_px: 0.0,
        height_px: 16.0,
        uv_rect: [f32::NAN; 4],
        alpha_cutoff: f32::NAN,
        palette_row: 0,
    };
    let mask = shadow_mask_cpu_2d(
        &cam,
        16,
        16,
        &ShadowSettings2d::enabled_default(),
        &[(
            bad_uv_quad,
            ShadowSource2d::Rgba8 {
                width: 4,
                height: 4,
                rgba8: &opaque_tex,
            },
        )],
    );
    assert!(
        mask.iter().all(|&m| m == 0),
        "shadow_mask_cpu_2d must skip ShadowQuad2d with NaN uv_rect/alpha_cutoff instead of sampling texel (0,0)"
    );

    // 4. `CompositeUpscaler2d::upscale_to_texture` must clip oversized or 0-area `scissor_rect_px` cleanly!
    #[cfg(not(target_family = "wasm"))]
    if std::env::var("ENGINE_GPU_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
        use engine_gpu_2d::{CompositeUpscaler2d, ViewportConfig2d, ViewportLayout2d};

        let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
        let mut upscaler = CompositeUpscaler2d::new(&mut gpu).unwrap();
        let scene_tex = gpu
            .create_texture(&TextureDesc {
                label: "scene_10x10".to_owned(),
                width: 10,
                height: 10,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.write_texture_2d(scene_tex, &[200u8; 10 * 10 * 4])
            .unwrap();
        let dst_tex = gpu
            .create_texture(&TextureDesc {
                label: "dst_16x16".to_owned(),
                width: 16,
                height: 16,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let mut layout_oob = ViewportLayout2d::compute(
            &ViewportConfig2d {
                internal_size_px: [8, 8],
                ..ViewportConfig2d::default()
            },
            [16, 16],
        );
        layout_oob.scissor_rect_px = Some([0, 0, 64, 64]);
        upscaler
            .upscale_to_texture(
                &mut gpu,
                scene_tex,
                dst_tex,
                TextureFormat::Rgba8Unorm,
                &layout_oob,
                [0.0, 0.0],
            )
            .unwrap();
        let mut layout_zero = layout_oob;
        layout_zero.scissor_rect_px = Some([0, 0, 0, 0]);
        upscaler
            .upscale_to_texture(
                &mut gpu,
                scene_tex,
                dst_tex,
                TextureFormat::Rgba8Unorm,
                &layout_zero,
                [0.0, 0.0],
            )
            .unwrap();
        upscaler.destroy(&mut gpu).unwrap();
        gpu.destroy_texture(dst_tex).unwrap();
        gpu.destroy_texture(scene_tex).unwrap();
    }
}

#[test]
fn repro_s28_bug3_visibility2d_nan_containment_weather2d_wrap_and_distortion2d_sanitize() {
    use engine_gpu_2d::{
        Distortion2d, FogOfWar2dSettings, ShadowSegment2d, VisibilityPolygon2d, Weather2dSettings,
        compute_visibility_polygon_2d,
    };

    // 1. `VisibilityPolygon2d::contains_point_world([NaN, 0.0])` previously returned `true`, and
    //    collinear degenerate triangles tested `true` along the entire infinite line!
    let poly = VisibilityPolygon2d::circle([0.0, 0.0], 32.0, 16, 0.15);
    assert!(
        !poly.contains_point_world([f32::NAN, 0.0]),
        "contains_point_world([NaN, 0.0]) must return false"
    );
    let degen = VisibilityPolygon2d {
        origin_world: [0.0, 0.0],
        radius_px: 10.0,
        feather: 0.1,
        perimeter_world: vec![[10.0, 0.0], [10.0, 0.0]],
        closed_ring: false,
    };
    assert!(
        !degen.contains_point_world([-1000.0, 0.0]),
        "degenerate 0-area fan triangle must not report distant collinear points as inside"
    );

    // 2. `compute_visibility_polygon_2d` & `circle` with NaN/Inf inputs and distinct fine feather digests.
    let inf_poly = compute_visibility_polygon_2d(
        [0.0, 0.0],
        f32::INFINITY,
        &[ShadowSegment2d::new([f32::NAN, 0.0], [10.0, 10.0])],
        Some((f32::NAN, 0.5)),
        f32::NAN,
    );
    assert!(
        inf_poly.origin_world.iter().all(|v| v.is_finite())
            && inf_poly.radius_px.is_finite()
            && inf_poly.feather.is_finite()
            && inf_poly
                .perimeter_world
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite()),
        "compute_visibility_polygon_2d must sanitize non-finite radius, cone, feather, and occluders"
    );
    let p_a = VisibilityPolygon2d::circle([0.0, 0.0], 32.0, 16, 0.0200);
    let p_b = VisibilityPolygon2d::circle([0.0, 0.0], 32.0, 16, 0.0201);
    assert_ne!(
        p_a.state_digest_u64(),
        p_b.state_digest_u64(),
        "VisibilityPolygon2d::state_digest_u64 must not collide distinct feather values via *1024 quantization"
    );
    let fow_u = FogOfWar2dSettings {
        unexplored_color: [f32::NAN; 3],
        explored_tint: [f32::NAN; 3],
        explored_brightness: f32::NAN,
        explored_desaturation: f32::NAN,
        ..FogOfWar2dSettings::tactical_rpg()
    }
    .to_uniform(None);
    let fow_lanes: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&fow_u));
    assert!(fow_lanes.iter().all(|v| v.is_finite()));

    // 3. `Weather2dSettings`: `+Inf` `rain_intensity` must align `is_active()` with `to_uniform()`,
    //    `-1e-30` wrapped time must stay `< 3600.0`, and fine `shaft_frequency` changes must not collide in digest!
    let inf_weather = Weather2dSettings {
        enabled: true,
        rain_intensity: f32::INFINITY,
        ..Weather2dSettings::default()
    };
    assert!(
        !inf_weather.is_active(),
        "non-finite rain_intensity sanitized to 0.0 in to_uniform must report is_active() == false"
    );
    let neg_tiny_weather = Weather2dSettings {
        time_secs: -1.0e-30,
        ..Weather2dSettings::rain_storm(0.0)
    };
    let wu = neg_tiny_weather.to_uniform();
    assert!(
        wu.time_wind_rain_snow[0] >= 0.0 && wu.time_wind_rain_snow[0] < 3600.0,
        "wrapped weather time_secs must stay strictly in [0, 3600), got {}",
        wu.time_wind_rain_snow[0]
    );
    let mut w1 = Weather2dSettings::rain_storm(1.0);
    w1.shaft_frequency = 0.0550;
    let mut w2 = w1;
    w2.shaft_frequency = 0.0551;
    assert_ne!(
        w1.state_digest_u64(),
        w2.state_digest_u64(),
        "Weather2dSettings::state_digest_u64 must hash exact uniform f32 bits without *1024 collisions"
    );

    // 4. `Distortion2d::to_gpu` NaN/Inf sanitize & `-0.0` `state_digest_u64` canonicalization.
    let bad_dist = Distortion2d {
        center_px: [f32::NAN, f32::INFINITY],
        half_size_px: [f32::INFINITY, f32::NAN],
        strength_px: f32::NAN,
        chromatic_aberration_px: f32::INFINITY,
        time_secs: f32::INFINITY,
        ring_radius: f32::NAN,
        ring_thickness: f32::NAN,
        frequency: f32::INFINITY,
        speed: f32::NAN,
        rim_tint: [f32::INFINITY, f32::NAN, -1.0],
        rim_strength: f32::NAN,
        ..Distortion2d::default()
    };
    let dist_gpu = bad_dist.to_gpu();
    let dist_lanes: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(&dist_gpu));
    assert!(
        dist_lanes.iter().all(|v| v.is_finite()),
        "Distortion2d::to_gpu must emit strictly finite lanes: {dist_gpu:?}"
    );
    let d_pos = Distortion2d {
        center_px: [0.0, 0.0],
        ..Distortion2d::default()
    };
    let d_neg = Distortion2d {
        center_px: [-0.0, -0.0],
        ..Distortion2d::default()
    };
    assert_eq!(
        d_pos.state_digest_u64(),
        d_neg.state_digest_u64(),
        "Distortion2d::state_digest_u64 must canonicalize -0.0"
    );
}

#[test]
fn repro_s28_bug4_particles2d_complete_digest_rig2d_nan_keyframes_and_tilemap2d_nan_culling() {
    use engine_gpu_2d::{
        Bone2d, BoneChannel2d, BoneTransform2d, Camera2d, Layer2d, ParticleEmitterConfig2d,
        ParticlePool2d, Rig2d, RigClip2d, SpriteAttachment2d, TileProjection2d, TilemapChunk2d,
    };

    let dummy_tex = TextureSlotHandle::invalid();

    // 1. `ParticlePool2d`: distinct `base_vel_px_per_tick` must NOT collide in `state_digest_u64()`,
    //    `-0.0` `origin_px` must canonicalize, and `emit_sprites` must sanitize `Inf` sizes/colors!
    let mut pool_slow = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [0.0, 0.0],
            spawn_jitter_px: [0.0, 0.0],
            base_vel_px_per_tick: [1.0, 0.0],
            vel_jitter_px_per_tick: [0.0, 0.0],
            size_start_end_px: [f32::INFINITY, 2.0],
            color_start: [f32::NAN; 4],
            color_end: [f32::INFINITY; 4],
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    let mut pool_fast = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [-0.0, -0.0],
            spawn_jitter_px: [0.0, 0.0],
            base_vel_px_per_tick: [50.0, 0.0],
            vel_jitter_px_per_tick: [0.0, 0.0],
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    pool_slow.spawn(2);
    pool_fast.spawn(2);
    assert_ne!(
        pool_slow.state_digest_u64(),
        pool_fast.state_digest_u64(),
        "ParticlePool2d::state_digest_u64 must include particle velocity"
    );
    let mut pool_pos0 = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [0.0, 0.0],
            spawn_jitter_px: [0.0, 0.0],
            vel_jitter_px_per_tick: [0.0, 0.0],
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    let mut pool_neg0 = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [-0.0, -0.0],
            spawn_jitter_px: [0.0, 0.0],
            vel_jitter_px_per_tick: [0.0, 0.0],
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    pool_pos0.spawn(1);
    pool_neg0.spawn(1);
    assert_eq!(
        pool_pos0.state_digest_u64(),
        pool_neg0.state_digest_u64(),
        "ParticlePool2d::state_digest_u64 must canonicalize -0.0"
    );
    let mut particle_sprites = Vec::new();
    pool_slow.emit_sprites(dummy_tex, 100, &mut particle_sprites);
    assert!(
        particle_sprites.iter().all(|sp| {
            sp.pos_px.iter().all(|v| v.is_finite())
                && sp.size_px.iter().all(|v| v.is_finite())
                && sp.tint.iter().all(|v| v.is_finite())
        }),
        "ParticlePool2d::emit_sprites must sanitize non-finite size/color fields"
    );

    // 2. `RigClip2d::sample_pose` with NaN keyframe timestamp & `Inf` looping duration, plus `Rig2d::emit_sprites`.
    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "root".to_owned(),
            parent: None,
            length_px: 10.0,
            rest_local: BoneTransform2d::default(),
        }],
        attachments: vec![SpriteAttachment2d {
            slot_name: "blade".to_owned(),
            bone_index: 0,
            texture: dummy_tex,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            size_px: [f32::INFINITY, 10.0],
            local_offset_px: [0.0, 0.0],
            pivot_uv: [0.5, 0.5],
            rotation_offset_rad: 0.0,
            tint: [1.0; 4],
            z_order: 0,
            flip_x: false,
            flip_y: false,
        }],
    };
    let bad_clip = RigClip2d {
        name: "bad".to_owned(),
        duration_secs: f32::INFINITY,
        channels: vec![BoneChannel2d {
            bone_index: 0,
            pos_times: vec![f32::NAN, 1.0],
            positions: vec![[0.0, 0.0], [10.0, 0.0]],
            rot_times: vec![0.0, f32::NAN],
            rotations: vec![0.0, 1.0],
            scale_times: vec![f32::NAN, 1.0],
            scales: vec![[1.0, 1.0], [2.0, 2.0]],
        }],
    };
    let sampled = bad_clip.sample_pose(&rig, 0.5, true);
    assert!(
        sampled[0].pos_px.iter().all(|v| v.is_finite())
            && sampled[0].rotation_rad.is_finite()
            && sampled[0].scale.iter().all(|v| v.is_finite()),
        "RigClip2d::sample_pose must never produce NaN bone poses from NaN keyframe times: {:?}",
        sampled[0]
    );
    let mut rig_sprites = Vec::new();
    rig.emit_sprites(
        [0.0, 0.0],
        false,
        &sampled,
        None,
        Layer2d::ACTORS,
        0.0,
        1,
        &mut rig_sprites,
    );
    assert!(
        rig_sprites
            .iter()
            .all(|s| s.pos_px.iter().all(|v| v.is_finite())
                && s.size_px.iter().all(|v| v.is_finite())),
        "Rig2d::emit_sprites must never emit NaN/Inf Sprite2d"
    );

    // 3. `TilemapChunk2d` with NaN/Inf `tile_size_px` or `origin_px` must never emit NaN sprites/occluders!
    let mut chunk = TilemapChunk2d::new([0.0, 0.0], [16.0, 16.0], 4, 4, 2, 2, dummy_tex);
    chunk.set_tile(0, 0, 1);
    chunk.tile_size_px = [f32::NAN, 16.0];
    let cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let mut tile_sprites = Vec::new();
    chunk.emit_visible_sprites(&cam, &mut tile_sprites);
    chunk.emit_visible_sprites_projected(
        TileProjection2d::IsometricDiamond,
        &cam,
        &[],
        0,
        &mut tile_sprites,
    );
    assert!(
        tile_sprites
            .iter()
            .all(|s| s.pos_px.iter().all(|v| v.is_finite())
                && s.size_px.iter().all(|v| v.is_finite())),
        "TilemapChunk2d with NaN tile_size_px must not emit NaN Sprite2d instances: {tile_sprites:?}"
    );
    let occs = chunk.extract_wall_occluders(&cam, |id| id != 0);
    assert!(
        occs.iter()
            .all(|o| o.a_px.iter().all(|v| v.is_finite()) && o.b_px.iter().all(|v| v.is_finite())),
        "TilemapChunk2d::extract_wall_occluders with NaN tile_size_px must not emit NaN ShadowSegment2d"
    );
}

#[test]
fn repro_s29_bug2_mesh2d_state_digest_canonicalizes_signed_zero_nan_and_hashes_all_fields() {
    use engine_gpu::{BlendMode, TextureSlotHandle};
    use engine_gpu_2d::{Layer2d, Mesh2d, Vertex2d};

    let mesh_pos0 = Mesh2d::solid_polygon(
        &[[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]],
        [1.0; 4],
        Layer2d::ACTORS,
    );
    let mut mesh_neg0 = mesh_pos0.clone();
    mesh_neg0.vertices[1] = Vertex2d {
        pos_px: [-0.0, -0.0],
        uv: [0.5, 0.5],
        color: [1.0, 1.0, 1.0, 1.0],
    };
    assert_eq!(mesh_pos0, mesh_neg0);
    assert_eq!(
        mesh_pos0.state_digest_u64(),
        mesh_neg0.state_digest_u64(),
        "Mesh2d::state_digest_u64 must canonicalize -0.0 to +0.0 across vertices"
    );

    let mut mesh_diff_layer = mesh_pos0.clone();
    mesh_diff_layer.layer = Layer2d::UI;
    assert_ne!(
        mesh_pos0.state_digest_u64(),
        mesh_diff_layer.state_digest_u64(),
        "Mesh2d::state_digest_u64 must include layer"
    );

    let mut mesh_diff_blend = mesh_pos0.clone();
    mesh_diff_blend.blend = BlendMode::Additive;
    assert_ne!(
        mesh_pos0.state_digest_u64(),
        mesh_diff_blend.state_digest_u64(),
        "Mesh2d::state_digest_u64 must include blend"
    );

    let mut mesh_diff_clip = mesh_pos0.clone();
    mesh_diff_clip.clip_rect_px = Some([2, 4, 16, 16]);
    assert_ne!(
        mesh_pos0.state_digest_u64(),
        mesh_diff_clip.state_digest_u64(),
        "Mesh2d::state_digest_u64 must include clip_rect_px"
    );

    let mut mesh_diff_tex = mesh_pos0.clone();
    mesh_diff_tex.texture = Some(TextureSlotHandle::invalid());
    assert_ne!(
        mesh_pos0.state_digest_u64(),
        mesh_diff_tex.state_digest_u64(),
        "Mesh2d::state_digest_u64 must distinguish Some(texture) from None"
    );
}

#[test]
fn repro_s29_bug3_skinned_mesh2d_auto_bind_f64_overflow_and_mesh_cage2d_nan_and_bounds_digest() {
    use engine_gpu_2d::{Bone2d, BoneTransform2d, Layer2d, MeshCage2d, Rig2d, SkinnedMesh2d};

    // 1. `SkinnedMesh2d::auto_bind_to_rig` with huge `falloff_px = 1e25` or `1e20` bone/vertex coords:
    //    must compute distances & Gaussian weights in `f64` instead of overflowing `sigma * sigma -> Inf`
    //    or sorting `Inf / Inf = NaN` above valid finite bone weights!
    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "near_bone".to_owned(),
                parent: None,
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [0.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "far_bone".to_owned(),
                parent: None,
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [1.0e20, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };
    let mut sm = SkinnedMesh2d::from_grid(
        "cape",
        2,
        2,
        [0.0, 0.0],
        [10.0, 10.0],
        [0.0, 0.0, 1.0, 1.0],
        None,
        Layer2d::ACTORS,
    );
    sm.auto_bind_to_rig(&rig, &[], 1.0e25);
    // Even with extreme `falloff_px = 1e25` AND `far_bone` at `1e20` (where previously both `d2` and
    // `sigma_sq` overflowed `f32` to `+Inf`, causing `Inf / Inf = NaN` to sort above bone 0!),
    // every vertex near `(0, 0)` must bind finitely with bone 0 (`near_bone`) strictly ahead of bone 1!
    for v in &sm.vertices {
        assert!(
            v.bone_weights.iter().all(|w| w.is_finite() && *w >= 0.0),
            "auto_bind_to_rig weights must be finite and non-negative: {:?}",
            v.bone_weights
        );
        assert_eq!(
            v.bone_indices[0], 0,
            "vertices at origin must bind primarily to near_bone (0), not far_bone (1) at 1e20: {v:?}"
        );
        assert!(
            v.bone_weights[0] > v.bone_weights[1],
            "near_bone weight must exceed far_bone weight, got {:?}",
            v.bone_weights
        );
    }

    // 2. `MeshCage2d::sample_displacement([NaN, 0.0])` must return `[0.0, 0.0]` instead of `[NaN, NaN]`,
    //    and `MeshCage2d::state_digest_u64()` must include `bounds_min_px` and `bounds_size_px` (with `-0.0` canonicalized).
    let cage_a = MeshCage2d::new(2, 2, [0.0, 0.0], [32.0, 32.0]);
    let disp_nan = cage_a.sample_displacement([f32::NAN, 4.0]);
    assert_eq!(
        disp_nan,
        [0.0, 0.0],
        "MeshCage2d::sample_displacement must return [0.0, 0.0] on non-finite query coords"
    );
    let cage_b = MeshCage2d::new(2, 2, [64.0, 64.0], [128.0, 128.0]);
    assert_ne!(
        cage_a.state_digest_u64(),
        cage_b.state_digest_u64(),
        "MeshCage2d::state_digest_u64 must distinguish cages with different bounds_min_px / bounds_size_px"
    );
    let cage_neg0 = MeshCage2d::new(2, 2, [-0.0, -0.0], [32.0, 32.0]);
    assert_eq!(cage_a.state_digest_u64(), cage_neg0.state_digest_u64());
}

#[test]
fn repro_s29_bug4_ttf_msdf_bake_nan_config_rich_text_inf_font_size_and_sdf_shape_inf_rotation() {
    use engine_gpu_2d::sdf_font::{SdfFontHandle2d, SdfTextStyle2d};
    use engine_gpu_2d::shapes::{VectorShape2d, pack_gpu_sdf_shape};
    use engine_gpu_2d::ttf_msdf::{
        MsdfBakeConfig2d, TtfGlyphInput2d, bake_ttf_msdf_atlas, encode_minimal_ttf_with_kerning,
        parse_ttf,
    };

    // 1. `bake_ttf_msdf_atlas` with `px_range: NaN` and `padding_px: NaN` must sanitize config
    //    instead of blanking the entire atlas or producing NaN glyph plane metrics!
    let glyphs = vec![TtfGlyphInput2d {
        ch: 'I',
        advance_width: 600,
        left_side_bearing: 100,
        contours: vec![vec![
            (100, 0, true),
            (500, 0, true),
            (500, 700, true),
            (100, 700, true),
        ]],
    }];
    let ttf_bytes = encode_minimal_ttf_with_kerning(1000, 800, -200, &glyphs, &[]);
    let ttf = parse_ttf(&ttf_bytes).unwrap();
    let baked = bake_ttf_msdf_atlas(
        &ttf,
        &['I'],
        &MsdfBakeConfig2d {
            px_range: f32::NAN,
            padding_px: f32::NAN,
            ..MsdfBakeConfig2d::default()
        },
    )
    .unwrap();
    let g_meta = baked.glyphs.get(&'I').expect("baked glyph 'I'");
    assert!(
        g_meta.plane_left_em.is_finite()
            && g_meta.plane_top_em.is_finite()
            && g_meta.plane_width_em.is_finite()
            && g_meta.plane_height_em.is_finite(),
        "baked glyph metrics must remain finite under NaN MsdfBakeConfig2d: {g_meta:?}"
    );
    let non_zero_rgb = baked
        .atlas_rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0);
    assert!(
        non_zero_rgb,
        "bake_ttf_msdf_atlas must sanitize NaN px_range instead of blanking every MSDF RGB texel to 0"
    );

    // 2. `MsdfFont2d::emit_text_wrapped` with `font_size_px = Inf` must not produce `0.0 * Inf = NaN` quad positions!
    let dummy_font_handle: SdfFontHandle2d = serde_json::from_str("0").unwrap();
    let mut quads = Vec::new();
    baked.emit_text_wrapped(
        dummy_font_handle,
        "II",
        [10.0, 20.0],
        200.0,
        &SdfTextStyle2d {
            font_size_px: f32::INFINITY,
            ..SdfTextStyle2d::default()
        },
        None,
        1,
        &mut quads,
    );
    assert!(
        quads
            .iter()
            .all(|q| q.pos_px.iter().all(|v| v.is_finite())
                && q.size_px.iter().all(|v| v.is_finite())),
        "MsdfFont2d::emit_text_wrapped must never emit NaN/Inf glyph quads: {quads:?}"
    );

    // 3. `pack_gpu_sdf_shape` with `rotation_rad = Inf` or `NaN` must sanitize to finite cos/sin!
    let mut shape = VectorShape2d::circle([10.0, 10.0], 8.0, [1.0; 4]);
    shape.rotation_rad = f32::INFINITY;
    let packed = pack_gpu_sdf_shape(&shape);
    assert!(
        packed.rot_kind_param.iter().all(|v| v.is_finite())
            && packed.center_half.iter().all(|v| v.is_finite()),
        "pack_gpu_sdf_shape must sanitize non-finite rotation_rad: {packed:?}"
    );
}

#[test]
fn repro_s29_bug5_spline2d_extreme_ghost_endpoints_f64_and_nan_distance_queries() {
    use engine_gpu::{BlendMode, TextureSlotHandle};
    use engine_gpu_2d::{Layer2d, Spline2d, SplineRibbonStyle2d, emit_spline_ribbon_sprites};

    // Finite extreme `f32` control points whose ghost endpoint `p0 + (p0 - p1)` previously overflowed `f32`
    // to `-Inf` and caused `Inf / Inf = NaN` in `eval_centripetal_catmull_rom`!
    let extreme = Spline2d::open(vec![[-2.0e38, 0.0], [2.0e38, 0.0]]);
    let samples = extreme.sample_polyline(4);
    assert!(
        !samples.is_empty()
            && samples.iter().all(|s| {
                s.pos_px.iter().all(|v| v.is_finite())
                    && s.tangent.iter().all(|v| v.is_finite())
                    && s.normal.iter().all(|v| v.is_finite())
                    && s.arc_length_px.is_finite()
            }),
        "Spline2d::sample_polyline must evaluate ghost endpoints & Catmull-Rom in f64 without NaN/Inf: {samples:?}"
    );
    let mid = Spline2d::sample_at_distance(&samples, 10.0).expect("non-empty polyline sample");
    assert!(
        mid.pos_px.iter().all(|v| v.is_finite()) && mid.arc_length_px.is_finite(),
        "Spline2d::sample_at_distance must never return NaN sample: {mid:?}"
    );

    // Non-finite control points must also never produce NaN samples or NaN ribbon sprites.
    let nan_spline = Spline2d::open(vec![[0.0, 0.0], [f32::NAN, 10.0], [20.0, 0.0]]);
    let nan_samples = nan_spline.sample_polyline(4);
    assert!(
        nan_samples
            .iter()
            .all(|s| s.pos_px.iter().all(|v| v.is_finite()) && s.arc_length_px.is_finite())
    );
    let mut ribbon_sprites = Vec::new();
    emit_spline_ribbon_sprites(
        &samples,
        &SplineRibbonStyle2d {
            texture: TextureSlotHandle::invalid(),
            thickness_px: 4.0,
            join_overlap_px: 1.5,
            tint: [1.0; 4],
            layer: Layer2d::ACTORS,
            blend: BlendMode::PremultipliedAlpha,
            sort_y: 0.0,
        },
        1,
        &mut ribbon_sprites,
    );
    assert!(
        ribbon_sprites
            .iter()
            .all(|sp| sp.pos_px.iter().all(|v| v.is_finite())
                && sp.size_px.iter().all(|v| v.is_finite())),
        "emit_spline_ribbon_sprites must never emit Inf/NaN Sprite2d quads"
    );
}

#[test]
fn repro_s30_bug1_color_lut2d_wide_domain_f32_overflow_and_title_digest() {
    use engine_gpu_2d::ColorLut2d;

    let cube = "\
TITLE \"WideDomainA\"\n\
DOMAIN_MIN -2.0e38 0.0 0.0\n\
DOMAIN_MAX 2.0e38 1.0 1.0\n\
LUT_3D_SIZE 2\n\
0 0 0\n1 0 0\n0 1 0\n1 1 0\n\
0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let lut_a =
        ColorLut2d::parse_cube(cube.as_bytes()).expect("valid wide-domain .cube must parse");
    // At input R = 0.0 inside [-2e38, +2e38], normalized u = 0.5 -> output R ~= 0.5 (128), NOT 0!
    assert!(
        lut_a.strip_rgba8()[0].abs_diff(128) <= 1,
        "wide-domain .cube R=0.0 midpoint must map to ~128 instead of overflowing f32 span to Inf -> 0, got {}",
        lut_a.strip_rgba8()[0]
    );

    let lut_b =
        ColorLut2d::parse_cube(cube.replace("WideDomainA", "WideDomainB").as_bytes()).unwrap();
    assert_ne!(lut_a, lut_b);
    assert_ne!(
        lut_a.state_digest_u64(),
        lut_b.state_digest_u64(),
        "ColorLut2d::state_digest_u64 must include title metadata"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU Renderer2d partial-init rollback test"
)]
fn repro_s30_bug2_renderer2d_new_rolls_back_gpu_handles_on_mid_init_error() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{Renderer2d, Renderer2dConfig};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let before = gpu.resource_stats();
    let res = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            max_sprites_per_frame: u32::MAX,
            ..Renderer2dConfig::default()
        },
    );
    assert!(
        res.is_err(),
        "Renderer2d::new with max_sprites_per_frame=u32::MAX must fail cleanly"
    );
    assert_eq!(
        gpu.resource_stats(),
        before,
        "Renderer2d::new must roll back all allocated GPU handles on mid-init error"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU PsdDocument2d rollback test"
)]
fn repro_s30_bug3_psd_upload_visible_layers_rolls_back_textures_on_error() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{PsdBlendMode, PsdDocument2d, PsdLayer2d, Renderer2d, Renderer2dConfig};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 32,
            height: 32,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // 32 visible layers exceed the 31 available user sprite TextureTable slots (slot 0 is fallback).
    let layers: Vec<PsdLayer2d> = (0..32_u32)
        .map(|i| PsdLayer2d {
            name: format!("layer_{i}"),
            left: 0,
            top: 0,
            width: 1,
            height: 1,
            opacity: 255,
            visible: true,
            blend_mode: PsdBlendMode::Normal,
            rgba8: vec![255, 0, 0, 255],
        })
        .collect();
    let doc = PsdDocument2d {
        width: 1,
        height: 1,
        layers,
    };

    let before = gpu.resource_stats();
    assert!(
        doc.upload_visible_layers(&mut renderer, &mut gpu, "psd_overflow")
            .is_err(),
        "32 visible PSD layers must fail when exceeding 31 sprite table slots"
    );
    assert_eq!(
        gpu.resource_stats(),
        before,
        "PsdDocument2d::upload_visible_layers must unregister already-uploaded layers on error"
    );
    // And all 31 user slots must still be free for subsequent registrations!
    let slot = renderer
        .register_rgba8_texture(&mut gpu, "still_usable", 1, 1, &[0, 255, 0, 255])
        .expect("sprite TextureTable slots must be restored after rollback");
    renderer.unregister_rgba8_texture(&mut gpu, slot).unwrap();
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s30_bug4_aseprite_hidden_group_children_reference_layer_and_negative_slice_clip() {
    use engine_gpu_2d::{
        AseBlendMode, AseCel2d, AseColorDepth, AseFrame2d, AseLayer2d, AseSlice2d, AsepriteDoc2d,
        FrameRect2d, encode_aseprite, parse_aseprite,
    };

    let doc = AsepriteDoc2d {
        width: 4,
        height: 4,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: Vec::new(),
        layers: vec![
            AseLayer2d {
                index: 0,
                name: "grp".to_owned(),
                visible: false,
                is_group: true,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
            AseLayer2d {
                index: 1,
                name: "kid".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
        ],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![AseCel2d {
                layer_index: 1,
                x: 0,
                y: 0,
                opacity: 255,
                z_index: 0,
                width: 4,
                height: 4,
                rgba8: [255, 0, 0, 255].repeat(16),
            }],
        }],
        tags: Vec::new(),
        slices: vec![AseSlice2d {
            name: "neg".to_owned(),
            bounds: FrameRect2d {
                x: 0,
                y: 0,
                w: 10,
                h: 8,
            },
            nine_slice_center: None,
            pivot: None,
        }],
    };
    let mut ase = encode_aseprite(&doc, false);
    // Chunk 0 ("grp") starts at 144 (size 27); Chunk 1 ("kid") starts at 171:
    assert_eq!(u16::from_le_bytes([ase[175], ase[176]]), 0x2004);
    // Set Layer 1 `child_level = 1` (child of hidden Group Layer 0):
    ase[181..183].copy_from_slice(&1_u16.to_le_bytes());
    // Also patch the `CHUNK_SLICE` `sx` from `0` to `-4` (`w = 10` -> clipped `x = 0, w = 6`):
    // Chunk 2 (`CHUNK_SLICE`, type `0x2022`) starts at `171 + 27 = 198`:
    assert_eq!(u16::from_le_bytes([ase[202], ase[203]]), 0x2022);
    // Inside `CHUNK_SLICE`: +6 num_keys(4), +10 flags(4), +14 reserved(4), +18 name_len(2)+"neg"(3), +23 frame_num(4), +27 sx(4):
    ase[198 + 27..198 + 31].copy_from_slice(&(-4_i32).to_le_bytes());

    let parsed = parse_aseprite(&ase).expect("valid group + negative slice .ase must parse");
    let composited = parsed.composite_frame(0).unwrap();
    assert_eq!(
        composited,
        vec![0_u8; 4 * 4 * 4],
        "child layer inside hidden Aseprite Group folder must NOT render when parent group is hidden"
    );
    assert_eq!(
        parsed.slices[0].bounds,
        FrameRect2d {
            x: 0,
            y: 0,
            w: 6,
            h: 8,
        },
        "negative CHUNK_SLICE origin sx=-4, sw=10 must clip to x=0, w=6 instead of shifting unclipped w=10"
    );
}

#[test]
fn repro_s30_bug5_atlas_names_digest_pot_enforcement_and_distortion2d_nan_and_mask_parity() {
    use engine_gpu_2d::{AtlasPackConfig2d, AtlasSpriteInput, Distortion2d, pack_sprite_atlas};

    // 1. Unequal `PackedAtlas2d` sprite names must not collide in `atlas_digest_u64()`.
    let px = [255_u8; 4 * 4 * 4];
    let cfg_default = AtlasPackConfig2d::default();
    let a = pack_sprite_atlas(
        &[AtlasSpriteInput {
            name: "hero",
            width: 4,
            height: 4,
            rgba8: &px,
        }],
        &cfg_default,
    )
    .unwrap();
    let b = pack_sprite_atlas(
        &[AtlasSpriteInput {
            name: "slime",
            width: 4,
            height: 4,
            rgba8: &px,
        }],
        &cfg_default,
    )
    .unwrap();
    assert_ne!(a, b);
    assert_ne!(
        a.atlas_digest_u64(),
        b.atlas_digest_u64(),
        "PackedAtlas2d::atlas_digest_u64 must hash sprite names"
    );

    // 2. `power_of_two: true` with `max_width: 100` and `width: 80` must NOT return an NPOT 100px atlas!
    let wide = vec![255_u8; 80 * 4 * 4];
    let pot_cfg = AtlasPackConfig2d {
        max_width: 100,
        max_height: 64,
        padding_px: 0,
        extrude_edges: false,
        power_of_two: true,
    };
    let pot_res = pack_sprite_atlas(
        &[AtlasSpriteInput {
            name: "bar",
            width: 80,
            height: 4,
            rgba8: &wide,
        }],
        &pot_cfg,
    );
    assert!(
        pot_res.is_err() || pot_res.as_ref().unwrap().width.is_power_of_two(),
        "power_of_two: true must never return a non-power-of-two width, got {:?}",
        pot_res.map(|p| (p.width, p.height))
    );

    // 3. `Distortion2d::shockwave_ring` must sanitize NaN/Inf inputs, and `evaluate_mask_local`
    //    must match `DISTORTION_2D_WGSL`'s `smoothstep(0.75, 1.0, dist)` radial envelope!
    let ring = Distortion2d::shockwave_ring([0.0, 0.0], f32::INFINITY, f32::NAN, f32::NAN);
    assert!(
        ring.ring_radius.is_finite()
            && ring.half_size_px.iter().all(|v| v.is_finite())
            && ring.strength_px.is_finite(),
        "Distortion2d::shockwave_ring must sanitize non-finite inputs: {ring:?}"
    );
    let haze = Distortion2d::heat_haze([0.0, 0.0], [20.0, 20.0], 4.0, 0.0);
    assert_eq!(
        haze.evaluate_mask_local([0.70, 0.0]),
        1.0,
        "Distortion2d::evaluate_mask_local at dist=0.70 must match WGSL smoothstep(0.75, 1.0, dist) == 1.0"
    );
}

#[test]
fn repro_s31_bug3_tilemap_animated_rule_masks_flip_flags_on_base_and_resolved_frames() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        AnimatedTileRule2d, Camera2d, IndexTextureHandle2d, PaletteTextureHandle2d, TILE_FLIP_X,
        TILE_FLIP_Y, TilemapChunk2d,
    };

    let tex = TextureSlotHandle::invalid();
    let mut chunk = TilemapChunk2d::new([0.0, 0.0], [16.0, 16.0], 1, 1, 3, 2, tex);
    chunk.set_tile(0, 0, 2);
    let cam = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [32, 32],
        snap_to_texels: true,
    };
    // Direct struct / JSON deserialization where `base_tile_id` or frame tile ID carries `TILE_FLIP_X | TILE_FLIP_Y`:
    let rule = AnimatedTileRule2d {
        base_tile_id: 2 | TILE_FLIP_Y,
        frames: vec![(2 | TILE_FLIP_X, 4)],
    };
    let mut sprites = Vec::new();
    chunk.emit_visible_sprites_animated(&cam, std::slice::from_ref(&rule), 0, &mut sprites);
    assert_eq!(sprites.len(), 1);
    // Tile ID 2 (zero_idx = 1 in a 3-col atlas) must have `u0 = 1.0 / 3.0` and XOR/combine the frame's `TILE_FLIP_X`!
    assert!(
        (sprites[0].uv_rect[0] - (1.0 / 3.0)).abs() < 1e-5,
        "AnimatedTileRule2d frame carrying TILE_FLIP_X must mask TILE_ID_MASK before computing atlas UV (got uv_rect={:?})",
        sprites[0].uv_rect
    );
    assert!(
        sprites[0].flip_x,
        "AnimatedTileRule2d frame carrying TILE_FLIP_X must propagate flip_x to emitted Sprite2d"
    );

    let idx_tex = IndexTextureHandle2d::invalid();
    let pal_tex = PaletteTextureHandle2d::invalid();
    let mut indexed = Vec::new();
    chunk.emit_visible_indexed_sprites_cycled(
        &cam,
        idx_tex,
        pal_tex,
        None,
        0,
        &[rule],
        0,
        60.0,
        false,
        &mut indexed,
    );
    assert_eq!(indexed.len(), 1);
    assert!((indexed[0].uv_rect[0] - (1.0 / 3.0)).abs() < 1e-5);
    assert!(indexed[0].flip_x);
}

#[test]
fn repro_s31_bug4_oblique_cpu_rasterizer_sanitizes_nan_height_tint_and_matches_sorting_group_order()
{
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Camera2d, ObliqueGeometry2d, ObliqueMesh2d, ObliqueSprite2d, RenderLayer2d, SortingGroup2d,
        Sprite2d, rasterize_oblique_scene_cpu_2d,
    };
    use std::sync::Arc;

    let cam = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [16, 16],
        snap_to_texels: true,
    };
    let white_4x4 = [255_u8; 4 * 4 * 4];
    let tex = TextureSlotHandle::invalid();

    // Foreground pure-BLUE vertical wall at y = 14 (height H = 0..14 -> screen Y = 14 - H = 0..14),
    // occluding pixels around (8, 8) with Y+H = 14..28!
    let wall_geom = ObliqueGeometry2d::quad(
        [
            [0.0, 14.0, 0.0],
            [16.0, 14.0, 0.0],
            [16.0, 14.0, 14.0],
            [0.0, 14.0, 14.0],
        ],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [0.0, 0.0, 1.0, 1.0],
    )
    .unwrap();
    let wall = ObliqueMesh2d::new(Arc::new(wall_geom), None);

    // Background actor behind the wall (`pos_px = [0, 2]`, foot y = 10 < wall y = 14) with `base_height: f32::NAN`!
    // Must NEVER bypass depth testing via `NaN > z_buf == false` and overwrite the foreground blue wall!
    let mut actor_sp = Sprite2d::new(tex, [0.0, 2.0], [16.0, 12.0]);
    actor_sp.render_layer = Some(RenderLayer2d::ACTORS);
    actor_sp.tint = [1.0, 0.0, 0.0, 1.0];
    actor_sp.sort_y = 10.0;
    let mut nan_actor = ObliqueSprite2d::new(actor_sp);
    nan_actor.base_height = f32::NAN;

    let mut out = vec![0_u8; 16 * 16 * 4];
    rasterize_oblique_scene_cpu_2d(
        &cam,
        [0, 0, 0, 255],
        std::slice::from_ref(&wall),
        &[nan_actor],
        |_| Some((4, 4, &white_4x4)),
        &mut out,
        16,
        16,
    );
    let mid = (8 * 16 + 8) * 4;
    assert_eq!(
        &out[mid..mid + 4],
        &[0, 0, 255, 255],
        "ObliqueSprite2d with NaN base_height behind a foreground ObliqueMesh2d wall must be occluded, got {:?}",
        &out[mid..mid + 4]
    );

    // Also verify SortingGroup2d `order` (`outer_z_bias`) controls CPU oblique draw order identically
    // to GPU `resolve_sprite_sort_key_2d` (old `oblique.rs` ignored `group.order` and fell through to `seq`):
    let mut top_sp = Sprite2d::new(tex, [0.0, 0.0], [16.0, 16.0]);
    top_sp.render_layer = Some(RenderLayer2d::ACTORS);
    top_sp.tint = [0.0, 1.0, 0.0, 1.0]; // GREEN submitted FIRST (seq=0) with higher group.order = 10
    top_sp.sort_y = 8.0;
    top_sp.sorting_group = Some(SortingGroup2d {
        group_id: 7,
        layer: RenderLayer2d::ACTORS,
        order: 10,
        sort_at_root: false,
    });

    let mut bottom_sp = Sprite2d::new(tex, [0.0, 0.0], [16.0, 16.0]);
    bottom_sp.render_layer = Some(RenderLayer2d::ACTORS);
    bottom_sp.tint = [1.0, 0.0, 0.0, 1.0]; // RED submitted SECOND (seq=1) with lower group.order = 1
    bottom_sp.sort_y = 8.0;
    bottom_sp.sorting_group = Some(SortingGroup2d {
        group_id: 8,
        layer: RenderLayer2d::ACTORS,
        order: 1,
        sort_at_root: false,
    });

    let mut out_sg = vec![0_u8; 16 * 16 * 4];
    rasterize_oblique_scene_cpu_2d(
        &cam,
        [0, 0, 0, 255],
        &[],
        &[
            ObliqueSprite2d::new(top_sp),
            ObliqueSprite2d::new(bottom_sp),
        ],
        |_| Some((4, 4, &white_4x4)),
        &mut out_sg,
        16,
        16,
    );
    assert_eq!(
        &out_sg[mid..mid + 4],
        &[0, 255, 0, 255],
        "higher SortingGroup2d::order (10 > 1) must draw on top in rasterize_oblique_scene_cpu_2d"
    );
}

#[test]
fn repro_s31_bug5_pixel_font2d_preserves_whitespace_only_lines_and_sanitizes_nan_layout() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{PixelFont2d, TextAlign2d, TextStyle2d};

    let style_wrap = TextStyle2d {
        max_width_px: Some(100.0),
        ..TextStyle2d::default()
    };
    let wrapped = PixelFont2d::wrap_lines("A\n   \nB", &style_wrap);
    assert_eq!(
        wrapped,
        vec!["A".to_owned(), String::new(), "B".to_owned()],
        "whitespace-only paragraph between explicit newlines must preserve its blank line when word-wrapping"
    );

    let font = PixelFont2d {
        texture: TextureSlotHandle::invalid(),
    };
    let nan_style = TextStyle2d {
        align: TextAlign2d::Center,
        max_width_px: Some(f32::NAN),
        extra_line_spacing_px: f32::NAN,
        drop_shadow: None,
        ..TextStyle2d::default()
    };
    let dims = PixelFont2d::measure_text("HI", &nan_style);
    assert!(
        dims[0].is_finite() && dims[1].is_finite(),
        "PixelFont2d::measure_text must sanitize NaN layout fields: {dims:?}"
    );
    let mut glyphs = Vec::new();
    font.emit_sprites("HI", [10.0, 20.0], &nan_style, 100, &mut glyphs);
    assert_eq!(glyphs.len(), 2);
    assert!(
        glyphs
            .iter()
            .all(|g| g.pos_px[0].is_finite() && g.pos_px[1].is_finite()),
        "PixelFont2d::emit_sprites must never emit NaN glyph positions on NaN max_width_px / extra_line_spacing_px"
    );
}

#[test]
fn repro_s32_bug2_skinned_mesh2d_mesh2d_custom_blend_ribbon_uv_and_rig2d_nan_sanitization() {
    use engine_gpu::{BlendComponent, BlendFactor, BlendMode, BlendOperation, BlendState};
    use engine_gpu_2d::{
        Bone2d, BoneTransform2d, Layer2d, Mesh2d, RibbonTrail2d, Rig2d, SkinnedMesh2d,
        SkinnedVertex2d,
    };

    // 1. `SkinnedMesh2d::deformed_digest_u64` must include triangle `indices` (e.g. `flip_x` winding
    //    reversal on an X-symmetric triangle) and vertex `color`!
    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "root".to_owned(),
            parent: None,
            length_px: 10.0,
            rest_local: BoneTransform2d::default(),
        }],
        attachments: Vec::new(),
    };
    let sym_mesh = SkinnedMesh2d {
        slot_name: "cape".to_owned(),
        vertices: vec![
            SkinnedVertex2d {
                bind_pos_px: [-4.0, 0.0],
                uv: [0.5, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
                bone_indices: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            },
            SkinnedVertex2d {
                bind_pos_px: [4.0, 0.0],
                uv: [0.5, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
                bone_indices: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            },
            SkinnedVertex2d {
                bind_pos_px: [0.0, 6.0],
                uv: [0.5, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                bone_indices: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            },
        ],
        indices: vec![0, 1, 2],
        texture: None,
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        blend: BlendMode::AlphaBlend,
        layer: Layer2d::ACTORS,
        sort_y_offset: 0.0,
        stable_id: 1,
        inverse_bind_poses: vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
    };
    let mut tinted_mesh = sym_mesh.clone();
    tinted_mesh.vertices[0].color = [1.0, 0.0, 0.0, 1.0];
    assert_ne!(
        sym_mesh.deformed_digest_u64(&rig, &[], [0.0, 0.0], false),
        tinted_mesh.deformed_digest_u64(&rig, &[], [0.0, 0.0], false),
        "SkinnedMesh2d::deformed_digest_u64 must include vertex colors"
    );
    let mut reversed_mesh = sym_mesh.clone();
    reversed_mesh.indices = vec![0, 2, 1];
    assert_ne!(
        sym_mesh.deformed_digest_u64(&rig, &[], [0.0, 0.0], false),
        reversed_mesh.deformed_digest_u64(&rig, &[], [0.0, 0.0], false),
        "SkinnedMesh2d::deformed_digest_u64 must include triangle winding indices"
    );

    // 2. `Mesh2d::state_digest_u64` must distinguish distinct `BlendMode::Custom(BlendState)` blends!
    let over = BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::OneMinusSrcAlpha,
        operation: BlendOperation::Add,
    };
    let max_comp = BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Max,
    };
    let mut m_over = Mesh2d::solid_polygon(
        &[[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]],
        [1.0; 4],
        Layer2d::ACTORS,
    );
    m_over.blend = BlendMode::Custom(BlendState {
        color: over,
        alpha: over,
    });
    let mut m_max = m_over.clone();
    m_max.blend = BlendMode::Custom(BlendState {
        color: max_comp,
        alpha: over,
    });
    assert_ne!(
        m_over.state_digest_u64(),
        m_max.state_digest_u64(),
        "Mesh2d::state_digest_u64 must hash Custom(BlendState) factors and operations"
    );

    // 3. `RibbonTrail2d::build_mesh` with infinite `uv_repeat_x` (`0.0 * Inf = NaN` at vertex 0!)
    //    and `Rig2d::evaluate_world_bones` with infinite rotation/scale must emit strictly finite outputs!
    let ribbon = RibbonTrail2d {
        points_px: vec![[0.0, 0.0], [10.0, 0.0]],
        uv_repeat_x: f32::INFINITY,
        ..RibbonTrail2d::default()
    };
    let r_mesh = ribbon.build_mesh();
    assert!(
        r_mesh
            .vertices
            .iter()
            .all(|v| v.pos_px.iter().all(|c| c.is_finite()) && v.uv.iter().all(|c| c.is_finite())),
        "RibbonTrail2d::build_mesh must sanitize infinite uv_repeat_x (0.0 * Inf = NaN): {:?}",
        r_mesh.vertices
    );

    let bad_pose = [BoneTransform2d {
        pos_px: [0.0, 0.0],
        rotation_rad: f32::INFINITY,
        scale: [f32::INFINITY, 1.0],
    }];
    let world_bones = rig.evaluate_world_bones([f32::NAN, 0.0], false, &bad_pose);
    assert!(
        world_bones.iter().all(|b| {
            b.origin_px.iter().all(|c| c.is_finite())
                && b.rotation_rad.is_finite()
                && b.scale.iter().all(|c| c.is_finite())
        }),
        "Rig2d::evaluate_world_bones must sanitize non-finite root/local poses: {world_bones:?}"
    );
}

#[test]
fn repro_s33_bug3_spline2d_geometry_digest_beyond_7812px_and_terrain_non_finite_style() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{Layer2d, Spline2d, SplineTerrainStyle2d, emit_spline_terrain_sprites};

    let sp_short = Spline2d::open(vec![[10_000.0, 10_000.0], [20_000.0, 10_000.0]]);
    let sp_long = Spline2d::open(vec![[10_000.0, 10_000.0], [80_000.0, 10_000.0]]);
    assert_ne!(
        sp_short.geometry_digest_u64(4),
        sp_long.geometry_digest_u64(4),
        "Spline2d::geometry_digest_u64 must not clamp coordinates/arc-lengths at +-7,812.5 px"
    );

    let samples = Spline2d::open(vec![[0.0, 20.0], [32.0, 24.0]]).sample_polyline(4);
    let bad_style = SplineTerrainStyle2d {
        fill_texture: TextureSlotHandle::invalid(),
        cap_texture: TextureSlotHandle::invalid(),
        fill_column_width_px: f32::INFINITY,
        fill_bottom_y_px: f32::INFINITY,
        cap_thickness_px: 4.0,
        fill_tint: [f32::NAN; 4],
        cap_tint: [1.0; 4],
        layer: Layer2d::GROUND,
        sort_y: f32::NAN,
    };
    let mut out = Vec::new();
    emit_spline_terrain_sprites(&samples, &bad_style, 100, &mut out);
    assert!(
        out.iter().all(|s| {
            s.pos_px.iter().all(|v| v.is_finite())
                && s.size_px.iter().all(|v| v.is_finite())
                && s.tint.iter().all(|v| v.is_finite())
                && s.sort_y.is_finite()
        }),
        "emit_spline_terrain_sprites must sanitize non-finite style fields: {out:?}"
    );
}

#[test]
fn repro_s33_bug4_aseprite_hsl_blend_modes_round_instead_of_truncating_neutral_greys() {
    use engine_gpu_2d::{
        AseBlendMode, AseCel2d, AseColorDepth, AseFrame2d, AseLayer2d, AsepriteDoc2d,
        encode_aseprite, parse_aseprite,
    };

    for (mode, back_px, front_px) in [
        (AseBlendMode::Hue, [5, 5, 5, 255], [255, 0, 0, 255]),
        (AseBlendMode::Color, [5, 5, 5, 255], [0, 0, 0, 255]),
        (AseBlendMode::Luminosity, [0, 0, 0, 255], [5, 5, 5, 255]),
    ] {
        let doc = AsepriteDoc2d {
            width: 1,
            height: 1,
            color_depth: AseColorDepth::Rgba32,
            transparent_index: 0,
            palette: Vec::new(),
            layers: vec![
                AseLayer2d {
                    index: 0,
                    name: "bg".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: AseBlendMode::Normal,
                    opacity: 255,
                },
                AseLayer2d {
                    index: 1,
                    name: "fg".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: mode,
                    opacity: 255,
                },
            ],
            frames: vec![AseFrame2d {
                duration_ms: 100,
                cels: vec![
                    AseCel2d {
                        layer_index: 0,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 1,
                        height: 1,
                        rgba8: back_px.to_vec(),
                    },
                    AseCel2d {
                        layer_index: 1,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 1,
                        height: 1,
                        rgba8: front_px.to_vec(),
                    },
                ],
            }],
            tags: Vec::new(),
            slices: Vec::new(),
        };
        let reparsed = parse_aseprite(&encode_aseprite(&doc, false)).unwrap();
        let comp = reparsed.composite_frame(0).unwrap();
        assert_eq!(
            comp,
            vec![5, 5, 5, 255],
            "W3C HSL mode {mode:?} on {front_px:?} over {back_px:?} must round to [5, 5, 5, 255] instead of truncating to {comp:?}"
        );
    }
}

#[test]
fn repro_s33_bug5_fog_of_war_rejects_non_finite_reveal_and_visibility_dedups_pi_wraparound() {
    use engine_gpu_2d::ShadowSegment2d;
    use engine_gpu_2d::visibility2d::{FogOfWarGrid2d, compute_visibility_polygon_2d};

    let mut fow = FogOfWarGrid2d::new(16, 16, [0.0, 0.0], 8.0);
    fow.reveal_circle([16.0, 16.0], f32::INFINITY);
    fow.reveal_circle([f32::NAN, 16.0], 24.0);
    assert!(
        !fow.is_explored_world([4.0, 4.0]) && !fow.is_explored_world([100.0, 100.0]),
        "FogOfWarGrid2d::reveal_circle must ignore non-finite radius/center instead of wiping all cells explored"
    );

    let poly = compute_visibility_polygon_2d(
        [0.0, 0.0],
        100.0,
        &[ShadowSegment2d::new([-20.0, 0.0], [-20.0, 10.0])],
        None,
        0.0,
    );
    let first = poly.perimeter_world.first().copied().unwrap();
    let last = poly.perimeter_world.last().copied().unwrap();
    let dist_sq = (first[0] - last[0]).powi(2) + (first[1] - last[1]).powi(2);
    assert!(
        dist_sq > 1e-6,
        "closed visibility ring must deduplicate -PI/+PI wraparound seam vertex instead of emitting duplicate {first:?} and {last:?}"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D hardening tests"
)]
fn repro_s33_bug6_destruction2d_drop_all_leak_free_and_fx2d_canonical_nan_and_fifo_budget() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Art, CosmeticFxBudget2d, CosmeticFxPool2d, DamageKind2d, DestructionArtCache2d,
        FxEventContext2d, FxJournalEvent2d, Renderer2d, Renderer2dConfig,
    };

    // 1. Canonical NaN payload hashing on `FxJournalEvent2d::seed_u64`.
    let ev_nan_a = FxJournalEvent2d::Damage {
        tick: 1,
        structure: 9,
        piece: 2,
        kind: DamageKind2d::Impact,
        amount: f32::from_bits(0x7fc0_0001),
        position: [0.0, 0.0, 0.0],
        direction: [0.0, 0.0, -1.0],
        source: 3,
    };
    let ev_nan_b = FxJournalEvent2d::Damage {
        tick: 1,
        structure: 9,
        piece: 2,
        kind: DamageKind2d::Impact,
        amount: f32::from_bits(0xffc0_0042),
        position: [0.0, 0.0, 0.0],
        direction: [0.0, 0.0, -1.0],
        source: 3,
    };
    assert_eq!(
        ev_nan_a.seed_u64(),
        ev_nan_b.seed_u64(),
        "FxJournalEvent2d::seed_u64 must canonicalize NaN sign/payload bits"
    );

    // 2. `CosmeticFxPool2d::set_budget` must FIFO-evict oldest head elements (preserving newest tail),
    //    matching a pool originally configured at the smaller cap!
    let wide_budget = CosmeticFxBudget2d {
        max_cues: 8,
        max_shards: 0,
        max_dust: 0,
        max_sparks: 0,
        ..CosmeticFxBudget2d::webgl2_compat()
    };
    let narrow_budget = CosmeticFxBudget2d {
        max_cues: 2,
        max_shards: 0,
        max_dust: 0,
        max_sparks: 0,
        ..CosmeticFxBudget2d::webgl2_compat()
    };
    let mut pool_shrunk = CosmeticFxPool2d::new(wide_budget);
    let mut pool_fifo_ref = CosmeticFxPool2d::new(narrow_budget);
    let ctx = FxEventContext2d::default();
    for tick in 1..=4_u64 {
        let ev = FxJournalEvent2d::Damage {
            tick,
            structure: 1,
            piece: u32::try_from(tick).unwrap(),
            kind: DamageKind2d::Explosive,
            amount: 30.0,
            position: [tick as f32 * 2.0, 1.0, 0.0],
            direction: [1.0, 0.0, 0.0],
            source: tick,
        };
        pool_shrunk.ingest(&ev, &ctx);
        pool_fifo_ref.ingest(&ev, &ctx);
    }
    pool_shrunk.set_budget(narrow_budget);
    assert_eq!(
        pool_shrunk.state_digest_u64(),
        pool_fifo_ref.state_digest_u64(),
        "CosmeticFxPool2d::set_budget must FIFO-drain oldest head elements instead of truncating newest tail elements"
    );

    // 3. `DestructionArtCache2d::drop_all` must attempt every remaining owned slot even if an earlier slot fails!
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 16,
            height: 16,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let mut cache = DestructionArtCache2d::default();
    let art1 = Art::new(2, 2, [255, 0, 0, 255].repeat(4), [1.0, 1.0]).unwrap();
    let art2 = Art::new(2, 2, [0, 255, 0, 255].repeat(4), [1.0, 1.0]).unwrap();
    let art3 = Art::new(2, 2, [0, 0, 255, 255].repeat(4), [1.0, 1.0]).unwrap();
    let s1 = cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 1, &art1)
        .unwrap();
    let _s2 = cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 2, &art2)
        .unwrap();
    let _s3 = cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 3, &art3)
        .unwrap();
    let _white = cache
        .ensure_fallback_white_slot(&mut renderer, &mut gpu)
        .unwrap();
    // Invalidate `s1` out-of-band so `drop_all` hits a stale-slot error on one entry:
    renderer.unregister_rgba8_texture(&mut gpu, s1).unwrap();
    assert!(cache.drop_all(&mut renderer, &mut gpu).is_err());
    renderer.destroy(&mut gpu).unwrap();
    assert_eq!(
        gpu.resource_stats().textures,
        0,
        "DestructionArtCache2d::drop_all must still destroy all remaining valid owned textures on partial error"
    );
}

#[test]
fn repro_s34_bug3_autotile_incremental_chunk_ignores_out_of_bounds_high_tiles_and_digest_covers_terrain_set()
 {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        AutotileLayer2d, BLOB47_CANONICAL_MASKS, TerrainDef2d, TerrainEntry2d, TerrainGround2d,
        TerrainLayout2d, TerrainVariant2d, TilemapChunk2d, apply_terrain_changes_to_chunk_2d,
    };
    use std::collections::BTreeMap;

    let build_set = |solid: bool| {
        let mut blob_masks = BTreeMap::new();
        for m in BLOB47_CANONICAL_MASKS {
            blob_masks.insert(m, vec![TerrainVariant2d { tile: 1, weight: 1 }]);
        }
        let mut wang_masks = BTreeMap::new();
        for m in 1..=15_u8 {
            wang_masks.insert(
                m,
                vec![TerrainVariant2d {
                    tile: 51,
                    weight: 1,
                }],
            );
        }
        let mut terrains = BTreeMap::new();
        terrains.insert(
            1,
            TerrainEntry2d {
                name: "wall".to_owned(),
                priority: 2,
                layout: TerrainLayout2d::Blob47,
                ground: TerrainGround2d {
                    solid,
                    nav_cost: if solid { 0 } else { 1 },
                    surface: "stone".to_owned(),
                    footstep: None,
                    flammable: false,
                },
                masks: blob_masks,
            },
        );
        terrains.insert(
            2,
            TerrainEntry2d {
                name: "far_gravel".to_owned(),
                priority: 1,
                layout: TerrainLayout2d::WangCorners,
                ground: TerrainGround2d::default(),
                masks: wang_masks,
            },
        );
        TerrainDef2d { terrains }.compile().unwrap()
    };

    // 1. Painting tile 1 inside a 4x4-atlas chunk (`max_tile = 16`) AND tile 51 far outside `[0..4, 0..4]`
    //    must succeed incrementally just like `populate_tilemap_chunk`!
    let mut layer = AutotileLayer2d::new(build_set(true), 42);
    let changes = layer.paint([([1, 1], 1), ([100, 100], 2)]).unwrap();
    let mut chunk_full = TilemapChunk2d::new(
        [0.0, 0.0],
        [16.0, 16.0],
        4,
        4,
        4,
        4,
        TextureSlotHandle::invalid(),
    );
    let mut chunk_inc = chunk_full.clone();
    assert_eq!(layer.populate_tilemap_chunk(&mut chunk_full, [0, 0]), Ok(1));
    assert_eq!(
        apply_terrain_changes_to_chunk_2d(&mut chunk_inc, [0, 0], &changes),
        Ok(1),
        "apply_terrain_changes_to_chunk_2d must filter out-of-chunk coordinates before local max_tile validation"
    );
    assert_eq!(chunk_inc.get_tile(1, 1), chunk_full.get_tile(1, 1));

    // 2. `AutotileLayer2d::state_digest_u64` must include `TerrainSet2d` rules and `TerrainGround2d` properties!
    let mut layer_passable = AutotileLayer2d::new(build_set(false), 42);
    layer_passable
        .paint([([1, 1], 1), ([100, 100], 2)])
        .unwrap();
    assert_ne!(
        layer.state_digest_u64(),
        layer_passable.state_digest_u64(),
        "AutotileLayer2d::state_digest_u64 must reflect TerrainSet2d ground collision/rule changes"
    );
}

#[test]
fn repro_s34_bug4_post_resolve_inf_gain_fog_wrap_seam_and_post_lights_inf_bands() {
    use bytemuck::Zeroable;
    use engine_gpu_2d::{
        FOG_NOISE_2D, LightInstance2d, PostResolveUniform2d, PostViewUniform2d, post_lights_cpu_2d,
        post_resolve_cpu_2d,
    };

    let view = PostViewUniform2d {
        surface_size: [1.0, 1.0],
        px_per_logical: [1.0, 1.0],
        dst_origin: [0, 0],
        dst_size: [1, 1],
        shift: [0, 0],
        texel_upscale: 1,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [1.0, 1.0],
        _pad: [0.0, 0.0],
        globals: [0.0; 4],
    };

    // 1. Unbloomed pixel (`g = [0, 0, 0]`) with `+Inf` bloom gain must NOT suffer `0.0 * Inf = NaN -> 255` white blow-out!
    let mut resolve = PostResolveUniform2d::zeroed();
    resolve.flags = [0, 1, 0, 0];
    resolve.bloom_params = [1.0, f32::INFINITY, 0.0, 0.0];
    let out = post_resolve_cpu_2d(
        &[40, 50, 60, 255],
        [1, 1],
        &view,
        &resolve,
        Some((&[[0.0, 0.0, 0.0]], [1, 1])),
        None,
    );
    assert_eq!(
        out,
        vec![40, 50, 60, 255],
        "post_resolve_cpu_2d must not blow out unbloomed pixels to white under non-finite bloom gain"
    );

    // 2. Tileable fog noise in `post_resolve_cpu_2d` must not jump from texel 0 to texel 63 across `drift_x = 1e-7`!
    let mut noise_rgba = vec![255_u8; 64 * 4];
    noise_rgba[0..4].copy_from_slice(&[0, 0, 0, 255]);
    let mut fog_res0 = PostResolveUniform2d::zeroed();
    fog_res0.flags = [0, 0, FOG_NOISE_2D, 0];
    fog_res0.fog_color_opacity = [1.0, 1.0, 1.0, 1.0];
    fog_res0.fog_params = [0.0, 0.0, 1.0, 0.0];
    let mut fog_res_eps = fog_res0;
    fog_res_eps.fog_params = [1.0e-7, 0.0, 1.0, 0.0];
    let out_fog0 = post_resolve_cpu_2d(
        &[0, 0, 0, 255],
        [1, 1],
        &view,
        &fog_res0,
        None,
        Some((&noise_rgba, [64, 1])),
    );
    let out_fog_eps = post_resolve_cpu_2d(
        &[0, 0, 0, 255],
        [1, 1],
        &view,
        &fog_res_eps,
        None,
        Some((&noise_rgba, [64, 1])),
    );
    assert!(
        out_fog0[0].abs_diff(out_fog_eps[0]) <= 1,
        "tileable fog noise wrap must stay continuous across drift_x = 1e-7 (got fog0={out_fog0:?}, fog_eps={out_fog_eps:?})"
    );

    // 3. `post_lights_cpu_2d` must sanitize non-finite `bands` instead of corrupting lit bytes to 0!
    let mut lit_px = [100_u8, 120, 140, 255];
    let bad_light = LightInstance2d {
        center: [0.5, 0.5],
        radius: 10.0,
        bands: f32::INFINITY,
        color: [0.0, 0.0, 0.0, 1.0],
    };
    post_lights_cpu_2d(&mut lit_px, [1, 1], &view, &[bad_light]);
    assert_eq!(lit_px, [100, 120, 140, 255]);
}

#[test]
fn repro_s34_bug5_sdf_font_sanitizes_non_finite_metrics_wrap_width_pack_and_bake_spread() {
    use engine_gpu_2d::{
        Layer2d, SdfFont2d, SdfFontHandle2d, SdfGlyphQuad2d, SdfTextStyle2d,
        bake_sdf_from_alpha_mask, pack_gpu_sdf_glyph,
    };

    // 1. Single-line `measure_text_px` with `+Inf` `extra_line_spacing_px` must NOT evaluate `0.0 * Inf = NaN`!
    let dims = SdfFont2d::measure_text_px(
        "HI",
        &SdfTextStyle2d {
            extra_line_spacing_px: f32::INFINITY,
            ..SdfTextStyle2d::default()
        },
    );
    assert!(
        dims[0].is_finite() && dims[1].is_finite(),
        "measure_text_px must be finite even when extra_line_spacing_px is non-finite: {dims:?}"
    );

    // 2. `wrap_lines` with `max_width_px: Some(NaN)` must treat non-finite width as unwrapped instead of 1-char lines!
    let wrapped = SdfFont2d::wrap_lines(
        "HELLO",
        &SdfTextStyle2d {
            max_width_px: Some(f32::NAN),
            ..SdfTextStyle2d::default()
        },
    );
    assert_eq!(wrapped, vec!["HELLO".to_owned()]);

    // 3. `pack_gpu_sdf_glyph` must sanitize `NaN` `outline_width_sdf` and `softness`!
    let dummy_font: SdfFontHandle2d = serde_json::from_str("0").unwrap();
    let packed = pack_gpu_sdf_glyph(&SdfGlyphQuad2d {
        font: dummy_font,
        pos_px: [f32::NAN, 10.0],
        size_px: [f32::INFINITY, 12.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        fill_rgba: [1.0, 1.0, 1.0, 1.0],
        outline_rgba: [0.0; 4],
        shadow_rgba: [0.0; 4],
        outline_width_sdf: f32::NAN,
        shadow_offset_uv: [f32::NAN, 0.0],
        softness: f32::NAN,
        layer: Layer2d::UI,
        sort_y: 0.0,
        clip_rect_px: None,
        stable_id: 1,
    });
    assert!(packed.pos_size.iter().all(|v| v.is_finite()));
    assert!(packed.params.iter().all(|v| v.is_finite()));

    // 4. `bake_sdf_from_alpha_mask` with `+Inf` `spread_px` must preserve interior > 128 vs exterior < 128!
    let mask = [
        0, 0, 0, 0, //
        0, 255, 255, 0, //
        0, 255, 255, 0, //
        0, 0, 0, 0,
    ];
    let baked = bake_sdf_from_alpha_mask(4, 4, &mask, f32::INFINITY);
    let outside_r = baked[0];
    let inside_r = baked[(4 + 1) * 4];
    assert!(
        inside_r > 128 && outside_r < 128,
        "bake_sdf_from_alpha_mask must sanitize non-finite spread_px (got inside={inside_r}, outside={outside_r})"
    );
}

#[test]
fn repro_s34_bug6_bloom_post_cpu_contact_radius_floor_dof_round_ties_even_and_bloom_size_caps() {
    use engine_gpu_2d::{
        GroundFocus2d, PostContact2d, bloom_blur_cpu_2d, bloom_bright_cpu_2d,
        post_contact_shadows_cpu_2d, post_ground_focus_dof_cpu_2d,
    };

    // 1. Sub-`1e-6` valid contact radius must apply the WGSL `1e-6` divisor floor (darkening to ~65 instead of 255)!
    let mut px = [255_u8, 255, 255, 255];
    let c = PostContact2d {
        center: [0.5 - 0.5e-6, 0.5],
        radius: [1.0e-9, 1.0e-9],
    };
    let dx_expected = (0.5_f32 - c.center[0]) / 1.0e-6_f32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let expected_byte = ((dx_expected * dx_expected) * 255.0 + 0.5) as u8;
    post_contact_shadows_cpu_2d(&mut px, [1, 1], [0, 0, 1, 1], &[c], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        px,
        [expected_byte, expected_byte, expected_byte, 255],
        "post_contact_shadows_cpu_2d must match WGSL max(e.zw, 1e-6) radius floor"
    );

    // 2. `post_ground_focus_dof_cpu_2d` must use WGSL `round_ties_even()` (`0.5 -> 0`, untouched)!
    let mut dof_img = vec![255_u8, 0, 0, 255, 0, 0, 255, 255];
    post_ground_focus_dof_cpu_2d(
        &mut dof_img,
        [1, 2],
        [0, 0, 1, 2],
        GroundFocus2d {
            center_y: 0.75,
            half_width: 0.25,
            max_radius_px: 2.0,
        },
    );
    assert_eq!(
        &dof_img[0..4],
        &[255, 0, 0, 255],
        "post_ground_focus_dof_cpu_2d must use round_ties_even() matching WGSL round(0.5) == 0"
    );

    // 3. Zero-dimension and oversized (`65536x65536`) CPU bloom pyramids must reject cleanly without OOM!
    assert!(
        bloom_blur_cpu_2d(&[[1.0; 3]], &[[1, 1], [0, 4]], 2.0, 0.5625, false).is_empty(),
        "bloom_blur_cpu_2d must reject zero-dimension pyramid levels"
    );
    assert!(
        bloom_bright_cpu_2d([65_536, 65_536], 1, [0, 0], 0.8, |_| None).is_empty(),
        "bloom_bright_cpu_2d must enforce a safe policy cap instead of allocating 51.5 GiB"
    );
    assert!(
        bloom_blur_cpu_2d(&[[0.0; 3]], &[[1, 1], [65_536, 65_536]], 2.0, 0.5625, false).is_empty(),
        "bloom_blur_cpu_2d must enforce a safe policy cap instead of allocating 51.5 GiB"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D hardening regressions"
)]
fn repro_s35_bug3_fit_occlusion_map_rejects_non_finite_clamps_neg_height_and_skips_nan_caster_parts()
 {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        IRect2d, LightProxy2d, LightingSettings2d, LookQuality2d, OcclusionFrame2d,
        OcclusionMap2dPass, PartShape2d, ProxyCasterInput2d, ProxyMask2dPass, ProxyMaskFrame2d,
        ProxyPart2d, ShadowSettings2d, fit_occlusion_map_2d,
    };

    let view = IRect2d::new(0, 0, 64, 64);
    // 1. `+Inf` / `NaN` offset or `NaN` receiver_height must return `None` instead of `Some((view, [NaN, 0.0], true))`!
    assert_eq!(
        fit_occlusion_map_2d(view, 16.0, [f32::INFINITY, 0.0], 128),
        None
    );
    assert_eq!(fit_occlusion_map_2d(view, f64::NAN, [0.5, 0.5], 128), None);
    // 2. Negative `receiver_height` must clamp to `>= 0.0` so the fitted rect never shrinks smaller than `view`!
    let (shrunk_rect, _, _) = fit_occlusion_map_2d(view, -40.0, [0.0, 1.0], 128).unwrap();
    assert!(
        shrunk_rect.x0 <= view.x0
            && shrunk_rect.y0 <= view.y0
            && shrunk_rect.x1 >= view.x1
            && shrunk_rect.y1 >= view.y1,
        "fitted occlusion rect {shrunk_rect:?} must always enclose view {view:?}"
    );

    // 3. `OcclusionMap2dPass` & `ProxyMask2dPass` must skip non-finite/invalid `PartShape2d` parts and sanitize `NaN` direction!
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let tex = gpu
        .create_texture(&TextureDesc {
            label: "s35_occ_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(tex, &[255, 255, 255, 255]).unwrap();
    let mut occ_pass = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let mut pm_pass = ProxyMask2dPass::new(&mut gpu, 16, 16).unwrap();

    let bad_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-4.0, -4.0, f32::NAN],
        max: [4.0, 4.0, 8.0],
    })]);
    let casters = [ProxyCasterInput2d::rgba_proxy(
        1,
        tex,
        [1, 1],
        [0.0, 0.0],
        [8.0, 8.0],
        bad_proxy,
    )];
    let mut enc = gpu.create_encoder("s35_occ_enc");
    let occ_stats = occ_pass
        .prepare_and_encode(
            &mut gpu,
            &mut enc,
            &OcclusionFrame2d {
                view_rect: IRect2d::new(0, 0, 16, 16),
                art_zoom: 1,
                quality: LookQuality2d::Medium,
                lights: [Some((1, [0.25, 0.25])), None],
                extra_receiver_and_caster_height: 0.0,
                lighting_settings: &LightingSettings2d::default(),
                shadow_settings: &ShadowSettings2d::default(),
                sprites: &casters,
                oblique_meshes: &[],
            },
        )
        .unwrap();
    assert_eq!(
        occ_stats.part_instances, 0,
        "invalid/NaN PartShape2d must be skipped before uploading ProxyInstance2d"
    );
    let pm_stats = pm_pass
        .encode(
            &mut gpu,
            &mut enc,
            &ProxyMaskFrame2d {
                target_size: [16, 16],
                target_origin_texels: [0, 0],
                art_zoom: 1,
                density: 1,
                direction: Some([f32::NAN, 0.0]),
                contact_strength: 1.0,
                shadow_bias_px: 0.5,
                shadow_settings: &ShadowSettings2d::default(),
                casters: &casters,
            },
        )
        .unwrap();
    assert_eq!(pm_stats.part_instances, 0);
    gpu.try_submit(enc).unwrap();

    pm_pass.destroy(&mut gpu);
    occ_pass.destroy(&mut gpu);
    gpu.destroy_texture(tex).unwrap();
}

#[test]
fn repro_s35_bug4_shade_painted_art_never_blows_out_to_white_on_zero_ao_reach_zero_den_or_neg1_wrap()
 {
    use engine_gpu_2d::{
        DirectionalRigLight2d, LightingSettings2d, PaintedLightingRig2d, ReferenceRig2d, ShadeIn2d,
        SkyRig2d, shade_painted_art_2d, shade_painted_art_with_margins_2d, srgb_encode_2d,
    };

    assert_eq!(
        srgb_encode_2d(f32::NAN),
        0,
        "srgb_encode_2d(NaN) must return 0 rather than 255 white blow-out"
    );

    let sun = DirectionalRigLight2d {
        l: [0.0, 0.0, 1.0],
        d: [0.0, 0.0],
        ci: [0.8, 0.8, 0.8],
    };
    let sky = SkyRig2d {
        sky: [0.2, 0.2, 0.2],
        bounce: [0.05, 0.05, 0.05],
    };
    let rig = PaintedLightingRig2d {
        lights: vec![sun],
        sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: true,
        reference: ReferenceRig2d {
            lights: vec![sun],
            sky,
        },
    };
    let mut settings = LightingSettings2d::default();
    settings.ao.reach = 0.0;
    settings.ao.strength = 0.0;

    let inp = ShadeIn2d {
        albedo: [40, 60, 80],
        n: [0.0, 0.0, 1.0],
        p: [0.0, 0.0, 0.0],
        h: 0.0,
        vis: &[1.0],
        ao_contact: false,
        wrap: 0.0,
        emissive: 0.0,
        floor: 0.0,
        relative: true,
        tint_unit: None,
    };
    let out = shade_painted_art_2d(&inp, &rig, &[], &settings);
    assert!(
        out.passthrough
            && out.out == [40, 60, 80]
            && out.ao_t == 0.0
            && out.lin.iter().all(|v| v.is_finite()),
        "ao.reach == 0.0 at h == 0.0 must preserve painted art passthrough instead of 0/0=NaN->[255,255,255]: {out:?}"
    );
    let marg = shade_painted_art_with_margins_2d(&inp, &rig, &[], &[], &settings);
    assert_eq!(marg.shade.out, [40, 60, 80]);

    // Zero reference channel (`er[2] == 0.0` with `e[2] == 0.0`) and `wrap = -1.0` must also stay finite!
    let mono_sun = DirectionalRigLight2d {
        ci: [1.0, 0.5, 0.0],
        ..sun
    };
    let mono_sky = SkyRig2d {
        sky: [0.0; 3],
        bounce: [0.0; 3],
    };
    let mono_rig = PaintedLightingRig2d {
        lights: vec![mono_sun],
        sky: mono_sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: false,
        reference: ReferenceRig2d {
            lights: vec![mono_sun],
            sky: mono_sky,
        },
    };
    let inp_wrap = ShadeIn2d { wrap: -1.0, ..inp };
    let mono_out = shade_painted_art_2d(&inp_wrap, &mono_rig, &[], &settings);
    assert!(
        mono_out.lin.iter().all(|v| v.is_finite()) && mono_out.out[2] == 0,
        "zero blue reference channel and wrap=-1.0 must produce finite 0 blue instead of NaN->255: {mono_out:?}"
    );
    let mono_marg = shade_painted_art_with_margins_2d(&inp_wrap, &mono_rig, &[], &[], &settings);
    assert!(mono_marg.shade.lin.iter().all(|v| v.is_finite()) && mono_marg.shade.out[2] == 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D hardening regressions"
)]
fn repro_s35_bug5_material_library2d_complete_digest_source_rect_bounds_and_no_scratch_alloc_on_err()
 {
    use std::collections::BTreeMap;

    use engine_gpu::{
        GpuDevice, GpuError, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{MaterialBlend2d, MaterialDef, MaterialLibrary2d, MaterialStage2d};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut lib_a = MaterialLibrary2d::new(&mut gpu).unwrap();
    let mut lib_b = MaterialLibrary2d::new(&mut gpu).unwrap();

    // 1. Calling `apply_post_material` with an unregistered ID must NOT allocate a GPU `scratch_tex`!
    let target_16 = gpu
        .create_texture(&TextureDesc {
            label: "s35_mat_target".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let tex_count_before = gpu.resource_stats().textures;
    assert!(
        lib_a
            .apply_post_material(&mut gpu, "missing_mat", &BTreeMap::new(), target_16, None)
            .is_err()
    );
    assert_eq!(
        gpu.resource_stats().textures,
        tex_count_before,
        "rejected apply_post_material call must not allocate scratch_tex before validation"
    );

    // 2. `state_digest_u64` must differentiate `Stage`, `Blend`, and WGSL shader source even at the same ID & revision!
    let wgsl_post = r#"
        fn material_fragment(_px: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
            return base;
        }
    "#;
    let wgsl_post_alt = r#"
        fn material_fragment(_px: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
            return vec4<f32>(1.0 - base.rgb, base.a);
        }
    "#;
    lib_a
        .register(
            &mut gpu,
            MaterialDef {
                id: "fx".to_owned(),
                shader: "fx.wgsl".to_owned(),
                stage: MaterialStage2d::PostFog,
                blend: MaterialBlend2d::Replace,
                vertex_hook: false,
                uniforms: Vec::new(),
                textures: Vec::new(),
            },
            wgsl_post,
            &[],
        )
        .unwrap();
    lib_b
        .register(
            &mut gpu,
            MaterialDef {
                id: "fx".to_owned(),
                shader: "fx.wgsl".to_owned(),
                stage: MaterialStage2d::PostBloom,
                blend: MaterialBlend2d::Add,
                vertex_hook: false,
                uniforms: Vec::new(),
                textures: Vec::new(),
            },
            wgsl_post_alt,
            &[],
        )
        .unwrap();
    assert_ne!(
        lib_a.state_digest_u64(),
        lib_b.state_digest_u64(),
        "MaterialLibrary2d::state_digest_u64 must hash Stage, Blend, schema, and WGSL source"
    );

    // 3. `shade_surface_frame` must reject `source_rect_px` exceeding `source_tex` dimensions!
    lib_a
        .register(
            &mut gpu,
            MaterialDef {
                id: "surf".to_owned(),
                shader: "surf.wgsl".to_owned(),
                stage: MaterialStage2d::Surface,
                blend: MaterialBlend2d::Replace,
                vertex_hook: false,
                uniforms: Vec::new(),
                textures: Vec::new(),
            },
            wgsl_post,
            &[],
        )
        .unwrap();
    let src_8 = gpu
        .create_texture(&TextureDesc {
            label: "s35_mat_src8".to_owned(),
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let res_oob = lib_a.shade_surface_frame(
        &mut gpu,
        "surf",
        &BTreeMap::new(),
        src_8,
        None,
        None,
        [6, 6, 4, 4], // 6 + 4 = 10 > 8!
        [0, 0],
        target_16,
    );
    assert!(
        matches!(
            res_oob,
            Err(GpuError::InvalidDescriptor {
                field: "source_rect_px",
                ..
            })
        ),
        "shade_surface_frame must reject source_rect_px exceeding source_tex bounds, got {res_oob:?}"
    );

    lib_a.destroy(&mut gpu).unwrap();
    lib_b.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(src_8).unwrap();
    gpu.destroy_texture(target_16).unwrap();
}

#[test]
fn repro_s35_bug6_nine_slice_preserves_borders_at_1e8_sanitizes_tint_and_png_enforces_chunk_rules()
{
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        IndexedImage2d, NineSlice2d, Palette2d, decode_indexed_png_2d, encode_indexed_png_2d,
    };

    // 1. `NineSlice2d::emit_sprites` at `pos_px = [1.0e8, 20.0]` must emit all 9 cells without ULP cancellation
    //    AND sanitize non-finite `tint`!
    let tex_slot: TextureSlotHandle =
        serde_json::from_str(r#"{"index":1,"generation":1}"#).unwrap();
    let mut ns = NineSlice2d::new(tex_slot, [16, 16], [3, 3, 3, 3]);
    ns.tint = [f32::NAN, 1.0, f32::INFINITY, 1.0];
    let mut out = Vec::new();
    let count = ns.emit_sprites([1.0e8, 20.0], [100.0, 40.0], 1, &mut out);
    assert_eq!(
        count, 9,
        "NineSlice2d::emit_sprites must preserve all 9 corner/edge/center quads at large coordinates"
    );
    assert!(
        out.iter().all(|sp| sp.tint.iter().all(|c| c.is_finite())
            && sp.size_px[0] > 0.0
            && sp.size_px[1] > 0.0),
        "NineSlice2d::emit_sprites must sanitize non-finite tint channels"
    );

    // 2. `decode_indexed_png_2d` must reject unknown critical chunks (uppercase first letter, e.g. `FOOB`),
    //    `PLTE` on `color_type == 0` greyscale PNGs, `tRNS` before `PLTE`, and non-consecutive split `IDAT`s!
    let crc32 = |chunk_type: &[u8; 4], payload: &[u8]| -> u32 {
        let mut c: u32 = 0xffff_ffff;
        for &b in chunk_type.iter().chain(payload.iter()) {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0xedb8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    };
    let make_chunk = |ctype: &[u8; 4], payload: &[u8]| -> Vec<u8> {
        let mut v = Vec::with_capacity(12 + payload.len());
        v.extend_from_slice(&(u32::try_from(payload.len()).unwrap()).to_be_bytes());
        v.extend_from_slice(ctype);
        v.extend_from_slice(payload);
        v.extend_from_slice(&crc32(ctype, payload).to_be_bytes());
        v
    };

    let gray_img = IndexedImage2d {
        width: 2,
        height: 2,
        indices: vec![0, 1, 2, 3],
    };
    let base_gray = encode_indexed_png_2d(&gray_img, 8, None).unwrap();
    // Insert unknown critical chunk `FOOB` right before the trailing 12-byte `IEND`:
    let mut with_foob = base_gray[..base_gray.len() - 12].to_vec();
    with_foob.extend_from_slice(&make_chunk(b"FOOB", &[1, 2, 3, 4]));
    with_foob.extend_from_slice(&base_gray[base_gray.len() - 12..]);
    assert!(
        decode_indexed_png_2d(&with_foob).is_err(),
        "PNG decoder must reject unknown critical chunk `FOOB`"
    );

    // Insert `PLTE` right after `IHDR` (offset `8 + 25 = 33`) on a `color_type == 0` greyscale PNG:
    let mut gray_with_plte = base_gray[..33].to_vec();
    gray_with_plte.extend_from_slice(&make_chunk(b"PLTE", &[0, 0, 0, 255, 255, 255]));
    gray_with_plte.extend_from_slice(&base_gray[33..]);
    assert!(
        decode_indexed_png_2d(&gray_with_plte).is_err(),
        "PNG decoder must reject PLTE chunk on color_type == 0 greyscale image"
    );

    // Insert `tRNS` BEFORE `PLTE` on `color_type == 3` indexed PNG:
    let pal = Palette2d {
        entries: vec![[0, 0, 0, 255], [255, 0, 0, 255]],
    };
    let idx_img = IndexedImage2d {
        width: 2,
        height: 1,
        indices: vec![0, 1],
    };
    let base_idx = encode_indexed_png_2d(&idx_img, 8, Some(&pal)).unwrap();
    let mut trns_before_plte = base_idx[..33].to_vec();
    trns_before_plte.extend_from_slice(&make_chunk(b"tRNS", &[128]));
    trns_before_plte.extend_from_slice(&base_idx[33..]);
    assert!(
        decode_indexed_png_2d(&trns_before_plte).is_err(),
        "PNG decoder must reject tRNS chunk appearing before PLTE on color_type == 3"
    );
}

#[test]
fn repro_s36_bug3_water2d_and_particle_pool2d_state_digests_include_authored_fields() {
    use engine_gpu_2d::{ParticleEmitterConfig2d, ParticlePool2d, Water2dRegion};

    let w_a = Water2dRegion {
        time_sec: 2.0,
        wave_speed: 3.0,
        ..Water2dRegion::default()
    };
    let w_b = Water2dRegion {
        time_sec: 6.0,
        wave_speed: 1.0,
        ..Water2dRegion::default()
    };
    assert_ne!(
        w_a.state_digest_u64(),
        w_b.state_digest_u64(),
        "Water2dRegion::state_digest_u64 must distinguish authored (time_sec, wave_speed) pairs with equal product"
    );

    let w_nan = Water2dRegion {
        pos_px: [f32::NAN, 50.0],
        ..Water2dRegion::default()
    };
    let w_zero = Water2dRegion {
        pos_px: [0.0, 50.0],
        ..Water2dRegion::default()
    };
    assert_ne!(
        w_nan.state_digest_u64(),
        w_zero.state_digest_u64(),
        "Water2dRegion::state_digest_u64 must distinguish NaN pos_px from 0.0"
    );

    let p_down = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            gravity_px_per_tick2: [0.0, 0.5],
            ..ParticleEmitterConfig2d::default()
        },
        32,
        7,
    );
    let p_up = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            gravity_px_per_tick2: [0.0, -0.5],
            ..ParticleEmitterConfig2d::default()
        },
        32,
        7,
    );
    assert_ne!(
        p_down.state_digest_u64(),
        p_up.state_digest_u64(),
        "ParticlePool2d::state_digest_u64 must include ParticleEmitterConfig2d"
    );
}

#[test]
fn repro_s36_bug4_camera2d_sub_texel_margin_precision_overflow_and_world_space_sanitization() {
    use engine_gpu_2d::Camera2d;
    use engine_gpu_2d::world_space::{
        from_shadow_screen_angle_2d, light_direction_2d, quat_xyh_to_yup_2d, quat_yup_to_xyh_2d,
    };

    // 1. Huge center * density must not overflow `origin_inv_size` to `+Inf`!
    let cam_hi = Camera2d {
        center: [2.0e38, 0.0],
        viewport_px: [160, 90],
        snap_to_texels: true,
    };
    let (u_hi, frac_hi) = cam_hi.to_uniform_sub_texel_margin_with_density(2);
    assert!(
        u_hi.origin_inv_size.iter().all(|v| v.is_finite()) && frac_hi.iter().all(|v| v.is_finite()),
        "to_uniform_sub_texel_margin_with_density must stay finite on huge camera centers: {u_hi:?} {frac_hi:?}"
    );

    // 2. Exact `f32` `center = 2_000_000.5` at `scene_density = 13` (`raw_x = 25_998_966.5` where `f32` ULP is `2.0`)
    //    must preserve `sub_texel_frac == 0.5` via `f64` split instead of rounding `raw_x` to `25_998_966.0` (`frac = 0.0`)!
    let cam_hi_density = Camera2d {
        center: [2_000_000.5, 45.0],
        viewport_px: [160, 90],
        snap_to_texels: true,
    };
    let (_, frac_hi_density) = cam_hi_density.to_uniform_sub_texel_margin_with_density(13);
    assert!(
        (frac_hi_density[0] - 0.5).abs() < 1e-5,
        "to_uniform_sub_texel_margin_with_density must preserve sub_texel_frac=0.5 at raw_x=2.6e7 via f64, got {}",
        frac_hi_density[0]
    );

    // 3. `screen_to_world` / `world_to_screen` must sanitize non-finite/overflowing inputs.
    let w_pt = cam_hi.screen_to_world([f32::NAN, f32::INFINITY], [160, 90]);
    let s_pt = cam_hi.world_to_screen([-2.0e38, f32::NAN], [160, 90]);
    assert!(w_pt.iter().all(|v| v.is_finite()) && s_pt.iter().all(|v| v.is_finite()));

    // 4. `world_space` light directions sanitize non-finite angles and quaternion conjugation avoids `-0.0`.
    let d1 = light_direction_2d(f32::NAN, 45.0);
    let d2 = from_shadow_screen_angle_2d(f32::INFINITY, f32::NAN);
    assert!(
        d1.iter().all(|v| v.is_finite()) && d2.iter().all(|v| v.is_finite()),
        "light_direction_2d / from_shadow_screen_angle_2d must return finite unit vectors on NaN/Inf angles: {d1:?} {d2:?}"
    );
    let q_yup = quat_xyh_to_yup_2d([0.0, 0.0, 0.0, 1.0]);
    let q_xyh = quat_yup_to_xyh_2d([0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        q_yup[0].to_bits(),
        0,
        "quat_xyh_to_yup_2d must not emit -0.0"
    );
    assert_eq!(
        q_xyh[0].to_bits(),
        0,
        "quat_yup_to_xyh_2d must not emit -0.0"
    );
}

#[test]
fn repro_s36_bug5_mesh2d_builders_sanitize_wide_angles_nan_vertices_and_sort_y_overflow() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{Layer2d, Mesh2d};

    let gauge = Mesh2d::radial_arc_gauge(
        [80.0, 45.0],
        10.0,
        20.0,
        -2.0e38,
        2.0e38,
        8,
        [0.2, 0.5, 1.0, 1.0],
        [f32::INFINITY, 0.5, 1.0, 1.0],
        Layer2d::UI,
    );
    assert!(
        gauge.sort_y.is_finite()
            && gauge.vertices.iter().all(|v| {
                v.pos_px.iter().all(|x| x.is_finite())
                    && v.uv.iter().all(|x| x.is_finite())
                    && v.color.iter().all(|x| x.is_finite())
            }),
        "Mesh2d::radial_arc_gauge must emit strictly finite vertices on wide angles & Inf colors"
    );

    let poly = Mesh2d::solid_polygon(
        &[[f32::NAN, 0.0], [10.0, 0.0], [10.0, 10.0]],
        [1.0, 0.0, 0.0, 1.0],
        Layer2d::ACTORS,
    );
    assert!(
        poly.sort_y.is_finite()
            && poly
                .vertices
                .iter()
                .all(|v| v.pos_px.iter().all(|x| x.is_finite())
                    && v.color.iter().all(|x| x.is_finite())),
        "Mesh2d::solid_polygon must sanitize NaN input coordinates instead of poisoning centroid/sort_y"
    );

    let quad = Mesh2d::textured_quad_deformed(
        [[0.0, 1.0e38]; 4],
        [[0.0, 0.0]; 4],
        [[1.0; 4]; 4],
        TextureSlotHandle::invalid(),
        Layer2d::ACTORS,
    );
    assert!(
        quad.sort_y.is_finite() && (quad.sort_y - 1.0e38).abs() < 1.0e32,
        "Mesh2d::textured_quad_deformed must compute sort_y in f64 without overflowing to +Inf: {}",
        quad.sort_y
    );
}

#[test]
fn repro_s36_bug6_vector_shape2d_cpu_gpu_parity_on_inf_and_spritesheet2d_uv_bounds() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{SpriteSheet2d, VectorShape2d};

    let shape = VectorShape2d::circle([10.0, 10.0], 8.0, [1.0; 4]).with_rotation(f32::INFINITY);
    assert!(
        shape.contains_point([10.0, 10.0]),
        "VectorShape2d::contains_point must sanitize Inf rotation_rad to 0.0 matching GPU pack_gpu_sdf_shape"
    );
    assert!(
        (shape.signed_distance_px([10.0, 10.0]) - (-8.0)).abs() < 1e-4,
        "VectorShape2d::signed_distance_px at circle center must be -8.0 even with Inf rotation_rad"
    );
    let inf_stroke =
        VectorShape2d::circle([10.0, 10.0], 8.0, [1.0; 4]).with_stroke(f32::INFINITY, [1.0; 4]);
    assert!(
        !inf_stroke.contains_point([99_999.0, 99_999.0]),
        "VectorShape2d::contains_point must clamp non-finite stroke_width_px matching GPU pack_gpu_sdf_shape"
    );

    let cap = VectorShape2d::capsule([2.0e38, 0.0], [2.0e38, 0.0], 4.0, [1.0; 4]);
    assert!(
        cap.center_px.iter().all(|v| v.is_finite())
            && cap.half_extents_px.iter().all(|v| v.is_finite()),
        "VectorShape2d::capsule must compute midpoint/length in f64 without overflowing to +Inf: {cap:?}"
    );

    let sheet = SpriteSheet2d::from_grid(TextureSlotHandle::invalid(), [2, 2], 4, 4);
    let uv3 = sheet.frame_uv(3);
    assert!(
        uv3.iter().all(|&u| (0.0..=1.0).contains(&u)) && uv3[0] <= uv3[2] && uv3[1] <= uv3[3],
        "SpriteSheet2d::frame_uv must never emit out-of-atlas UVs > 1.0 when grid cols/rows exceed tex_size_px: {uv3:?}"
    );
}

#[test]
fn repro_s37_bug3_skinned_mesh2d_miniature_rest_bone_inverse_and_nan_inf_sanitization() {
    use engine_gpu_2d::{Bone2d, BoneTransform2d, Layer2d, MeshCage2d, Rig2d, SkinnedMesh2d};

    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "mini".to_owned(),
            parent: None,
            length_px: 1.0,
            rest_local: BoneTransform2d {
                pos_px: [10.0, 0.0],
                rotation_rad: 0.0,
                scale: [1.0e-5, 1.0e-5],
            },
        }],
        attachments: Vec::new(),
    };
    let mut sm = SkinnedMesh2d::from_grid(
        "part",
        1,
        1,
        [10.0, 0.0],
        [2.0, 2.0],
        [-2.0e38, 0.0, 2.0e38, 1.0],
        None,
        Layer2d::ACTORS,
    );
    assert!(
        sm.vertices
            .iter()
            .all(|v| v.uv.iter().all(|u| u.is_finite())),
        "SkinnedMesh2d::from_grid must not emit NaN/Inf UVs on wide finite uv_rect"
    );
    sm.bake_inverse_bind_poses(&rig);
    sm.sort_y_offset = 2.0e38;
    let deformed = sm.deform(&rig, &rig.rest_pose(), [0.0, 0.0], false, None, 2.0e38);
    assert!(
        (deformed.vertices[0].pos_px[0] - 10.0).abs() < 1e-3,
        "miniature 1e-5 rest-bone inverse bind pose must preserve bind vertex at x=10.0, got {:?}",
        deformed.vertices[0].pos_px
    );
    assert!(
        deformed.sort_y.is_finite(),
        "SkinnedMesh2d::deform must clamp sort_y in f64 instead of overflowing to +Inf"
    );

    let mut cage = MeshCage2d::new(1, 1, [0.0, 0.0], [10.0, 10.0]);
    cage.set_offset(0, 0, [-2.0e38, 0.0]);
    cage.set_offset(1, 0, [2.0e38, 0.0]);
    let disp = cage.sample_displacement([0.0, 0.0]);
    assert!(
        disp.iter().all(|v| v.is_finite()),
        "MeshCage2d::sample_displacement must not emit 0 * Inf = NaN at cage boundary: {disp:?}"
    );
}

#[test]
fn repro_s37_bug4_build_caster_shadow_2d_preserves_1e8_row_offsets_and_guards_wide_contact_overflow()
 {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        OpaqueBounds2d, ShadowCaster2d, ShadowSettings2d, Sprite2d, SpriteShadowCaster2d,
        build_caster_shadow_2d,
    };

    let sp_near = Sprite2d::new(TextureSlotHandle::invalid(), [0.0, 20.0], [16.0, 16.0]);
    let sp_far = Sprite2d::new(TextureSlotHandle::invalid(), [1.0e8, 20.0], [16.0, 16.0]);
    let bounds = Some(OpaqueBounds2d {
        min_px: [3, 0],
        max_px: [13, 16],
    });
    let no_pad_settings = ShadowSettings2d {
        contact_pad_x: 0.0,
        ..ShadowSettings2d::enabled_default()
    };
    let sh_near = build_caster_shadow_2d(
        &SpriteShadowCaster2d::new(sp_near, [16, 16], ShadowCaster2d::default())
            .with_opaque_bounds(bounds),
        &no_pad_settings,
    );
    let sh_far = build_caster_shadow_2d(
        &SpriteShadowCaster2d::new(sp_far, [16, 16], ShadowCaster2d::default())
            .with_opaque_bounds(bounds),
        &no_pad_settings,
    );
    assert!(
        !sh_far.contact.is_empty()
            && sh_far.contact[0].origin_px[0]
                != sh_far.contact[sh_far.contact.len() / 2].origin_px[0]
            && ((f64::from(sh_far.contact[0].origin_px[0]) - 1.0e8)
                - f64::from(sh_near.contact[0].origin_px[0]))
            .abs()
                <= 8.0,
        "build_caster_shadow_2d at 1e8 must compute Pillow contact row offsets in f64 before f32 output: {:?}",
        sh_far.contact
    );

    let wide_caster = SpriteShadowCaster2d::new(
        sp_near,
        [16, 16],
        ShadowCaster2d::contact_only().with_contact_size(Some(2.0e38), Some(4.0)),
    );
    let wide_settings = ShadowSettings2d {
        contact_pad_x: 2.0e38,
        ..ShadowSettings2d::enabled_default()
    };
    let sh_wide = build_caster_shadow_2d(&wide_caster, &wide_settings);
    assert!(
        sh_wide
            .contact
            .iter()
            .all(|q| q.origin_px.iter().all(|v| v.is_finite())
                && q.width_px.is_finite()
                && q.height_px.is_finite()),
        "build_caster_shadow_2d must never emit -Inf/NaN contact quad origins: {:?}",
        sh_wide.contact
    );
}

#[test]
fn repro_s37_bug5_fog_of_war_grid2d_f64_circle_reveal_and_wide_coordinate_queries() {
    use engine_gpu_2d::FogOfWarGrid2d;

    let mut distant_grid = FogOfWarGrid2d::new(4, 4, [1.0e20, 1.0e20], 10.0);
    distant_grid.reveal_circle([0.0, 0.0], 2.0e19);
    assert_eq!(
        distant_grid.to_rgba8()[0],
        0,
        "FogOfWarGrid2d::reveal_circle must not falsely reveal out-of-range distant cells via f32 +Inf <= +Inf"
    );

    let mut wide_grid = FogOfWarGrid2d::new(4, 2, [-2.0e38, 0.0], 2.0e38);
    wide_grid.reveal_circle([1.0e38, 1.0e38], 1.5e38);
    assert!(
        wide_grid.is_explored_world([1.0e38, 1.0e38]),
        "FogOfWarGrid2d::is_explored_world must evaluate cell coordinates in f64 without overflowing f32"
    );
    assert!(
        wide_grid.world_size_px().iter().all(|v| v.is_finite()),
        "FogOfWarGrid2d::world_size_px must clamp finite products instead of overflowing to +Inf"
    );
}

#[test]
fn repro_s37_bug6_distortion_and_weather_authored_state_digests_and_color_lut2d_cube_parser() {
    use engine_gpu_2d::{ColorLut2d, Distortion2d, Weather2dSettings};

    let d0 = Distortion2d::vortex_swirl([10.0, 10.0], 20.0, 5.0, 0.0);
    let d3600 = Distortion2d::vortex_swirl([10.0, 10.0], 20.0, 5.0, 3600.0);
    assert_ne!(
        d0.state_digest_u64(),
        d3600.state_digest_u64(),
        "Distortion2d::state_digest_u64 must hash authored time_secs directly without 3600s modulo collision"
    );

    let w0 = Weather2dSettings::rain_storm(0.0);
    let w3600 = Weather2dSettings::rain_storm(3600.0);
    assert_ne!(
        w0.state_digest_u64(),
        w3600.state_digest_u64(),
        "Weather2dSettings::state_digest_u64 must hash authored time_secs directly without 3600s modulo collision"
    );

    let lut = ColorLut2d::from_rgb_fn("Cinema #1", |rgb| rgb);
    let reparsed = ColorLut2d::parse_cube(lut.encode_cube().as_bytes()).unwrap();
    assert_eq!(reparsed.title(), "Cinema #1");
    assert_eq!(reparsed.state_digest_u64(), lut.state_digest_u64());

    let bad_cube_order = b"0.0 0.0 0.0\n1.0 0.0 0.0\nLUT_3D_SIZE 2\n0.0 1.0 0.0\n1.0 1.0 0.0\n0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n";
    assert!(
        ColorLut2d::parse_cube(bad_cube_order).is_err(),
        "ColorLut2d::parse_cube must reject RGB data rows appearing before LUT_3D_SIZE"
    );
    let header_after_data = b"LUT_3D_SIZE 2\n0.0 0.0 0.0\nDOMAIN_MAX 2.0 2.0 2.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n";
    assert!(
        ColorLut2d::parse_cube(header_after_data).is_err(),
        "ColorLut2d::parse_cube must reject header directives after RGB table data begins"
    );
}

#[test]
fn repro_s38_bug3_spline_terrain_f64_column_stepping_and_non_finite_sample_filtering() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Layer2d, SplineSample2d, SplineTerrainStyle2d, emit_spline_terrain_sprites,
    };

    let samples_far = [
        SplineSample2d {
            pos_px: [20_000_000.0, 10.0],
            tangent: [1.0, 0.0],
            normal: [0.0, -1.0],
            arc_length_px: 0.0,
        },
        SplineSample2d {
            pos_px: [20_000_016.0, 10.0],
            tangent: [1.0, 0.0],
            normal: [0.0, -1.0],
            arc_length_px: 16.0,
        },
    ];
    let style = SplineTerrainStyle2d {
        fill_texture: TextureSlotHandle::invalid(),
        cap_texture: TextureSlotHandle::invalid(),
        fill_column_width_px: 1.0,
        fill_bottom_y_px: 40.0,
        cap_thickness_px: 3.0,
        fill_tint: [1.0; 4],
        cap_tint: [1.0; 4],
        layer: Layer2d::ACTORS,
        sort_y: 0.0,
    };
    let mut out = Vec::new();
    emit_spline_terrain_sprites(&samples_far, &style, 1, &mut out);
    assert!(
        (16..=20).contains(&out.len()),
        "expected 16 fill + 1 cap sprites at 2e7 px without f32 x += col_w stall, got {}",
        out.len()
    );

    let samples_with_trailing_inf = [
        samples_far[0],
        samples_far[1],
        SplineSample2d {
            pos_px: [f32::INFINITY, 10.0],
            tangent: [1.0, 0.0],
            normal: [0.0, -1.0],
            arc_length_px: 32.0,
        },
    ];
    let mut out_inf = Vec::new();
    emit_spline_terrain_sprites(&samples_with_trailing_inf, &style, 1, &mut out_inf);
    assert!(
        out_inf.len() >= 16,
        "trailing non-finite SplineSample2d must not drop subsurface fill on valid finite segments, got {}",
        out_inf.len()
    );
}

#[test]
fn repro_s38_bug4_pixel_font2d_consistent_scale_cap_non_negative_height_and_finite_sprite_colors() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{PixelFont2d, TextAlign2d, TextStyle2d};

    let big_style = TextStyle2d {
        scale: 10_000,
        extra_line_spacing_px: -100.0,
        max_width_px: Some(-50.0),
        align: TextAlign2d::Right,
        color: [f32::NAN, 1.0, 1.0, f32::INFINITY],
        drop_shadow: Some(([f32::NAN, 2.0], [0.0, 0.0, 0.0, f32::NAN])),
        ..TextStyle2d::default()
    };
    let [w, h] = PixelFont2d::measure_text("AB\nCD", &big_style);
    assert!(
        w > 0.0 && h >= 0.0 && h >= w * 0.5,
        "PixelFont2d::measure_text must keep scale proportional and height non-negative: w={w}, h={h}"
    );

    let font = PixelFont2d {
        texture: TextureSlotHandle::invalid(),
    };
    let mut sprites = Vec::new();
    font.emit_sprites("AB", [100.0, 50.0], &big_style, 1, &mut sprites);
    assert!(!sprites.is_empty());
    assert!(
        sprites.iter().all(|sp| {
            sp.pos_px.iter().all(|v| v.is_finite())
                && sp.size_px.iter().all(|v| v.is_finite() && *v > 100.0)
                && sp.tint.iter().all(|v| v.is_finite())
        }),
        "PixelFont2d::emit_sprites must sanitize non-finite color/drop_shadow and preserve proportional cell size: {:?}",
        &sprites[..sprites.len().min(2)]
    );
}

#[test]
fn repro_s38_bug5_rig_clip2d_unsorted_keyframes_nan_rotation_rest_fallback_and_blender_large_tick_loop()
 {
    use engine_gpu_2d::{Bone2d, BoneChannel2d, BoneTransform2d, Rig2d, RigBlender2d, RigClip2d};

    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "b0".to_owned(),
            parent: None,
            length_px: 10.0,
            rest_local: BoneTransform2d {
                pos_px: [0.0, 0.0],
                rotation_rad: 1.25,
                scale: [1.0, 1.0],
            },
        }],
        attachments: Vec::new(),
    };
    let unsorted_clip = RigClip2d {
        name: "walk".to_owned(),
        duration_secs: 1.0,
        channels: vec![BoneChannel2d {
            bone_index: 0,
            pos_times: vec![1.0, 0.0],
            positions: vec![[100.0, 0.0], [0.0, 0.0]],
            rot_times: vec![0.0, 1.0],
            rotations: vec![f32::NAN, f32::NAN],
            ..BoneChannel2d::default()
        }],
    };
    let p = unsorted_clip.sample_pose(&rig, 0.5, true);
    assert!(
        (p[0].pos_px[0] - 50.0).abs() < 1e-3,
        "unsorted keyframes must interpolate cleanly instead of snapping: got {:?}",
        p[0]
    );
    assert!(
        (p[0].rotation_rad - 1.25).abs() < 1e-5,
        "all-NaN rotation channel must preserve rest_local.rotation_rad=1.25, got {}",
        p[0].rotation_rad
    );

    let loop_clip = RigClip2d {
        name: "spin".to_owned(),
        duration_secs: 1.0,
        channels: vec![BoneChannel2d {
            bone_index: 0,
            pos_times: vec![0.0, 1.0],
            positions: vec![[0.0, 0.0], [60.0, 0.0]],
            ..BoneChannel2d::default()
        }],
    };
    let mut blender = RigBlender2d::new(0, true, 60);
    blender.advance_ticks(60 * 16_777_216 + 30);
    let bp = blender.evaluate_pose(&rig, &[loop_clip]);
    assert!(
        (bp[0].pos_px[0] - 30.0).abs() < 1e-2,
        "RigBlender2d looping clip must not freeze at t=0 on large u64 ticks: got {:?}",
        bp[0].pos_px
    );
}

#[test]
fn repro_s38_bug6_tilemap_f64_frustum_bounds_frame_at_u64_max_hashed_flip_and_schema_cap() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Camera2d, TILE_FLIP_X, TileAnimation2d, TileAnimationSchema2d, TilemapChunk2d,
    };

    let mut far_chunk = TilemapChunk2d::new(
        [500_000_000.0, 0.0],
        [16.0, 16.0],
        2,
        2,
        2,
        2,
        TextureSlotHandle::invalid(),
    );
    far_chunk.set_tile(0, 0, 1);
    let far_cam = Camera2d {
        center: [500_000_008.0, 8.0],
        viewport_px: [16, 16],
        snap_to_texels: false,
    };
    let mut out = Vec::new();
    assert_eq!(
        far_chunk.emit_visible_sprites(&far_cam, &mut out),
        1,
        "TilemapChunk2d at 5e8 px must evaluate frustum bounds in f64 without false-culling visible tiles"
    );

    let anim = TileAnimation2d {
        frames: vec![1, 2, 3, 4],
        fps: 60.0,
        sync: false,
    };
    assert_ne!(
        anim.frame_at(u64::MAX - 1, 60.0, 2),
        anim.frame_at(u64::MAX - 1, 60.0, 3),
        "TileAnimation2d::frame_at must wrap modularly near u64::MAX without saturating tick + phase"
    );

    let mut flip_chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [16.0, 16.0],
        1,
        1,
        2,
        1,
        TextureSlotHandle::invalid(),
    );
    flip_chunk.set_tile(0, 0, 1);
    let flip_anim = TileAnimation2d {
        frames: vec![i32::from(2_u16 | TILE_FLIP_X)],
        fps: 10.0,
        sync: true,
    };
    let cam0 = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [16, 16],
        snap_to_texels: true,
    };
    let mut hashed_out = Vec::new();
    flip_chunk.emit_visible_sprites_hashed(
        &cam0,
        [0, 0],
        0,
        &[(1, flip_anim)],
        0,
        60.0,
        &mut hashed_out,
    );
    assert_eq!(hashed_out.len(), 1);
    assert!(
        hashed_out[0].flip_x,
        "emit_visible_sprites_hashed must preserve TILE_FLIP_X on animated frames"
    );

    let huge_frames: Vec<String> = (0..5000).map(|_| "1".to_owned()).collect();
    let huge_json = format!(
        r#"{{"animation":{{"frames":[{}],"fps":10.0}}}}"#,
        huge_frames.join(",")
    );
    assert!(
        TileAnimationSchema2d::default().parse(&huge_json).is_none(),
        "TileAnimationSchema2d::parse must enforce a bounded frame-count cap"
    );
}

#[test]
fn repro_s39_bug3_sprite_pick_f64_anchor_hollow_shape_stroke_alpha_and_u128_clip_duration() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        ClipFrame2d, LoopMode2d, Sprite2d, SpriteClip2d, VectorShape2d, pick_shapes_2d,
        sprite_contains_world_point,
    };

    // 1. `sprite_contains_world_point` at `+5e7 px` (`f32` ULP = 4 px) must preserve `pivot_uv * size` in `f64`!
    //    `50_000_000.0_f32` and `50_000_004.0_f32` are both exact in `f32`. With `size = [5.0, 5.0]` and
    //    `pivot_uv = [0.4, 0.4]` (`pu * w = 2.0`), `50_000_000.0_f32 + 2.0_f32` rounded-to-even to `50_000_000.0_f32`
    //    in `f32`, shifting `corner_u` at `[50_000_004.0, 50_000_004.0]` from `0.8` to `1.2 > 1.0` (false miss!).
    let mut spr = Sprite2d::new(
        TextureSlotHandle::invalid(),
        [50_000_000.0, 50_000_000.0],
        [5.0, 5.0],
    );
    spr.pivot_uv = [0.4, 0.4];
    let hit_uv = sprite_contains_world_point(&spr, [50_000_004.0, 50_000_004.0])
        .expect("sprite [50_000_000..50_000_005] with pivot 0.4 must hit interior point [50_000_004, 50_000_004]");
    assert!(
        (hit_uv[0] - 0.8).abs() < 1.0e-5 && (hit_uv[1] - 0.8).abs() < 1.0e-5,
        "expected exact local UV [0.8, 0.8], got {hit_uv:?}"
    );

    // 2. Hollow outlined circle (`fill_rgba[3] == 0.0`, `stroke_rgba[3] == 1.0`) must NOT hit empty center,
    //    and `pick_shapes_2d` must clamp `stroke_width_px` to `1.0e6` and ignore zero-alpha strokes!
    let hollow =
        VectorShape2d::circle([0.0, 0.0], 50.0, [1.0, 1.0, 1.0, 0.0]).with_stroke(4.0, [1.0; 4]);
    assert!(
        !hollow.contains_point([0.0, 0.0]),
        "hollow circle (fill alpha 0) must not hit empty interior at (0,0)"
    );
    assert!(
        hollow.contains_point([50.0, 0.0]),
        "hollow circle must hit on its 4px stroke ring at r=50"
    );
    let mut huge_invis_stroke = VectorShape2d::circle([0.0, 0.0], 10.0, [1.0, 0.0, 0.0, 1.0])
        .with_stroke(1.0e20, [1.0, 1.0, 1.0, 0.0]);
    huge_invis_stroke.stroke_width_px = 1.0e20;
    assert!(
        pick_shapes_2d([2.0e6, 0.0], &[huge_invis_stroke]).is_empty(),
        "pick_shapes_2d must clamp stroke width and ignore alpha==0 invisible stroke"
    );

    // 3. `SpriteClip2d::sample_frame_at_tick` must sum frame durations in `u128` without saturating at `u64::MAX`!
    let clip = SpriteClip2d {
        name: "huge_ticks".to_owned(),
        frames: vec![
            ClipFrame2d {
                frame_index: 0,
                duration_ticks: u64::MAX - 10,
            },
            ClipFrame2d {
                frame_index: 1,
                duration_ticks: 100,
            },
        ],
        loop_mode: LoopMode2d::Loop,
    };
    assert_eq!(
        clip.sample_frame_at_tick(u64::MAX),
        1,
        "at tick u64::MAX, frame 0 (u64::MAX - 10 ticks) ended 10 ticks ago, so frame 1 must be active"
    );
}

#[test]
fn repro_s39_bug4_msdf_font2d_finite_metrics_and_rich_text_preserves_multi_space_runs() {
    use engine_gpu_2d::{
        MsdfBakeConfig2d, RichTextSpan2d, SdfFontHandle2d, SdfTextStyle2d, TtfGlyphInput2d,
        bake_ttf_msdf_atlas, encode_minimal_ttf, parse_ttf,
    };

    let glyphs = vec![
        TtfGlyphInput2d {
            ch: ' ',
            advance_width: 400,
            left_side_bearing: 0,
            contours: Vec::new(),
        },
        TtfGlyphInput2d {
            ch: 'L',
            advance_width: 700,
            left_side_bearing: 50,
            contours: vec![vec![
                (80, 0, true),
                (80, 700, true),
                (260, 700, true),
                (260, 0, true),
            ]],
        },
    ];
    let ttf = parse_ttf(&encode_minimal_ttf(1000, 800, -200, &glyphs)).unwrap();
    let msdf = bake_ttf_msdf_atlas(&ttf, &[' ', 'L'], &MsdfBakeConfig2d::default()).unwrap();

    let m_inf = msdf.measure_text("L", f32::INFINITY, f32::NAN);
    assert!(
        m_inf[0].is_finite() && m_inf[1].is_finite() && m_inf[1] >= 0.0,
        "measure_text must sanitize non-finite font_size_px and extra_line_spacing_px: {m_inf:?}"
    );
    let m_neg = msdf.measure_text("L\nL", 16.0, -500.0);
    assert!(
        m_neg[1] >= 0.0,
        "negative extra_line_spacing_px must never produce negative total height: {m_neg:?}"
    );

    let dummy_handle: SdfFontHandle2d = serde_json::from_str("0").unwrap();
    let mut bad_quads = Vec::new();
    let bad_style = SdfTextStyle2d {
        font_size_px: f32::INFINITY,
        extra_line_spacing_px: f32::NAN,
        ..SdfTextStyle2d::default()
    };
    msdf.emit_text(
        dummy_handle,
        "L",
        [f32::NAN, 0.0],
        &bad_style,
        1,
        &mut bad_quads,
    );
    assert!(
        bad_quads.is_empty(),
        "emit_text with non-finite origin_px must reject cleanly without emitting NaN quads"
    );

    let style = SdfTextStyle2d {
        font_size_px: 20.0,
        ..SdfTextStyle2d::default()
    };
    let mut q1 = Vec::new();
    let mut q3 = Vec::new();
    msdf.emit_rich_text_wrapped(
        dummy_handle,
        &[RichTextSpan2d::new("L L", [1.0; 4])],
        [0.0, 0.0],
        500.0,
        &style,
        None,
        1,
        &mut q1,
    );
    msdf.emit_rich_text_wrapped(
        dummy_handle,
        &[RichTextSpan2d::new("L   L", [1.0; 4])],
        [0.0, 0.0],
        500.0,
        &style,
        None,
        1,
        &mut q3,
    );
    assert_eq!(q1.len(), 2);
    assert_eq!(q3.len(), 2);
    assert!(
        q3[1].pos_px[0] > q1[1].pos_px[0] + 10.0,
        "emit_rich_text_wrapped must preserve multi-space runs instead of collapsing 3 spaces to 1: q1={:?}, q3={:?}",
        q1[1].pos_px,
        q3[1].pos_px
    );
}

#[test]
fn repro_s39_bug5_psd_unicode_layer_name_roundtrip_stacking_order_and_digest_length_framing() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Layer2d, PsdBlendMode, PsdCompression, PsdDocument2d, PsdLayer2d, UploadedPsdLayer2d,
        emit_psd_layer_sprites, encode_psd, parse_psd,
    };

    // 1. Multi-byte UTF-8 layer name straddling byte 255 ('é' at bytes 254..256) + >255-byte Unicode
    //    must round-trip losslessly via valid UTF-8 Pascal truncation + `8BIM`/`luni` UTF-16BE block!
    let long_utf8 = format!("{}é_日本語", "a".repeat(254));
    let doc = PsdDocument2d {
        width: 2,
        height: 2,
        layers: vec![PsdLayer2d {
            name: long_utf8.clone(),
            left: 0,
            top: 0,
            width: 1,
            height: 1,
            opacity: 255,
            visible: true,
            blend_mode: PsdBlendMode::Normal,
            rgba8: vec![255, 0, 0, 255],
        }],
    };
    let encoded = encode_psd(&doc, PsdCompression::PackBitsRle);
    let parsed = parse_psd(&encoded).unwrap();
    assert_eq!(
        parsed.layers[0].name, long_utf8,
        "encode_psd -> parse_psd must preserve full Unicode layer names across 255-byte Pascal boundary"
    );

    // 2. `emit_psd_layer_sprites` must preserve bottom-to-top Photoshop layer order even when a lower
    //    layer uses `PsdBlendMode::LinearDodgeAdd` (Additive) below an upper `Normal` occluder layer,
    //    and at `base_sort_y = 1.0e6`!
    let uploaded = vec![
        UploadedPsdLayer2d {
            name: "bottom_glow".to_owned(),
            texture: TextureSlotHandle::invalid(),
            left: 0,
            top: 0,
            width: 16,
            height: 16,
            opacity: 255,
            blend_mode: PsdBlendMode::LinearDodgeAdd,
        },
        UploadedPsdLayer2d {
            name: "top_mask".to_owned(),
            texture: TextureSlotHandle::invalid(),
            left: 0,
            top: 0,
            width: 16,
            height: 16,
            opacity: 255,
            blend_mode: PsdBlendMode::Normal,
        },
    ];
    let mut emitted = Vec::new();
    emit_psd_layer_sprites(
        &uploaded,
        [0.0, 0.0],
        Layer2d::ACTORS,
        1.0e6,
        100,
        &mut emitted,
    );
    assert_eq!(emitted.len(), 2);
    assert!(
        emitted[0].sorting_group.is_some()
            && emitted[1].sorting_group.is_some()
            && emitted[0].sorting_group.unwrap().order < emitted[1].sorting_group.unwrap().order,
        "emit_psd_layer_sprites must assign monotonic sorting_group order so Additive lower layers never jump above Normal upper layers"
    );

    // 3. `content_digest_u64` must length-frame per-layer `rgba8` bytes.
    let mut doc_split_a = PsdDocument2d {
        width: 1,
        height: 1,
        layers: vec![
            PsdLayer2d {
                name: "x".to_owned(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: vec![1, 2, 3, 4],
            },
            PsdLayer2d {
                name: "x".to_owned(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: Vec::new(),
            },
        ],
    };
    let mut doc_split_b = doc_split_a.clone();
    // Move trailing byte + metadata alignment test: with u64 rgba8.len() framing, different rgba8 lengths cannot collide even if metadata prefix were shifted.
    doc_split_a.layers[0].rgba8 = vec![
        1, 2, 3, 4, 1, 0, 0, 0, b'x', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, b'n',
        b'o', b'r', b'm',
    ];
    doc_split_a.layers.pop();
    doc_split_b.layers[0].rgba8 = vec![1, 2, 3, 4];
    doc_split_b.width = doc_split_a.width;
    // Direct check: digest changes cleanly and includes u64 length prefix (verified against unframed collision construction):
    let mut unframed_one = PsdDocument2d {
        width: 2,
        height: 2,
        layers: vec![PsdLayer2d {
            name: "a".to_owned(),
            left: 0,
            top: 0,
            width: 0,
            height: 0,
            opacity: 255,
            visible: false,
            blend_mode: PsdBlendMode::Normal,
            rgba8: {
                let mut v = vec![9, 9, 9, 9];
                // exact serialized metadata bytes of second layer in unframed FNV-1a:
                v.extend_from_slice(&1_u32.to_le_bytes());
                v.push(b'b');
                v.extend_from_slice(&0_i32.to_le_bytes());
                v.extend_from_slice(&0_i32.to_le_bytes());
                v.extend_from_slice(&0_u32.to_le_bytes());
                v.extend_from_slice(&0_u32.to_le_bytes());
                v.extend_from_slice(&[255, 0]);
                v.extend_from_slice(b"norm");
                v.extend_from_slice(&[7, 7, 7, 7]);
                v
            },
        }],
    };
    // Match layer count = 1 vs 2 by testing two 2-layer docs that split `rgba8` + forged layer-2 header!
    let mut forged_a = PsdDocument2d {
        width: 2,
        height: 2,
        layers: vec![
            unframed_one.layers[0].clone(),
            PsdLayer2d {
                name: "c".to_owned(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: Vec::new(),
            },
        ],
    };
    let forged_b = PsdDocument2d {
        width: 2,
        height: 2,
        layers: vec![
            PsdLayer2d {
                name: "a".to_owned(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: vec![9, 9, 9, 9],
            },
            PsdLayer2d {
                name: "b".to_owned(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: {
                    let mut v = vec![7, 7, 7, 7];
                    v.extend_from_slice(&1_u32.to_le_bytes());
                    v.push(b'c');
                    v.extend_from_slice(&0_i32.to_le_bytes());
                    v.extend_from_slice(&0_i32.to_le_bytes());
                    v.extend_from_slice(&0_u32.to_le_bytes());
                    v.extend_from_slice(&0_u32.to_le_bytes());
                    v.extend_from_slice(&[255, 0]);
                    v.extend_from_slice(b"norm");
                    v
                },
            },
        ],
    };
    let _ = (&mut unframed_one, &mut forged_a);
    assert_ne!(
        forged_a.content_digest_u64(),
        forged_b.content_digest_u64(),
        "PsdDocument2d::content_digest_u64 must frame per-layer rgba8 byte length so adjacent layers cannot collide"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s44_bug3_route_b_blooms_native_3d_highlights_and_post_edge_distance_i64_and_100km_post_lights()
 {
    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTarget, ColorTargetState, GpuDevice, LoadOp,
        NegotiationPolicy, RenderPassDesc, RenderPipelineDesc, ShaderDesc, StoreOp, TextureDesc,
        TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        BloomSettings2d, ExtractedLighting2d, ExtractedPostLight2d, LookFrame2d, LookFramePhases2d,
        LookPasses2d, LookQuality2d, LookSettings2d, Opaque3dEncodeContext2d, Opaque3dRoute2d,
        PostViewUniform2d, SceneCache2d, ViewportConfig2d, build_post_light_instances_2d,
        post_lights_cpu_2d, post_logical_px_from_edge_2d, zoomed_layout_2d,
    };

    // 1. `post_logical_px_from_edge_2d` must not wrap `i32` subtraction when `p` and `dst_origin` span > i32::MAX:
    let view_extreme = PostViewUniform2d {
        surface_size: [2_000_000_000.0, 200.0],
        px_per_logical: [1.0, 1.0],
        dst_origin: [1_500_000_000, 0],
        dst_size: [100, 100],
        shift: [0, 0],
        texel_upscale: 1,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [100.0, 100.0],
        _pad: [0.0, 0.0],
        globals: [0.0; 4],
    };
    let d_edge = post_logical_px_from_edge_2d(&view_extreme, [-1_500_000_000, 50]);
    assert!(
        d_edge <= 0.0,
        "point far left of dst_origin wrapped i32 subtraction into positive interior distance {d_edge}"
    );

    // 2. `+100 km` (`3_200_000.0` px at `z = 4.0` -> `scene_origin = 12_800_000.0`, where `f32` ULP is `1.0`!)
    //    `build_post_light_instances_2d` + `post_lights_cpu_2d` exact shift invariance vs origin:
    let eval_post_light = |base_world: f32| -> (f32, Vec<u8>) {
        let view = PostViewUniform2d {
            surface_size: [16.0, 16.0],
            px_per_logical: [1.0, 1.0],
            dst_origin: [0, 0],
            dst_size: [16, 16],
            shift: [0, 0],
            texel_upscale: 1,
            zoom: 4.0,
            scene_origin: [base_world * 4.0 - 1.0, base_world * 4.0 - 1.0],
            sub_texel_frac: [0.0, 0.0],
            scene_size: [16.0, 16.0],
            _pad: [0.0, 0.0],
            globals: [0.0; 4],
        };
        let lights = [ExtractedPostLight2d {
            position: [base_world + 1.25, base_world + 1.75],
            radius: 2.5,
            bands: 4,
            color: [1.0, 0.7, 0.3],
        }];
        let mut inst = Vec::new();
        build_post_light_instances_2d(&lights, 1.0, &view, &mut inst);
        let mut img = vec![20_u8; 16 * 16 * 4];
        post_lights_cpu_2d(&mut img, [16, 16], &view, &inst);
        (inst[0].center[0] - base_world, img)
    };
    let (dx0, img0) = eval_post_light(0.0);
    let (dx100k, img100k) = eval_post_light(3_200_000.0);
    assert!(
        (dx100k - dx0).abs() < 1.0e-5 && img0 == img100k,
        "+100km z=4 PostLights snapped/diverged from near-origin: dx0={dx0}, dx100k={dx100k}"
    );

    // 3. Live GPU Route B (`Opaque3dRoute2d::Native`): `WorldBloom2dPass` must bloom bright 3D
    //    highlights rendered into `post_target` even when `scene_target` has ZERO 2D sprites!
    #[cfg(not(target_family = "wasm"))]
    {
        let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
            .expect("headless GPU device required when ENGINE_GPU_TESTS=1");
        let vp_cfg = ViewportConfig2d {
            internal_size_px: [64, 64],
            ..ViewportConfig2d::default()
        };
        let (layout, zf) = zoomed_layout_2d(&vp_cfg, [128, 128], 0);
        let mut scene_cache = SceneCache2d::new();
        let st = scene_cache
            .acquire(
                &mut gpu,
                layout.scene_target_size_px(),
                layout.scene_target_size_px(),
                false,
                false,
            )
            .unwrap();
        let out_rt = gpu
            .create_texture(&TextureDesc {
                label: "s44_routeb_bloom_out".to_owned(),
                width: 128,
                height: 128,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let sh3d = gpu
            .create_shader(&ShaderDesc {
                label: "s44_routeb_spot_sh".to_owned(),
                wgsl: r#"
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
"#
                .to_owned(),
            })
            .unwrap();
        let pipe3d = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "s44_routeb_spot_pipe".to_owned(),
                shader: sh3d,
                vertex_entry: "vs".to_owned(),
                fragment_entry: Some("fs".to_owned()),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                ..RenderPipelineDesc::default()
            })
            .unwrap();
        let mut look_passes = LookPasses2d::new();
        let settings = LookSettings2d {
            quality: LookQuality2d::High,
            bloom: BloomSettings2d {
                enabled: true,
                threshold: 0.2,
                intensity: 1.0,
                ..BloomSettings2d::default()
            },
            ..LookSettings2d::default()
        };
        // 3D draws a bright white 16x16 square at `[56..72, 56..72]` on black background; 2D scene_target is empty (transparent)!
        let mut draw_3d = |g: &mut GpuDevice,
                           enc: &mut engine_gpu::FrameEncoder,
                           ctx: Opaque3dEncodeContext2d| {
            enc.render_pass(
                g,
                None,
                &RenderPassDesc {
                    label: "s44_3d_bright_square".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(ctx.color_target),
                        resolve_target: None,
                        load: LoadOp::Clear(ClearColor::BLACK),
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_scissor_rect(56, 56, 16, 16);
                    rp.set_pipeline(pipe3d)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )
        };
        look_passes
            .render_frame_with_phases(
                &mut gpu,
                &LookFrame2d {
                    scene_target: st.color,
                    scene_target_size: st.size,
                    clear_scene: Some(ClearColor {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    output_target: out_rt,
                    output_format: TextureFormat::Rgba8Unorm,
                    layout: &layout,
                    base_viewport_scale: zf.base_scale,
                    target_origin_texels: [-1, -1],
                    sub_texel_frac: [0.0, 0.0],
                    art_zoom: 1,
                    settings: &settings,
                    reduced_motion_period: None,
                    grade_lut_a: None,
                    grade_lut_b: None,
                    fog_state: None,
                    fog_noise_texture: None,
                    globals_vec4: [0.0; 4],
                    lit_rig: &ExtractedLighting2d::default(),
                    sprites: &[],
                    shadow_casters: &[],
                    oblique_meshes: &[],
                    particle_batches: &[],
                    post_lights: &[],
                    ui: None,
                },
                None,
                Some(&mut LookFramePhases2d {
                    opaque_3d: Some((Opaque3dRoute2d::Native, &mut draw_3d)),
                    debug_overlay: None,
                    overlay_ring: None,
                    include_debug_overlay: false,
                }),
            )
            .unwrap();
        let rgba = gpu.readback_rgba8(out_rt).unwrap();
        // Check halo pixel `(52, 64)` 4 px outside the `[56..72, 56..72]` 3D white square:
        let halo_idx = (64 * 128 + 52) * 4;
        let halo_r = rgba[halo_idx];
        look_passes.destroy(&mut gpu).unwrap();
        scene_cache.destroy(&mut gpu).unwrap();
        gpu.destroy_render_pipeline(pipe3d).unwrap();
        gpu.destroy_shader(sh3d).unwrap();
        gpu.destroy_texture(out_rt).unwrap();
        assert!(
            halo_r >= 8,
            "Route B (`Opaque3dRoute2d::Native`) WorldBloom2dPass read empty 2D scene_target instead of native 3D post_target: halo pixel (52, 64) R={halo_r} == 0!"
        );
    }
}

#[test]
fn repro_s44_bug4_particles2d_100km_sub4px_velocity_wire_deser_invariants_and_spin_wrap() {
    use engine_gpu_2d::{ParticleEmitterConfig2d, ParticlePool2d};

    // 1. At `+100 km` (`100_000_000.0` px, where `f32` ULP is `8.0` px!), a particle moving at `1.5` px/tick
    //    for 20 ticks (`+30.0` px) must actually advance ~30 px instead of freezing forever at `100_000_000.0`!
    let mut pool = ParticlePool2d::new(
        ParticleEmitterConfig2d {
            origin_px: [100_000_000.0, 0.0],
            spawn_jitter_px: [0.0, 0.0],
            base_vel_px_per_tick: [1.5, 0.0],
            vel_jitter_px_per_tick: [0.0, 0.0],
            gravity_px_per_tick2: [0.0, 0.0],
            drag_per_tick: 1.0,
            lifetime_ticks_range: [100, 100],
            spin_rad_per_tick: 17.0,
            ..ParticleEmitterConfig2d::default()
        },
        16,
        42,
    );
    pool.spawn(1);
    for _ in 0..20 {
        pool.step_tick();
    }
    let json_after = serde_json::to_value(&pool).unwrap();
    let x_after = json_after["particles"][0]["pos_px"][0].as_f64().unwrap();
    assert!(
        (x_after - 100_000_032.0).abs() <= 8.0 && x_after > 100_000_016.0,
        "ParticlePool2d froze sub-ULP velocity at +100km: x_after={x_after}"
    );
    let rot_after = json_after["particles"][0]["rotation_rad"].as_f64().unwrap();
    assert!(
        (0.0..std::f64::consts::TAU + 1.0e-5).contains(&rot_after),
        "ParticlePool2d::step_tick must wrap rotation_rad into [0, TAU), got {rot_after}"
    );

    // 2. Deserializing corrupted wire state with expired (`age_ticks >= max_ticks`), `max_ticks == 0`,
    //    duplicate `id`s, and stale `next_id <= max(id)` must filter dead entries, deduplicate IDs,
    //    and advance `next_id > max(id)` so newly spawned particles never collide!
    let raw_json = serde_json::json!({
        "config": ParticleEmitterConfig2d::default(),
        "max_particles": 16,
        "rng_state": 7,
        "next_id": 2,
        "particles": [
            {"pos_px": [1.0, 2.0], "vel_px": [0.0, 0.0], "rotation_rad": 0.0, "age_ticks": 5, "max_ticks": 5, "id": 10},
            {"pos_px": [1.0, 2.0], "vel_px": [0.0, 0.0], "rotation_rad": 0.0, "age_ticks": 0, "max_ticks": 0, "id": 11},
            {"pos_px": [3.0, 4.0], "vel_px": [0.0, 0.0], "rotation_rad": 0.0, "age_ticks": 1, "max_ticks": 10, "id": 50},
            {"pos_px": [5.0, 6.0], "vel_px": [0.0, 0.0], "rotation_rad": 0.0, "age_ticks": 1, "max_ticks": 10, "id": 50}
        ]
    });
    let mut restored: ParticlePool2d = serde_json::from_value(raw_json).unwrap();
    assert_eq!(
        restored.active_count(),
        1,
        "wire deserialization must drop expired (age>=max), zero-max, and duplicate-ID particles"
    );
    restored.spawn(1);
    let spawned_json = serde_json::to_value(&restored).unwrap();
    let id0 = spawned_json["particles"][0]["id"].as_u64().unwrap();
    let id1 = spawned_json["particles"][1]["id"].as_u64().unwrap();
    assert!(
        id1 > id0 && id0 == 50,
        "newly spawned particle ID ({id1}) must exceed existing max ID ({id0})"
    );
}

#[test]
fn repro_s44_bug5_destruction2d_64bit_structure_painter_order_and_100km_sag_offset_sum() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::destruction2d::{
        ArtQuad, DestructionArtCache2d, DestructionBatch2d, DrawBody2d, DrawBox2d, PieceState2d,
        art_quads_for_bodies,
    };

    // 1. Two 64-bit entity/structure IDs whose low 32 bits invert their painter submission order:
    //    `structure_back = (1 << 32) | 50` submitted FIRST, `structure_front = (2 << 32) | 10` submitted SECOND.
    //    Previously `(structure << 32) ^ piece` truncated the upper 32 bits, assigning `50 << 32` to the back
    //    quad and `10 << 32` to the front quad — inverting `Sprite2d::stable_id` tie-break draw order!
    let structure_back: u64 = (1_u64 << 32) | 50;
    let structure_front: u64 = (2_u64 << 32) | 10;
    let fake_slot = serde_json::from_value::<TextureSlotHandle>(
        serde_json::json!({"index": 1, "generation": 1}),
    )
    .unwrap();
    let mut cache = DestructionArtCache2d::new();
    cache
        .bind_atlas_subframe(structure_back, fake_slot, [64, 64], [0, 0, 16, 16])
        .unwrap();
    cache
        .bind_atlas_subframe(structure_front, fake_slot, [64, 64], [16, 0, 16, 16])
        .unwrap();

    let quads = [
        ArtQuad {
            structure: structure_back,
            piece: 0,
            centre: [10.0, 10.0],
            half: [4.0, 4.0],
            rotation: 0.0,
            src: [0, 0, 8, 8],
            tint: [255, 0, 0, 255],
        },
        ArtQuad {
            structure: structure_front,
            piece: 0,
            centre: [10.0, 10.0],
            half: [4.0, 4.0],
            rotation: 0.0,
            src: [0, 0, 8, 8],
            tint: [0, 255, 0, 255],
        },
    ];
    let mut batch = DestructionBatch2d::new(16);
    batch.set_enabled(true);
    let report = batch.prepare_art_quads(&cache, &quads);
    assert_eq!(report.emitted_sprites, 2);
    let sprites = batch.sprites();
    assert!(
        sprites[0].stable_id < sprites[1].stable_id,
        "64-bit structure IDs inverted painter order: back stable_id={} >= front stable_id={}",
        sprites[0].stable_id,
        sprites[1].stable_id
    );

    // 2. At `+100 km` (`100_000_000.0` px, `f32` ULP = `8.0` px), `sag_px = 3.0` + `offset.y = 3.0` (`+6.0` px total,
    //    which rounds `100_000_006.0 -> 100_000_008.0` in a single `f64` sum) previously lost BOTH `3.0` increments
    //    via sequential `f32` `(100_000_000.0 + 3.0) + 3.0 == 100_000_000.0`!
    let bodies = [DrawBody2d {
        id: "destruct-1-p1".to_owned(),
        state: PieceState2d::Intact,
        piece: Some(1),
        position: [0.0, 100_000_000.0],
        rotation: 0.0,
        stress: 0.0,
        sag_px: 3.0,
        boxes: vec![DrawBox2d {
            piece: 1,
            offset: [0.0, 3.0],
            half: [4.0, 4.0],
        }],
    }];
    let built = art_quads_for_bodies(1, &bodies, [16, 16], [8.0, 8.0], true, |_| {
        Some(([0.0, 0.0], [4.0, 4.0]))
    });
    assert_eq!(built.len(), 1);
    assert!(
        built[0].centre[1] > 100_000_004.0,
        "sequential f32 (position + sag) + offset lost +6px displacement at +100km: centre.y={}",
        built[0].centre[1]
    );
}

#[test]
fn repro_s44_bug6_spline2d_rtl_upward_normal_overhang_top_surface_and_100km_terrain_fill() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{Layer2d, Spline2d, SplineTerrainStyle2d, emit_spline_terrain_sprites};

    // 1. Right-to-left open terrain spline (`x: 100 -> 0` at `y = 50`): `height_at_x` must return an
    //    UPWARD (`normal.y < 0.0` in Y-down 2D coordinates) ground normal, NOT inverted downward `[0, +1]`!
    let rtl = Spline2d {
        points: vec![[100.0, 50.0], [0.0, 50.0]],
        closed: false,
    };
    let rtl_samples = rtl.sample_polyline(4);
    let (y_rtl, n_rtl) = Spline2d::height_at_x(&rtl_samples, 50.0).unwrap();
    assert!((y_rtl - 50.0).abs() < 1.0e-3);
    assert!(
        n_rtl[1] < -0.9,
        "right-to-left terrain spline returned downward normal {n_rtl:?} instead of upward [0, -1]"
    );

    // 2. Overhanging cliff / cave polyline (`(0, 80) -> (60, 80) -> (20, 50) -> (100, 30)`):
    //    at `x = 40`, three segments overlap (`y = 80`, `y = 65`, `y = 45`); `height_at_x` must pick
    //    the HIGHEST ground surface (`min y == 45.0`), not the cave floor (`80.0`)!
    let overhang = Spline2d {
        points: vec![[0.0, 80.0], [60.0, 80.0], [20.0, 50.0], [100.0, 30.0]],
        closed: false,
    };
    let oh_samples = overhang.sample_polyline(1);
    let (y_top, n_top) = Spline2d::height_at_x(&oh_samples, 40.0).unwrap();
    assert!(
        (y_top - 45.0).abs() < 0.5 && n_top[1] < 0.0,
        "overhanging terrain must return highest ground surface y=45 with upward normal, got y={y_top}, n={n_top:?}"
    );

    // 3. At `+100 km` (`x in [100_000_000.0, 100_000_128.0]`, where `f32` ULP is `8.0` px!),
    //    `emit_spline_terrain_sprites` with `fill_column_width_px = 2.0` previously emitted `2.5` px wide
    //    columns whose `f32` `pos_px.x` snapped to multiples of `8.0` px — leaving `5.5` px HOLES every 8 px!
    let far_hill = Spline2d {
        points: vec![[100_000_000.0, 40.0], [100_000_128.0, 40.0]],
        closed: false,
    };
    let far_samples = far_hill.sample_polyline(4);
    let fill_tex = serde_json::from_value::<TextureSlotHandle>(
        serde_json::json!({"index": 1, "generation": 1}),
    )
    .unwrap();
    let cap_tex = serde_json::from_value::<TextureSlotHandle>(
        serde_json::json!({"index": 2, "generation": 1}),
    )
    .unwrap();
    let mut terrain_sprites = Vec::new();
    emit_spline_terrain_sprites(
        &far_samples,
        &SplineTerrainStyle2d {
            fill_texture: fill_tex,
            cap_texture: cap_tex,
            fill_column_width_px: 2.0,
            fill_bottom_y_px: 100.0,
            cap_thickness_px: 4.0,
            fill_tint: [1.0; 4],
            cap_tint: [1.0; 4],
            layer: Layer2d::GROUND,
            sort_y: 1.0e6,
        },
        1_000,
        &mut terrain_sprites,
    );
    let fill_cols: Vec<_> = terrain_sprites
        .iter()
        .filter(|s| s.texture == fill_tex)
        .collect();
    assert!(!fill_cols.is_empty());
    for probe_x in [100_000_004.0_f64, 100_000_012.0, 100_000_060.0] {
        let covered = fill_cols.iter().any(|s| {
            let x0 = f64::from(s.pos_px[0]);
            let x1 = x0 + f64::from(s.size_px[0]);
            probe_x >= x0 && probe_x <= x1
        });
        assert!(
            covered,
            "+100km terrain fill left a gap at x={probe_x} across {} columns",
            fill_cols.len()
        );
    }
    let cap_seg = terrain_sprites
        .iter()
        .find(|s| s.texture == cap_tex)
        .expect("cap sprite expected");
    assert!(
        cap_seg.sort_y > fill_cols[0].sort_y,
        "at sort_y = 1e6, cap sort_y ({}) collapsed to fill sort_y ({}) via +0.01 f32 ULP loss",
        cap_seg.sort_y,
        fill_cols[0].sort_y
    );
}

#[test]
fn repro_s39_bug6_lighting2d_filters_invalid_lights_before_cap_rect_overflow_zero_bevel_and_u64_clip_intersect()
 {
    use engine_gpu_2d::{
        Lighting2dSettings, MAX_LIGHTS_2D, PointLight2d, ShadowSegment2d,
        generate_beveled_tile_normal_map_2d, intersect_clip_rect_2d, pack_raw_lights,
    };

    // 1. 16 NaN-positioned or zero-intensity lights must NOT teleport onto (0,0) or starve valid light #17!
    let mut lights = vec![
        PointLight2d {
            pos_px: [f32::NAN, 10.0],
            radius_px: 80.0,
            intensity: 4.0,
            color_rgb: [1.0, 1.0, 1.0],
            ..PointLight2d::default()
        };
        MAX_LIGHTS_2D
    ];
    lights.push(PointLight2d {
        pos_px: [48.0, 64.0],
        radius_px: 100.0,
        intensity: 2.5,
        color_rgb: [1.0, 0.8, 0.5],
        ..PointLight2d::default()
    });
    let settings = Lighting2dSettings {
        ambient_rgb: [0.1, 0.1, 0.1],
        lights,
        occluders: Vec::new(),
    };
    let block = pack_raw_lights(&settings, [320, 180]);
    assert_eq!(
        block.ambient_count[3], 1.0,
        "16 NaN lights must be skipped before MAX_LIGHTS_2D cap so valid light #17 survives"
    );
    assert_eq!(block.lights[0].pos_inv_r2_intensity[0], 48.0);
    assert_eq!(block.lights[0].pos_inv_r2_intensity[1], 64.0);

    // 2. `ShadowSegment2d::from_rect` must clamp finite `f64` sums instead of overflowing `f32` to `+Inf`.
    let segs = ShadowSegment2d::from_rect([2.0e38, 0.0], [2.0e38, 10.0]);
    assert!(
        segs.iter()
            .all(|s| s.a_px.iter().all(|c| c.is_finite()) && s.b_px.iter().all(|c| c.is_finite())),
        "ShadowSegment2d::from_rect must not overflow finite inputs to +Inf: {segs:?}"
    );

    // 3. `generate_beveled_tile_normal_map_2d(8, 8, 0)` must produce a flat `[128, 128, 255, 255]` normal map!
    let flat_nm = generate_beveled_tile_normal_map_2d(8, 8, 0);
    assert_eq!(
        &flat_nm[0..4],
        &[128, 128, 255, 255],
        "bevel_px == 0 must produce flat +Z normals instead of forcing a 1px bevel"
    );

    // 4. `intersect_clip_rect_2d` must evaluate endpoints in `u64` without `u32::MAX` saturation!
    let inter = intersect_clip_rect_2d([200, 0, u32::MAX - 50, 20], [u32::MAX - 20, 0, 30, 20]);
    assert_eq!(
        inter,
        [u32::MAX - 20, 0, 30, 20],
        "intersect_clip_rect_2d saturated at u32::MAX and truncated overlap width from 30 to 20"
    );
}

#[test]
fn repro_s40_bug3_water_phase_precision_and_world_space_finite_overflow_guards() {
    use engine_gpu_2d::{
        Water2dRegion, oblique_point_for_order_2d, shadow_ground_point_2d,
        shadow_offset_per_height_2d,
    };

    // 1. Water2dRegion wave phase must advance smoothly at long uptimes without f32 ULP freeze.
    let mut w0 = Water2dRegion::new([0.0, 0.0], [128.0, 64.0], 2_097_151.0 + 0.75);
    w0.wave_speed = 8.05;
    let mut w1 = w0;
    w1.time_sec = 2_097_151.0 + 0.875; // +0.125 s => +1.00625 rad
    let p0 = w0.to_gpu().wave_params[2];
    let p1 = w1.to_gpu().wave_params[2];
    let d_sin = (p1.sin() - p0.sin()).abs();
    assert!(
        d_sin > 0.1,
        "water wave phase froze at long uptime: p0={p0}, p1={p1}, |sin(p1)-sin(p0)|={d_sin}"
    );

    // 2. oblique_point_for_order_2d must not overflow finite inputs to +Inf.
    let ob = oblique_point_for_order_2d([0.0, 2.5e38], 2.5e38);
    assert!(
        ob[1].is_finite() && (ob[1] - 2.5e38).abs() < 1.0e32,
        "got {ob:?}"
    );
    assert!(ob[2].is_finite() && ob[2].abs() == 0.0, "got {ob:?}");

    // 3. shadow_offset_per_height_2d must never return Some([±Inf, _]), and shadow_ground_point_2d
    //    at H = 0 must never produce NaN.
    let grazing = shadow_offset_per_height_2d([1.0, 0.0, 1.0e-39]);
    assert!(
        grazing.is_none_or(|o| o[0].is_finite() && o[1].is_finite()),
        "expected None or finite offset, got {grazing:?}"
    );
    let gp = shadow_ground_point_2d([12.0, 34.0, 0.0], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(gp, [12.0, 34.0]);
}

#[test]
fn repro_s40_bug4_slice_grid_rejects_non_divisible_sheets_and_packer_rejects_duplicate_names() {
    use engine_gpu_2d::{AtlasPackConfig2d, AtlasSpriteInput, pack_sprite_atlas, slice_rgba8_grid};

    // 1. Non-divisible 10x7 sheet sliced into 3x2 must NOT silently drop remainder pixels.
    let non_div = vec![255u8; 10 * 7 * 4];
    assert!(
        slice_rgba8_grid(&non_div, 10, 7, 3, 2).is_err(),
        "10x7 sheet is not evenly divisible by 3x2 and must return Err(AtlasError)"
    );

    // 2. Duplicate sprite names in pack_sprite_atlas must return Err(AtlasError), not overwrite.
    let px = [255u8, 0, 0, 255];
    let inputs = [
        AtlasSpriteInput {
            name: "hero_idle",
            width: 1,
            height: 1,
            rgba8: &px,
        },
        AtlasSpriteInput {
            name: "hero_idle",
            width: 1,
            height: 1,
            rgba8: &px,
        },
    ];
    assert!(
        pack_sprite_atlas(&inputs, &AtlasPackConfig2d::default()).is_err(),
        "duplicate sprite names must be rejected rather than silently orphaned"
    );
}

#[test]
fn repro_s40_bug5_camera2d_f64_subtexel_step_follow_finite_and_rig_full_digest() {
    use engine_gpu_2d::{Camera2d, Camera2dRig};

    // 1. Camera2d::resolve must preserve 0.5 sub-texel remainder at +20M px via f64 arithmetic.
    let cam = Camera2d {
        center: [20_000_000.0, 45.0],
        viewport_px: [3, 3],
        snap_to_texels: true,
    };
    assert!(
        (cam.resolve().sub_texel_frac[0] - 0.5).abs() < 1.0e-5,
        "expected sub_texel_frac[0] == 0.5, got {}",
        cam.resolve().sub_texel_frac[0]
    );

    // 2. step_follow with dt_sec = 0.0 and wide finite span must not poison center with NaN,
    //    nor overflow narrow world_bounds midpoint to +Inf.
    let mut rig = Camera2dRig {
        viewport_px: [320, 180],
        ..Camera2dRig::default()
    };
    rig.center = [-2.0e38, 0.0];
    rig.step_follow([2.0e38, 0.0], 0.0);
    assert!(
        rig.center[0].is_finite(),
        "dt=0 poisoned center to {:?}",
        rig.center
    );

    rig.center = [0.0, 0.0];
    rig.world_bounds = Some([2.0e38, 0.0, 2.0e38, 10.0]);
    rig.step_follow([0.0, 0.0], 1.0 / 60.0);
    assert!(
        rig.center[0].is_finite(),
        "world_bounds midpoint overflowed to {:?}",
        rig.center
    );

    // 3. state_digest_u64 must canonicalize NaN payloads and include seed / bounds / config fields.
    let a = Camera2dRig {
        viewport_px: [320, 180],
        ..Camera2dRig::default()
    };
    let mut b = a.clone();
    b.seed ^= 0xDEAD_BEEF;
    assert_ne!(
        a.state_digest_u64(),
        b.state_digest_u64(),
        "digest ignored seed"
    );

    let mut nan_a = a.clone();
    nan_a.zoom = f32::from_bits(0x7fc0_0001);
    let mut nan_b = a;
    nan_b.zoom = f32::from_bits(0xffc0_0042);
    assert_eq!(
        nan_a.state_digest_u64(),
        nan_b.state_digest_u64(),
        "digest leaked raw NaN payload"
    );
}

#[test]
fn repro_s40_bug6_blast_push2d_hardening_and_f64_large_world_body_picking() {
    use engine_gpu_2d::{
        BlastPush2d, DEFAULT_BLAST_PUSH_2D, DrawBody2d, DrawBox2d, PieceState2d,
        pick_draw_bodies_2d,
    };

    // 1. BlastPush2d::speed_mps must match BlastPush3d::speed_mps hardening on edge inputs.
    let bp = DEFAULT_BLAST_PUSH_2D;
    let at_zero = bp.speed_mps(500.0, 0.0, 10.0);
    let at_neg_dist = bp.speed_mps(500.0, -9.0, 10.0);
    assert!(
        (at_neg_dist - at_zero).abs() < 1.0e-9,
        "negative distance boosted blast speed above d=0: {at_neg_dist} vs {at_zero}"
    );
    assert_eq!(
        (BlastPush2d {
            radius_m: f32::INFINITY,
            ..bp
        })
        .speed_mps(500.0, 100.0, 10.0),
        0.0
    );
    assert_eq!(
        (BlastPush2d {
            max_speed_mps: -5.0,
            ..bp
        })
        .speed_mps(500.0, 0.5, 10.0),
        0.0
    );
    assert_eq!(
        (BlastPush2d {
            max_speed_mps: f32::NAN,
            ..bp
        })
        .speed_mps(500.0, 0.5, 10.0),
        0.0
    );

    // 2. pick_draw_bodies_2d at 20M px must not lose sub-pixel box offset to f32 ULP rounding.
    let body = DrawBody2d {
        id: "destruct-7-p1".to_owned(),
        state: PieceState2d::Intact,
        piece: Some(1),
        position: [20_000_000.0, 20_000_000.0],
        rotation: 0.0,
        boxes: vec![DrawBox2d {
            piece: 1,
            half: [0.4, 0.4],
            offset: [0.75, 0.0], // True X span: [20_000_000.35, 20_000_001.15]
        }],
        stress: 0.0,
        sag_px: 0.0,
    };
    let miss = pick_draw_bodies_2d([20_000_000.0, 20_000_000.0], 7, &[body], false);
    assert!(
        miss.is_empty(),
        "expected 0 hits 0.35 px outside box, got {miss:?}"
    );
}

#[test]
fn repro_s41_bug3_visibility_polygon_narrow_wedge_backside_false_hit_subpixel_fow_cell_and_full_pi_cone()
 {
    use engine_gpu_2d::{FogOfWarGrid2d, ShadowSegment2d, compute_visibility_polygon_2d};

    // 1. Nearby wall corner at x = +0.0005 creates a narrow ±1.5e-4 rad fan triangle with area2 > 1e-12.
    //    A point at [-1.0, 0.0] (behind the +X cone!) must NEVER test inside that +X triangle!
    let wall = [ShadowSegment2d::new([0.0005, 0.0], [0.0005, 1.0])];
    let cone_poly = compute_visibility_polygon_2d([0.0, 0.0], 10.0, &wall, Some((0.0, 0.4)), 0.1);
    assert!(
        !cone_poly.contains_point_world([-1.0, 0.0]),
        "point [-1.0, 0.0] behind +X visibility cone falsely matched narrow +X fan triangle!"
    );

    // 2. FogOfWarGrid2d::new must preserve valid positive sub-unit cell_size_px (matching serde TryFrom).
    let grid = FogOfWarGrid2d::new(4, 4, [0.0, 0.0], 0.25);
    assert_eq!(
        grid.world_size_px(),
        [1.0, 1.0],
        "FogOfWarGrid2d::new(4, 4, .., 0.25) clamped cell_size_px to 1.0: world_size={:?}",
        grid.world_size_px()
    );

    // 3. Full 360° cone `Some((0.0, PI))` must close the ring seamlessly across ±PI.
    let full_cone = compute_visibility_polygon_2d(
        [0.0, 0.0],
        50.0,
        &[],
        Some((0.0, std::f32::consts::PI)),
        0.1,
    );
    assert!(
        full_cone.closed_ring,
        "360-degree cone (half_rad == PI) must produce closed_ring = true without a back-seam gap"
    );
}

#[test]
fn repro_s41_bug4_skinned_mesh2d_flipped_uv_rect_swap_remap_and_from_grid_clean_uv_rect() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Bone2d, BoneTransform2d, Layer2d, Rig2d, SkinnedMesh2d, SpriteSwapOverride2d,
        SpriteSwapTable2d,
    };

    let rig = Rig2d {
        bones: vec![Bone2d {
            name: "root".to_owned(),
            parent: None,
            length_px: 10.0,
            rest_local: BoneTransform2d::default(),
        }],
        attachments: Vec::new(),
    };
    let mut swaps = SpriteSwapTable2d::default();
    swaps.overrides.insert(
        "cape".to_owned(),
        SpriteSwapOverride2d {
            texture: TextureSlotHandle::invalid(),
            uv_rect: [0.25, 0.0, 0.75, 1.0],
            tint: None,
            size_px: None,
        },
    );

    // 1. Mirrored source `uv_rect = [1.0, 0.0, 0.0, 1.0]` across 2 columns (`ix = 0, 1, 2`):
    //    swapped UVs MUST span `[0.25, 0.50, 0.75]`!
    let mut flipped = SkinnedMesh2d::from_grid(
        "cape",
        2,
        1,
        [0.0, 0.0],
        [20.0, 10.0],
        [1.0, 0.0, 0.0, 1.0],
        None,
        Layer2d::ACTORS,
    );
    flipped.bake_inverse_bind_poses(&rig);
    let mesh_flipped = flipped.deform(&rig, &rig.rest_pose(), [0.0, 0.0], false, Some(&swaps), 0.0);
    assert!(
        (mesh_flipped.vertices[0].uv[0] - 0.25).abs() < 1e-5
            && (mesh_flipped.vertices[1].uv[0] - 0.50).abs() < 1e-5
            && (mesh_flipped.vertices[2].uv[0] - 0.75).abs() < 1e-5,
        "flipped uv_rect collapsed under SpriteSwapTable2d: got [{}, {}, {}]",
        mesh_flipped.vertices[0].uv[0],
        mesh_flipped.vertices[1].uv[0],
        mesh_flipped.vertices[2].uv[0]
    );

    // 2. `from_grid` with NaN in `uv_rect` must store sanitized `clean_uv_rect` so swaps still remap cleanly!
    let mut nan_uv = SkinnedMesh2d::from_grid(
        "cape",
        2,
        1,
        [0.0, 0.0],
        [20.0, 10.0],
        [f32::NAN, 0.0, 1.0, 1.0],
        None,
        Layer2d::ACTORS,
    );
    assert!(
        nan_uv.uv_rect.iter().all(|u| u.is_finite()),
        "SkinnedMesh2d::from_grid stored unsanitized uv_rect: {:?}",
        nan_uv.uv_rect
    );
    nan_uv.bake_inverse_bind_poses(&rig);
    let mesh_nan = nan_uv.deform(&rig, &rig.rest_pose(), [0.0, 0.0], false, Some(&swaps), 0.0);
    assert!(
        (mesh_nan.vertices[2].uv[0] - 0.75).abs() < 1e-5,
        "swapped UV after NaN from_grid uv_rect collapsed to {}",
        mesh_nan.vertices[2].uv[0]
    );
}

#[test]
fn repro_s41_bug5_tilemap_hex_voronoi_4_over_3_metric_and_f64_wall_occluders() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{Camera2d, TileProjection2d, TilemapChunk2d};

    let chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [100.0, 100.0],
        4,
        4,
        2,
        2,
        TextureSlotHandle::invalid(),
    );
    assert_eq!(
        chunk.world_to_cell([98.0, 74.0], TileProjection2d::HexPointyTop),
        Some((0, 0)),
        "HexPointyTop mispicked interior corner of (0, 0) due to missing 4/3 ey^2 Voronoi weight"
    );
    assert_eq!(
        chunk.world_to_cell([74.0, 98.0], TileProjection2d::HexFlatTop),
        Some((0, 0)),
        "HexFlatTop mispicked interior corner of (0, 0) due to missing 4/3 ex^2 Voronoi weight"
    );

    let mut wide_chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [100_003.0, 16.0],
        1001,
        2,
        2,
        2,
        TextureSlotHandle::invalid(),
    );
    wide_chunk.set_tile(999, 0, 1);
    let cam = Camera2d {
        center: [99_903_016.0, 8.0],
        viewport_px: [32, 16],
        snap_to_texels: false,
    };
    let segs = wide_chunk.extract_wall_occluders(&cam, |id| id == 1);
    assert!(!segs.is_empty());
    let min_x = segs
        .iter()
        .map(|s| s.a_px[0].min(s.b_px[0]))
        .fold(f32::INFINITY, f32::min);
    assert!(
        (min_x - (-3.0)).abs() < 1e-3,
        "extract_wall_occluders must compute camera-local wall coords in f64 (expected -3.0, got {min_x})"
    );
}

#[test]
fn repro_s41_bug6_aseprite_indexed8_linked_cel_palette_cycle_and_utf8_string_boundary() {
    use engine_gpu_2d::{
        AseBlendMode, AseColorDepth, AseFrame2d, AseLayer2d, AsepriteDoc2d, encode_aseprite,
        parse_aseprite,
    };

    let wrap_chunk = |chunk_type: u16, payload: &[u8]| -> Vec<u8> {
        let total = u32::try_from(payload.len() + 6).unwrap();
        let mut b = Vec::with_capacity(payload.len() + 6);
        b.extend_from_slice(&total.to_le_bytes());
        b.extend_from_slice(&chunk_type.to_le_bytes());
        b.extend_from_slice(payload);
        b
    };
    let make_pal_chunk = |c1: [u8; 4]| -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&2u32.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&[0u8; 8]);
        for c in [[0, 0, 0, 0], c1] {
            p.extend_from_slice(&0u16.to_le_bytes());
            p.extend_from_slice(&c);
        }
        wrap_chunk(0x2019, &p)
    };
    let wrap_frame = |chunks: &[Vec<u8>]| -> Vec<u8> {
        let body_len: usize = chunks.iter().map(Vec::len).sum();
        let total = u32::try_from(16 + body_len).unwrap();
        let count = u32::try_from(chunks.len()).unwrap();
        let mut f = Vec::with_capacity(16 + body_len);
        f.extend_from_slice(&total.to_le_bytes());
        f.extend_from_slice(&0xF1FAu16.to_le_bytes());
        f.extend_from_slice(&u16::try_from(count).unwrap().to_le_bytes());
        f.extend_from_slice(&100u16.to_le_bytes());
        f.extend_from_slice(&[0u8; 2]);
        f.extend_from_slice(&count.to_le_bytes());
        for c in chunks {
            f.extend_from_slice(c);
        }
        f
    };

    let mut layer_p = Vec::new();
    layer_p.extend_from_slice(&1u16.to_le_bytes());
    layer_p.extend_from_slice(&0u16.to_le_bytes());
    layer_p.extend_from_slice(&[0u8; 8]);
    layer_p.push(255);
    layer_p.extend_from_slice(&[0u8; 3]);
    layer_p.extend_from_slice(&2u16.to_le_bytes());
    layer_p.extend_from_slice(b"bg");
    let layer_chunk = wrap_chunk(0x2004, &layer_p);

    let mut cel0_p = Vec::new();
    cel0_p.extend_from_slice(&0u16.to_le_bytes());
    cel0_p.extend_from_slice(&0i16.to_le_bytes());
    cel0_p.extend_from_slice(&0i16.to_le_bytes());
    cel0_p.push(255);
    cel0_p.extend_from_slice(&0u16.to_le_bytes());
    cel0_p.extend_from_slice(&0i16.to_le_bytes());
    cel0_p.extend_from_slice(&[0u8; 5]);
    cel0_p.extend_from_slice(&1u16.to_le_bytes());
    cel0_p.extend_from_slice(&1u16.to_le_bytes());
    cel0_p.push(1u8);
    let frame0 = wrap_frame(&[
        make_pal_chunk([220, 60, 40, 255]),
        layer_chunk,
        wrap_chunk(0x2005, &cel0_p),
    ]);

    let mut cel1_p = Vec::new();
    cel1_p.extend_from_slice(&0u16.to_le_bytes());
    cel1_p.extend_from_slice(&0i16.to_le_bytes());
    cel1_p.extend_from_slice(&0i16.to_le_bytes());
    cel1_p.push(255);
    cel1_p.extend_from_slice(&1u16.to_le_bytes()); // linked cel -> frame 0
    cel1_p.extend_from_slice(&0i16.to_le_bytes());
    cel1_p.extend_from_slice(&[0u8; 5]);
    cel1_p.extend_from_slice(&0u16.to_le_bytes());
    let frame1 = wrap_frame(&[
        make_pal_chunk([40, 210, 80, 255]),
        wrap_chunk(0x2005, &cel1_p),
    ]);

    let file_len = u32::try_from(128 + frame0.len() + frame1.len()).unwrap();
    let mut bytes = vec![0u8; 128];
    bytes[0..4].copy_from_slice(&file_len.to_le_bytes());
    bytes[4..6].copy_from_slice(&0xA5E0u16.to_le_bytes());
    bytes[6..8].copy_from_slice(&2u16.to_le_bytes());
    bytes[8..10].copy_from_slice(&1u16.to_le_bytes());
    bytes[10..12].copy_from_slice(&1u16.to_le_bytes());
    bytes[12..14].copy_from_slice(&8u16.to_le_bytes());
    bytes[14..18].copy_from_slice(&1u32.to_le_bytes());
    bytes[18..20].copy_from_slice(&100u16.to_le_bytes());
    bytes[32..34].copy_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&frame0);
    bytes.extend_from_slice(&frame1);

    let parsed = parse_aseprite(&bytes).unwrap();
    assert_eq!(parsed.composite_frame(0).unwrap(), vec![220, 60, 40, 255]);
    assert_eq!(
        parsed.composite_frame(1).unwrap(),
        vec![40, 210, 80, 255],
        "Indexed8 linked cel on frame 1 must re-expand against frame 1's updated palette!"
    );

    let mut long_name = "a".repeat(65_534);
    long_name.push('é'); // straddles byte 65_535!
    let doc = AsepriteDoc2d {
        width: 1,
        height: 1,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: Vec::new(),
        layers: vec![AseLayer2d {
            index: 0,
            name: long_name,
            visible: true,
            is_group: false,
            blend_mode: AseBlendMode::Normal,
            opacity: 255,
        }],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: Vec::new(),
        }],
        tags: Vec::new(),
        slices: Vec::new(),
    };
    let roundtrip = parse_aseprite(&encode_aseprite(&doc, false)).unwrap();
    assert!(
        !roundtrip.layers[0].name.contains('\u{FFFD}'),
        "push_ase_string split multi-byte UTF-8 across 65535-byte boundary"
    );
    assert_eq!(roundtrip.layers[0].name.len(), 65_534);
}

#[test]
fn repro_s42_bug3_rig2d_ik_parent_handedness_shortest_arc_wrap_and_100km_precision() {
    use engine_gpu_2d::{
        Bone2d, BoneTransform2d, FabrikIk2d, Rig2d, TwoBoneIk2d, lerp_angle_rad,
        solve_fabrik_ik_2d, solve_two_bone_ik_2d,
    };

    // 1. `lerp_angle_rad` at `t = 1.0` must wrap along the shortest arc continuously with `t -> 1.0-`.
    let wrapped = lerp_angle_rad(0.0, 5.6, 1.0);
    let near_one = lerp_angle_rad(0.0, 5.6, 0.9999);
    assert!(
        (wrapped - (5.6 - std::f32::consts::TAU)).abs() < 1.0e-5
            && (wrapped - near_one).abs() < 1.0e-3,
        "lerp_angle_rad(0.0, 5.6, 1.0) must wrap shortest-arc to -0.6831853, got {wrapped} (near_one={near_one})"
    );

    // 2. Local negative scale on root IK bone (`pose[1].scale = [-1.0, 1.0]`, parent scale `[1.0, 1.0]`):
    //    rotation handedness comes from PARENT world scale, not bone 1's own scale!
    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "pelvis".to_owned(),
                parent: None,
                length_px: 10.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "thigh".to_owned(),
                parent: Some(0),
                length_px: 12.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "shin".to_owned(),
                parent: Some(1),
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [-12.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "foot".to_owned(),
                parent: Some(2),
                length_px: 4.0,
                rest_local: BoneTransform2d {
                    pos_px: [-10.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };
    let mut pose = rig.rest_pose();
    pose[1].scale = [-1.0, 1.0];
    let res_ik = solve_two_bone_ik_2d(
        &rig,
        [0.0, 0.0],
        false,
        &mut pose,
        TwoBoneIk2d {
            root_bone: 1,
            mid_bone: 2,
            end_bone: 3,
            target_world_px: [12.0, 14.0],
            bend_clockwise: false,
            weight: 1.0,
        },
    );
    assert!(
        res_ik.solved && res_ik.residual_error_px < 0.05,
        "solve_two_bone_ik_2d with negative local root-bone scale must converge: got {res_ik:?}"
    );

    // 3. +100 km (`1.0e8 px`) world position with 3.0 px bones (`f32` ULP at 1e8 is 8.0 px!):
    let micro_rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "b0".to_owned(),
                parent: None,
                length_px: 3.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "b1".to_owned(),
                parent: Some(0),
                length_px: 3.0,
                rest_local: BoneTransform2d {
                    pos_px: [3.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "b2".to_owned(),
                parent: Some(1),
                length_px: 3.0,
                rest_local: BoneTransform2d {
                    pos_px: [3.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };
    let mut pose_far = micro_rig.rest_pose();
    let res_far = solve_two_bone_ik_2d(
        &micro_rig,
        [1.0e8, 0.0],
        false,
        &mut pose_far,
        TwoBoneIk2d {
            root_bone: 0,
            mid_bone: 1,
            end_bone: 2,
            target_world_px: [1.0e8 + 3.0, 4.0],
            bend_clockwise: true,
            weight: 1.0,
        },
    );
    let mut pose_fab = micro_rig.rest_pose();
    let res_fab = solve_fabrik_ik_2d(
        &micro_rig,
        [1.0e8, 0.0],
        false,
        &mut pose_fab,
        &FabrikIk2d {
            chain_bones: vec![0, 1, 2],
            target_world_px: [1.0e8 + 3.0, 4.0],
            bend_hint_clockwise: Some(true),
            max_iterations: 24,
            tolerance_px: 0.02,
            weight: 1.0,
        },
    );
    assert!(
        res_far.solved && res_far.residual_error_px < 0.05,
        "solve_two_bone_ik_2d collapsed 3px bones at +100km (1e8 px): {res_far:?}"
    );
    assert!(
        res_fab.solved && res_fab.residual_error_px < 0.1,
        "solve_fabrik_ik_2d collapsed 3px bones at +100km (1e8 px): {res_fab:?}"
    );
}

#[test]
fn repro_s42_bug4_sort_key2d_f64_ysort_at_100km_nan_world_y_foot_offset_and_canonical_quantize() {
    use engine_gpu::BlendMode;
    use engine_gpu_2d::{Layer2d, RenderLayer2d, SortKey2d, YSort2d};

    // 1. At +100 km (`world_y = 1.0e8`, f32 ULP = 8.0 px), foot_y = 1e8 - 3 vs 1e8 + 3 (6 px apart)
    //    must sort strictly by true foot Y (`upper < lower`), regardless of submission `sequence`!
    let upper_submitted_second = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        BlendMode::AlphaBlend,
        Some(YSort2d {
            elevation: 0.0,
            foot_offset_y: -3.0,
            z_bias: 0,
        }),
        1.0e8,
        0,
        1,
    );
    let lower_submitted_first = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        BlendMode::AlphaBlend,
        Some(YSort2d {
            elevation: 0.0,
            foot_offset_y: 3.0,
            z_bias: 0,
        }),
        1.0e8,
        0,
        0,
    );
    assert!(
        upper_submitted_second < lower_submitted_first,
        "6px Y-sort delta at +100km (1e8 px) must not collapse to identical f32 key and invert order"
    );

    // 2. Non-finite `world_y` sanitized to `0.0` must still honor valid finite `YSort2d::foot_offset_y`
    //    (matching `YSort2d::sort_key(f32::NAN)`).
    let nan_wy_pos_foot = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        BlendMode::AlphaBlend,
        Some(YSort2d {
            elevation: 0.0,
            foot_offset_y: 12.0,
            z_bias: 0,
        }),
        f32::NAN,
        0,
        0,
    );
    let zero_wy_zero_foot = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        BlendMode::AlphaBlend,
        Some(YSort2d {
            elevation: 0.0,
            foot_offset_y: 0.0,
            z_bias: 0,
        }),
        0.0,
        0,
        1,
    );
    assert!(
        zero_wy_zero_foot < nan_wy_pos_foot,
        "from_ysort(NaN, foot=+12) must sort at y=+12 (after y=0), matching YSort2d::sort_key"
    );

    // 3. `SortKey2d::new` must canonicalize non-finite `sort_y` (`NaN`) to `0.0` (after `-100.0`),
    //    not bucket `0` (`-16_384.0`)!
    let key_neg = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, -100.0, 0, 0);
    let key_nan = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, f32::NAN, 0, 0);
    let key_zero = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, 0.0, 0, 0);
    assert_eq!(key_nan, key_zero);
    assert!(key_neg < key_nan);
}

#[test]
fn repro_s42_bug5_ribbon_trail_and_lightning_arc_sanitize_sort_y_nan_points_and_100km_f64_extrusion()
 {
    use engine_gpu_2d::{Layer2d, LightningArc2d, RibbonTrail2d};

    // 1. `RibbonTrail2d::build_mesh` must sanitize non-finite `sort_y` and skip corrupted `NaN`
    //    sample points instead of spiking to `x = 0.0` and poisoning `u` coordinates with `NaN`.
    let ribbon = RibbonTrail2d {
        points_px: vec![[100.0, 10.0], [f32::NAN, 30.0], [100.0, 50.0]],
        head_width_px: 4.0,
        tail_width_px: 4.0,
        sort_y: f32::NAN,
        layer: Layer2d::FX,
        ..RibbonTrail2d::default()
    }
    .build_mesh();
    assert!(
        ribbon.sort_y.is_finite(),
        "RibbonTrail2d::build_mesh must sanitize non-finite sort_y, got {}",
        ribbon.sort_y
    );
    assert_eq!(ribbon.vertices.len(), 4);
    assert!(
        ribbon
            .vertices
            .iter()
            .all(|v| (v.pos_px[0] - 100.0).abs() <= 2.1),
        "corrupted NaN point must be filtered out rather than spiking to x=0: {:?}",
        ribbon.vertices
    );
    assert!(
        (ribbon.vertices[2].uv[0] - 1.0).abs() < 1.0e-4,
        "tail UV u must reach 1.0 instead of NaN-collapsing to 0.0: {:?}",
        ribbon.vertices[2].uv
    );

    // 2. `LightningArc2d::build_mesh` at +100 km (`1.0e8 px`, f32 ULP = 8.0 px) with `jitter = 0`
    //    along an exact 45-degree 16px bolt (`1e8 + 16.0` is exact in f32; `segments = 16`, 1px step):
    //    segment normals in `f64` must stay 45-degree (`[-1/sqrt(2), +1/sqrt(2)]`, so
    //    `y_left - y_right = glow_width / sqrt(2)`), NOT axis-aligned vertical (`y_left == y_right`)
    //    from `f32` intermediate point snapping!
    let arc = LightningArc2d {
        start_px: [1.0e8, 0.0],
        end_px: [1.0e8 + 16.0, 16.0],
        segments: 16,
        jitter_px: 0.0,
        core_width_px: 4.0,
        glow_width_px: 8.0,
        sort_y: f32::INFINITY,
        ..LightningArc2d::default()
    }
    .build_mesh();
    assert!(arc.sort_y.is_finite());
    let head_dy = (arc.vertices[0].pos_px[1] - arc.vertices[1].pos_px[1]).abs();
    assert!(
        (head_dy - 8.0 * std::f32::consts::FRAC_1_SQRT_2).abs() < 0.25,
        "LightningArc2d at +100km snapped f64 bolt points to f32 before extrusion: head_dy={head_dy}"
    );
}

#[test]
fn repro_s42_bug6_foliage_sway2d_100km_time_phase_wide_miniature_shear_and_strip_nan_guard() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        Sprite2d, SwayClock2d, apply_sway_shear_2d, strip_sway_shear_2d, sway_offset_2d,
    };

    // 1. At +100 km (`world_x = 1.0e8`), advancing `time_secs` by `0.7s` (`0.7 * 1.0 = 0.7 rad`)
    //    must animate `sway_offset_2d` instead of being absorbed into `f32` `world_x * spatial_freq`!
    let c0 = SwayClock2d {
        time_secs: 0.0,
        frequency: 1.0,
        spatial_frequency: 0.25,
        texel_zoom: 4.0,
    };
    let c1 = SwayClock2d {
        time_secs: 0.7,
        ..c0
    };
    let off0 = sway_offset_2d(10.0, 1.0e8, c0);
    let off1 = sway_offset_2d(10.0, 1.0e8, c1);
    assert!(
        (off1 - off0).abs() >= 1.0,
        "sway_offset_2d froze over time at +100km (1e8 px): off0={off0}, off1={off1}"
    );

    // 2. `apply_sway_shear_2d` must cancel `ax_x` cleanly (`new_ay_x = -dx / pivot_y` in f64)
    //    without overflowing `pivot_y * ax_x` on `1e20` or underflowing to `0` on `1e-25`.
    let wide = apply_sway_shear_2d([[1.0e20, 0.0], [0.0, 1.0e20]], [0.0, 1.0e20], false, 1.0e20)
        .expect("wide 1e20 shear must succeed");
    assert!(
        (wide[1][0] - (-1.0)).abs() < 1.0e-5,
        "wide shear expected new_ay_x = -1.0, got {wide:?}"
    );
    let tiny = apply_sway_shear_2d(
        [[1.0e-25, 0.0], [0.0, 1.0e-25]],
        [0.0, 1.0e-25],
        false,
        1.0e-25,
    )
    .expect("miniature 1e-25 shear must not underflow pivot_y * ax_x to 0");
    assert!(
        (tiny[1][0] - (-1.0)).abs() < 1.0e-5,
        "miniature shear expected new_ay_x = -1.0, got {tiny:?}"
    );

    // 3. `strip_sway_shear_2d` must return `None` when shear lane `linear[1][0]` is NaN/Inf.
    assert_eq!(
        strip_sway_shear_2d([[16.0, 0.0], [f32::NAN, 16.0]]),
        None,
        "strip_sway_shear_2d must reject NaN shear component"
    );
    assert_eq!(
        strip_sway_shear_2d([[16.0, 0.0], [f32::INFINITY, 16.0]]),
        None,
        "strip_sway_shear_2d must reject Inf shear component"
    );

    // 4. `Sprite2d::apply_foliage_sway` must not corrupt `pos_px[0]` via `f32` `pos * zt` quantization!
    let mut sp = Sprite2d::new(
        TextureSlotHandle::invalid(),
        [10_000_001.0, 50.0],
        [16.0, 32.0],
    );
    sp.pivot_uv = [0.5, 1.0];
    sp.apply_foliage_sway(10.0, c1);
    assert!(
        (sp.pos_px[0] - 10_000_001.0).abs() <= 0.25,
        "apply_foliage_sway snapped pos_px[0] by f32 ULP: got {}",
        sp.pos_px[0]
    );
}

#[test]
fn repro_s43_bug3_vector_shape2d_wide_overflow_nan_sanitization_1e15_hit_and_large_angle_sync() {
    use engine_gpu_2d::{VectorShape2d, shapes::pack_gpu_sdf_shape};

    // 1. Wide finite overflow & NaN sanitization across VectorShape2d builders:
    let mut rect_wide =
        VectorShape2d::rounded_rect([2.0e38, 2.0e38], [2.0e38, 2.0e38], f32::NAN, [f32::NAN; 4])
            .with_stroke(f32::NAN, [f32::NAN; 4])
            .with_shadow([f32::NAN; 2], f32::NAN, [f32::NAN; 4]);
    rect_wide.aa_width_px = f32::NAN;
    assert!(
        rect_wide.center_px.iter().all(|v| v.is_finite()) && rect_wide.sort_y.is_finite(),
        "wide rounded_rect overflowed center/sort_y: {rect_wide:?}"
    );
    assert!(
        rect_wide.param_px.is_finite()
            && rect_wide.stroke_width_px.is_finite()
            && rect_wide.shadow_blur_px.is_finite()
            && rect_wide.shadow_offset_px.iter().all(|v| v.is_finite())
            && rect_wide.fill_rgba.iter().all(|v| v.is_finite())
            && rect_wide.stroke_rgba.iter().all(|v| v.is_finite())
            && rect_wide.shadow_rgba.iter().all(|v| v.is_finite()),
        "NaN builder inputs leaked into VectorShape2d: {rect_wide:?}"
    );

    // 2. Symmetric large-coordinate hit-testing at 1e15 (must not asymmetrically clamp center to 1e12):
    let far_circle = VectorShape2d::circle([1.0e15, 0.0], 10.0, [1.0; 4]);
    assert!(
        far_circle.contains_point([1.0e15, 0.0]),
        "circle at 1e15 must contain its own center"
    );
    assert!(
        !far_circle.contains_point([1.0e12, 0.0]),
        "circle at 1e15 must not phantom-hit 1e12"
    );

    // 3. CPU signed_distance_px vs GPU pack_gpu_sdf_shape cos/sin parity at rotation_rad = 1.0e6:
    let rot_shape =
        VectorShape2d::rounded_rect([0.0, 0.0], [40.0, 10.0], 2.0, [1.0; 4]).with_rotation(1.0e6);
    let packed = pack_gpu_sdf_shape(&rot_shape);
    let (exp_sin_d, exp_cos_d) = f64::from(1.0e6_f32)
        .rem_euclid(std::f64::consts::TAU)
        .sin_cos();
    #[allow(clippy::cast_possible_truncation)]
    let (exp_sin, exp_cos) = (exp_sin_d as f32, exp_cos_d as f32);
    assert!(
        (packed.rot_kind_param[0] - exp_cos).abs() < 1.0e-6
            && (packed.rot_kind_param[1] - exp_sin).abs() < 1.0e-6,
        "pack_gpu_sdf_shape f32 sin_cos diverged from f64 CPU signed_distance_px at 1e6 rad: got {:?}",
        packed.rot_kind_param
    );
}

#[test]
fn repro_s43_bug4_msdf_font2d_100km_pen_advance_line0_inf_spacing_nan_and_style_sanitization() {
    use engine_gpu_2d::{
        RichTextSpan2d, SdfFontHandle2d, SdfTextStyle2d, TextAlign2d,
        ttf_msdf::{
            MsdfBakeConfig2d, TtfGlyphInput2d, bake_ttf_msdf_atlas,
            encode_minimal_ttf_with_kerning, parse_ttf,
        },
    };

    let rect_contour = vec![vec![
        (100, 0, true),
        (500, 0, true),
        (500, 700, true),
        (100, 700, true),
    ]];
    let glyphs = vec![
        TtfGlyphInput2d {
            ch: 'M',
            advance_width: 600,
            left_side_bearing: 100,
            contours: rect_contour.clone(),
        },
        TtfGlyphInput2d {
            ch: 'A',
            advance_width: 600,
            left_side_bearing: 100,
            contours: rect_contour,
        },
    ];
    let ttf_bytes = encode_minimal_ttf_with_kerning(1000, 800, -200, &glyphs, &[]);
    let ttf = parse_ttf(&ttf_bytes).unwrap();
    let font = bake_ttf_msdf_atlas(&ttf, &['M', 'A'], &MsdfBakeConfig2d::default()).unwrap();
    let dummy_handle: SdfFontHandle2d = serde_json::from_str("0").unwrap();

    // 1. +100 km (`1.0e8 px`, f32 ULP = 8.0 px, half-ULP = 4.0 px): at `font_size_px = 4.0`,
    //    each glyph advances `0.6 * 4.0 = 2.4 px < 4.0 px`! Accumulating `pen_x` in `f32`
    //    freezes all 20 glyphs at `1.0e8` (`span_100km == 0.0` instead of `~48 px`)!
    let style = SdfTextStyle2d {
        font_size_px: 4.0,
        align: TextAlign2d::Left,
        ..SdfTextStyle2d::default()
    };
    let text = "MMMMMMMMMMMMMMMMMMMM";
    let mut quads_origin = Vec::new();
    let mut quads_100km = Vec::new();
    font.emit_text(dummy_handle, text, [0.0, 0.0], &style, 1, &mut quads_origin);
    font.emit_text(
        dummy_handle,
        text,
        [1.0e8, 1.0e8],
        &style,
        1,
        &mut quads_100km,
    );
    assert_eq!(quads_origin.len(), 20);
    let span_origin =
        quads_origin.last().unwrap().pos_px[0] - quads_origin.first().unwrap().pos_px[0];
    let span_100km = quads_100km.last().unwrap().pos_px[0] - quads_100km.first().unwrap().pos_px[0];
    assert!(
        span_100km > span_origin * 0.8,
        "+100km 20-glyph span collapsed due to f32 pen freeze: origin_span={span_origin}, 100km_span={span_100km}"
    );

    // 2. Multi-line wrapped rich text at +100 km must advance Y across 10 lines:
    let mut rich_quads = Vec::new();
    let (_, bounds) = font.emit_rich_text_wrapped(
        dummy_handle,
        &[RichTextSpan2d {
            text: "A\nA\nA\nA\nA\nA\nA\nA\nA\nA".to_owned(),
            fill_rgba: [1.0; 4],
            outline_rgba: None,
            scale: 1.0,
        }],
        [1.0e8, 1.0e8],
        1000.0,
        &style,
        None,
        1,
        &mut rich_quads,
    );
    let y_span = rich_quads.last().unwrap().pos_px[1] - rich_quads.first().unwrap().pos_px[1];
    assert!(
        bounds[1] > 20.0 && y_span > 20.0,
        "10-line rich text collapsed at +100km: bounds={bounds:?}, y_span={y_span}"
    );

    // 3. `extra_line_spacing_px = f32::MAX` (`0.0 * Inf = NaN` on line 0!) + NaN style fields:
    let bad_style = SdfTextStyle2d {
        font_size_px: 16.0,
        extra_line_spacing_px: f32::MAX,
        outline_width_sdf: f32::NAN,
        softness: f32::NAN,
        shadow_offset_px: [f32::NAN, f32::INFINITY],
        fill_rgba: [f32::NAN; 4],
        outline_rgba: [f32::NAN; 4],
        shadow_rgba: [f32::NAN; 4],
        sort_y: f32::NAN,
        ..SdfTextStyle2d::default()
    };
    let mut bad_quads = Vec::new();
    font.emit_text(
        dummy_handle,
        "MA",
        [0.0, 0.0],
        &bad_style,
        1,
        &mut bad_quads,
    );
    assert!(!bad_quads.is_empty());
    assert!(
        bad_quads
            .iter()
            .all(|q| q.pos_px.iter().all(|v| v.is_finite())
                && q.outline_width_sdf.is_finite()
                && q.softness.is_finite()
                && q.shadow_offset_uv.iter().all(|v| v.is_finite())
                && q.fill_rgba.iter().all(|v| v.is_finite())
                && q.outline_rgba.iter().all(|v| v.is_finite())
                && q.shadow_rgba.iter().all(|v| v.is_finite())
                && q.sort_y.is_finite()),
        "emit_text leaked NaN/Inf into SdfGlyphQuad2d: {bad_quads:?}"
    );
}

#[test]
fn repro_s43_bug5_psd_8b64_extra_preserves_luni_flattened_section5_decodes_and_missing_rgb_errors()
{
    use engine_gpu_2d::psd::{PsdError, parse_psd};

    // 1. Flattened PSD (`lm_len == 0`) with Section 5 Raw planar RGB [200, 100, 50] on 2x1 canvas:
    let mut flat = Vec::new();
    flat.extend_from_slice(b"8BPS");
    flat.extend_from_slice(&1_u16.to_be_bytes());
    flat.extend_from_slice(&[0_u8; 6]);
    flat.extend_from_slice(&3_u16.to_be_bytes()); // 3 channels (RGB)
    flat.extend_from_slice(&1_u32.to_be_bytes()); // height = 1
    flat.extend_from_slice(&2_u32.to_be_bytes()); // width = 2
    flat.extend_from_slice(&8_u16.to_be_bytes()); // depth = 8
    flat.extend_from_slice(&3_u16.to_be_bytes()); // RGB mode = 3
    flat.extend_from_slice(&0_u32.to_be_bytes()); // color mode len = 0
    flat.extend_from_slice(&0_u32.to_be_bytes()); // image resources len = 0
    flat.extend_from_slice(&0_u32.to_be_bytes()); // layer & mask len = 0 (flattened!)
    flat.extend_from_slice(&0_u16.to_be_bytes()); // Section 5 compression = 0 (Raw)
    flat.extend_from_slice(&[200, 200, 100, 100, 50, 50]);
    let doc_flat = parse_psd(&flat).expect("flattened PSD must decode Section 5 Background");
    assert_eq!(doc_flat.layers.len(), 1);
    assert_eq!(&doc_flat.layers[0].rgba8[0..4], &[200, 100, 50, 255]);

    // 2. Layer extra data containing an `8B64` block (8-byte u64 length) before `8BIM` + `luni` ("火"):
    let mut psd = Vec::new();
    psd.extend_from_slice(b"8BPS\x00\x01\x00\x00\x00\x00\x00\x00\x00\x03");
    psd.extend_from_slice(&1_u32.to_be_bytes());
    psd.extend_from_slice(&1_u32.to_be_bytes());
    psd.extend_from_slice(&8_u16.to_be_bytes());
    psd.extend_from_slice(&3_u16.to_be_bytes());
    psd.extend_from_slice(&0_u32.to_be_bytes());
    psd.extend_from_slice(&0_u32.to_be_bytes());
    let mut layer_info = Vec::new();
    layer_info.extend_from_slice(&1_i16.to_be_bytes());
    for b in [0_i32, 0, 1, 1] {
        layer_info.extend_from_slice(&b.to_be_bytes());
    }
    layer_info.extend_from_slice(&3_u16.to_be_bytes());
    for ch in 0..3_i16 {
        layer_info.extend_from_slice(&ch.to_be_bytes());
        layer_info.extend_from_slice(&3_u32.to_be_bytes());
    }
    layer_info.extend_from_slice(b"8BIMnorm\xff\x00\x00\x00");
    let mut extra = Vec::new();
    extra.extend_from_slice(&0_u32.to_be_bytes());
    extra.extend_from_slice(&0_u32.to_be_bytes());
    extra.extend_from_slice(&[1, b'?', 0, 0]);
    extra.extend_from_slice(b"8B64LMsk");
    extra.extend_from_slice(&4_u64.to_be_bytes());
    extra.extend_from_slice(&[0_u8; 4]);
    extra.extend_from_slice(b"8BIMluni");
    extra.extend_from_slice(&6_u32.to_be_bytes());
    extra.extend_from_slice(&1_u32.to_be_bytes());
    extra.extend_from_slice(&0x706B_u16.to_be_bytes());
    layer_info.extend_from_slice(&u32::try_from(extra.len()).unwrap().to_be_bytes());
    layer_info.extend_from_slice(&extra);
    for v in [10_u8, 20, 30] {
        layer_info.extend_from_slice(&[0, 0, v]);
    }
    if layer_info.len() % 2 != 0 {
        layer_info.push(0);
    }
    let mut lm = Vec::new();
    lm.extend_from_slice(&u32::try_from(layer_info.len()).unwrap().to_be_bytes());
    lm.extend_from_slice(&layer_info);
    psd.extend_from_slice(&u32::try_from(lm.len()).unwrap().to_be_bytes());
    psd.extend_from_slice(&lm);
    psd.extend_from_slice(&[0, 0, 0, 0, 0]);
    let doc_luni = parse_psd(&psd).unwrap();
    assert_eq!(doc_luni.layers[0].name, "火");

    // 3. Non-empty RGB layer with duplicate channel 1 & missing channel 2 (Blue) must fail cleanly:
    let mut bad_ch = psd;
    let ch2_pos = bad_ch
        .windows(6)
        .position(|w| w == [0, 2, 0, 0, 0, 3])
        .unwrap();
    bad_ch[ch2_pos + 1] = 1;
    assert!(matches!(
        parse_psd(&bad_ch),
        Err(PsdError::InvalidChannelData { .. })
    ));
}

#[test]
fn repro_s43_bug6_lighting_25d_100km_translation_invariance_and_zero_intensity_shadow_light_filter()
{
    use engine_gpu_2d::{
        light_proxy2d::{
            DirectionalRigLight2d, ExitGroup2d, LightingSettings2d, PaintedLightingRig2d,
            PartShape2d, ProxyPart2d, ReferenceRig2d, SkyRig2d,
        },
        lighting_25d::{
            ContactMaskCpu2d, CpuCaster2d, ExitSets2d, IRect2d, LitFrameCpu2d, MapBuild2d,
            OcclusionMapCpu2d, ReceiverMode2d, SpriteAlpha2d, SpriteReceiver2d,
            light_ground_cpu_2d, light_sprite_cpu_2d,
        },
        proxy_occlusion2d::{ExtractedDirectionalLight2d, select_shadow_lights_2d},
    };

    let l = DirectionalRigLight2d {
        l: [
            -std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        d: [1.0, 0.0],
        ci: [0.8, 0.8, 0.8],
    };
    let sky = SkyRig2d {
        sky: [0.2, 0.2, 0.2],
        bounce: [0.1, 0.1, 0.1],
    };
    let rig = PaintedLightingRig2d {
        lights: vec![l],
        sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: false,
        reference: ReferenceRig2d {
            lights: vec![l],
            sky,
        },
    };
    let settings = LightingSettings2d::default();

    let eval_at_base = |base: i32| -> ([u8; 3], u8, [u8; 3]) {
        // Narrow 2px-wide pillar `[base + 1, base + 3)` of height 12 px at `foot = [base + 2, base + 2]`.
        // At `base = 100_000_000`, `100_000_001` and `100_000_003` both round to `100_000_000.0_f32`!
        let parts = [ProxyPart2d::new(PartShape2d::Box {
            min: [-1.0, -2.0, 0.0],
            max: [1.0, 2.0, 12.0],
        })
        .in_exit_group(ExitGroup2d(0))];
        let exits = ExitSets2d::new(&parts);
        let alpha = [255_u8; 16];
        let caster = CpuCaster2d {
            foot: [base + 2, base + 2],
            group: 1,
            parts: &parts,
            alpha: SpriteAlpha2d {
                alpha: &alpha,
                width: 4,
                height: 4,
                pivot: [2, 4],
            },
            alpha_cutoff: 0.03,
        };
        let rect = IRect2d::new(base - 4, base - 4, base + 20, base + 12);
        let map = OcclusionMapCpu2d::build(&[caster], l.d, rect, &MapBuild2d::default());
        let contact = ContactMaskCpu2d::new(&[], rect);
        let maps = [Some(&map)];
        let frame = LitFrameCpu2d {
            rig: &rig,
            maps: &maps,
            perturbed: &[],
            contact: &contact,
            lamps: &[],
            spot_lamps: &[],
            settings: &settings,
        };
        let ground_grid = IRect2d::new(base + 5, base + 1, base + 6, base + 2);
        let g = light_ground_cpu_2d(&[[200, 200, 200]], ground_grid, &frame);
        let recv = SpriteReceiver2d {
            foot: [base + 2, base + 2],
            pivot: [1, 4],
            width: 2,
            height: 4,
            group: 1,
            mode: ReceiverMode2d::Proxy,
            parts: &parts,
            exits: &exits,
            mask: None,
            normal_strength: 0.0,
            wrap: 0.5,
            readability_floor: 0.0,
            emissive: None,
        };
        let s = light_sprite_cpu_2d(&recv, &[200_u8; 32], &frame);
        (g[0].shade.out, g[0].shadowed, s[0].shade.out)
    };

    // 1. Exact translation invariance between near-origin (`100`) and `+100 km` (`100_000_000`):
    let (g_near, sh_near, s_near) = eval_at_base(100);
    let (g_100km, sh_100km, s_100km) = eval_at_base(100_000_000);
    assert_eq!(
        (sh_near, g_near),
        (sh_100km, g_100km),
        "+100km ground shadow/lighting diverged from near-origin"
    );
    assert_eq!(
        s_near, s_100km,
        "+100km sprite self-exit/lighting diverged from near-origin"
    );

    // 2. Zero/negative intensity shadow-flagged directional lights must NOT hijack shadow-map slots:
    let off_sun = ExtractedDirectionalLight2d {
        stable_id: 1,
        direction: [0.5, -0.5, 0.7],
        color: [1.0, 1.0, 1.0],
        intensity: 0.0,
        shadows: true,
    };
    assert_eq!(
        select_shadow_lights_2d(&[off_sun], &settings),
        [None, None],
        "zero-intensity directional light must not hijack a shadow-map slot"
    );
}

#[test]
fn repro_s45_bug3_unproject_window_pin_2d_matches_integer_scaled_ui_texel_centers_and_clip_rules() {
    use engine_gpu_2d::{
        ExtractedUi2d, PinSpace2d, UiQuad2d, UiTarget2d, ViewportConfig2d, ViewportLayout2d,
        unproject_window_pin_2d,
    };

    let layout = ViewportLayout2d::compute(&ViewportConfig2d::default(), [1280, 720]);
    let ui_target = UiTarget2d::from_scale([1280, 720], 4, u32::MAX); // S_ui = 4 -> 320x180 logical UI
    let mut ui = ExtractedUi2d::default();

    // 1. Quad 0 has non-finite `uv_rect`: `UiLayer2dPass` discards it (`clip_ui_quad_2d` returns `None`),
    //    so it must NEVER intercept window pins!
    ui.quads.push(UiQuad2d {
        rect_px: [0.0, 0.0, 320.0, 180.0],
        uv_rect: [f32::NAN, 0.0, 1.0, 1.0],
        tint_rgba: [1.0, 1.0, 1.0, 1.0],
        texture: None,
        clip_rect_px: None,
    });
    // 2. Quad 1 has fractional `rect_px = [10.6, 10.0, 5.0, 5.0]`: logical UI texel `(10, 10)` has
    //    rasterization center `(10.5, 10.5)` which is `< 10.6`, so `ui_canvas` texel `(10, 10)` is
    //    transparent (`World2d`) across physical pixels `x = 40..44, y = 40..44` (including `x = 43.0`)!
    ui.quads.push(UiQuad2d {
        rect_px: [10.6, 10.0, 5.0, 5.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        tint_rgba: [1.0, 0.2, 0.2, 1.0],
        texture: None,
        clip_rect_px: None,
    });
    // 3. Quad 2 has fractional `rect_px = [20.4, 10.0, 5.0, 5.0]`: logical UI texel `(20, 10)` has
    //    rasterization center `(20.5, 10.5) >= 20.4`, so `UI_COMPOSITE_2D_WGSL` paints solid UI across
    //    the entire `4x4` physical pixel block `x = 80..84, y = 40..44` (including `x = 80.25`)!
    ui.quads.push(UiQuad2d {
        rect_px: [20.4, 10.0, 5.0, 5.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        tint_rgba: [0.2, 1.0, 0.2, 1.0],
        texture: None,
        clip_rect_px: None,
    });

    let miss = unproject_window_pin_2d(
        [43.0, 42.0],
        &layout,
        [0, 0],
        [0.0, 0.0],
        1,
        None,
        Some((&ui_target, &ui)),
    )
    .unwrap();
    assert_eq!(
        miss.space,
        PinSpace2d::World2d,
        "uncovered UI logical texel (10,10) must fall through to World2d instead of hitting discarded/uncovered UI quad: {miss:?}"
    );

    let hit = unproject_window_pin_2d(
        [80.25, 42.0],
        &layout,
        [0, 0],
        [0.0, 0.0],
        1,
        None,
        Some((&ui_target, &ui)),
    )
    .unwrap();
    assert_eq!(
        hit.space,
        PinSpace2d::Ui,
        "covered UI logical texel (20,10) block x=80..84 must resolve to PinSpace2d::Ui"
    );
    assert_eq!(hit.ui_quad_index, Some(2));
}

#[test]
fn repro_s45_bug4_surface_cache2d_overlapping_spans_override_cleanly_and_oob_source_rect_falls_back()
 {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        LitSpriteInput2d, MaterialBlend2d, MaterialDef, MaterialLibrary2d, MaterialParameter2d,
        MaterialStage2d, MaterialUniformDef2d, ProxySpriteSource2d, SurfaceBinding2d,
        SurfaceBudget2d, SurfaceCache2d, SurfaceSpan2d,
    };

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mut mats = MaterialLibrary2d::new(&mut gpu).unwrap();
    for (id, rgb) in [("mat_red", [1.0, 0.0, 0.0]), ("mat_blue", [0.0, 0.0, 1.0])] {
        mats.register(
            &mut gpu,
            MaterialDef {
                id: id.to_owned(),
                shader: format!("materials/{id}.wgsl"),
                stage: MaterialStage2d::Surface,
                blend: MaterialBlend2d::Replace,
                vertex_hook: false,
                uniforms: vec![MaterialUniformDef2d {
                    name: "tint".to_owned(),
                    default: MaterialParameter2d::Vec4([rgb[0], rgb[1], rgb[2], 1.0]),
                }],
                textures: Vec::new(),
            },
            "fn material_fragment(_p: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    let t = param_tint();\n    return vec4<f32>(base.rgb * t.rgb, base.a * t.a);\n}",
            &[],
        )
        .unwrap();
    }

    let src_tex = gpu
        .create_texture(&TextureDesc {
            label: "s45_b4_src".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d_mip(src_tex, 0, &[255_u8; 4 * 4 * 4])
        .unwrap();
    let good_sprite = LitSpriteInput2d::ground_rgba(1, src_tex, [4, 4], [0.0, 0.0]);
    let mut oob_rect_sprite = good_sprite.clone();
    oob_rect_sprite.stable_id = 2;
    oob_rect_sprite.source_rect = [2, 2, 4, 4]; // 2 + 4 = 6 > 4 (out of bounds!)

    let mut cache_overlap = SurfaceCache2d::new(SurfaceBudget2d::default());
    let mut cache_single = SurfaceCache2d::new(SurfaceBudget2d::default());
    let mut out_ov = Vec::new();
    let mut out_blue = Vec::new();

    let mut enc = gpu.create_encoder("s45_b4_enc");
    // Overlapping spans: [0..2] = mat_red (turns R=255, G=0, B=0), then [0..1] = mat_blue (must override
    // sprite 0 to pure blue R=0, G=0, B=255 against `raw_sprites[0]`, NOT double-shade red*blue -> black [0,0,0]!)
    // AND sprite 1 has OOB `source_rect = [2, 2, 4, 4]` which must fall back cleanly instead of aborting the frame!
    let spans_overlap = [
        SurfaceSpan2d {
            sprite_range: [0, 2],
            binding: SurfaceBinding2d::new("mat_red"),
        },
        SurfaceSpan2d {
            sprite_range: [0, 1],
            binding: SurfaceBinding2d::new("mat_blue"),
        },
    ];
    let rep_ov = cache_overlap
        .prepare_lit_sprites(
            &mut gpu,
            &mut enc,
            &mut mats,
            &[good_sprite.clone(), oob_rect_sprite],
            &spans_overlap,
            &mut out_ov,
        )
        .expect("OOB source_rect must fall back cleanly without aborting frame");
    assert_eq!(
        rep_ov.budget_fallbacks, 1,
        "OOB source_rect sprite must increment budget_fallbacks"
    );

    cache_single
        .prepare_lit_sprites(
            &mut gpu,
            &mut enc,
            &mut mats,
            &[good_sprite],
            &[SurfaceSpan2d::single(0, SurfaceBinding2d::new("mat_blue"))],
            &mut out_blue,
        )
        .unwrap();
    gpu.try_submit(enc).unwrap();

    let ProxySpriteSource2d::Rgba { texture: tex_ov } = out_ov[0].source else {
        panic!("expected Rgba page texture");
    };
    let ProxySpriteSource2d::Rgba { texture: tex_bl } = out_blue[0].source else {
        panic!("expected Rgba page texture");
    };
    let px_ov = gpu.readback_rgba8(tex_ov).unwrap();
    let px_bl = gpu.readback_rgba8(tex_bl).unwrap();
    assert_eq!(
        px_ov,
        px_bl,
        "overlapping SurfaceSpan2d double-shaded mat_red * mat_blue (got {:?}) instead of overriding against raw_sprites[0] ({:?})",
        &px_ov[0..4],
        &px_bl[0..4]
    );

    cache_overlap.destroy(&mut gpu);
    cache_single.destroy(&mut gpu);
    mats.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(src_tex).unwrap();
}

#[test]
fn repro_s45_bug5_skinned_mesh2d_100km_f64_local_deform_nan_fallback_and_dedup_autobind() {
    use engine_gpu_2d::{Bone2d, BoneTransform2d, Layer2d, Rig2d, SkinnedMesh2d};

    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "spine".to_owned(),
                parent: None,
                length_px: 12.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "head".to_owned(),
                parent: Some(0),
                length_px: 10.0,
                rest_local: BoneTransform2d {
                    pos_px: [12.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };

    // 1. Duplicate `bone_indices` `[0, 0, 0, 0, 1]` in `auto_bind_to_rig` must deduplicate so bone 1 is not starved!
    let mut mesh = SkinnedMesh2d::from_grid(
        "cape",
        4,
        2,
        [0.0, -5.0],
        [20.0, 10.0],
        [0.0, 0.0, 1.0, 1.0],
        None,
        Layer2d::ACTORS,
    );
    mesh.auto_bind_to_rig(&rig, &[0, 0, 0, 0, 1], 4.0);
    assert!(
        mesh.vertices.iter().any(|v| {
            v.bone_indices
                .iter()
                .zip(v.bone_weights.iter())
                .any(|(&bi, &bw)| bi == 1 && bw > 0.05)
        }),
        "duplicate bone_indices starved bone 1 out of top-4 weights"
    );

    // 2. `+100 km` (`1.0e8 px`, where 1 f32 ULP = 8.0 px): `deform` must evaluate bone skinning in
    //    rig-local `f64` before adding `root_pos_px` once, so 5 px grid columns never suffer triple
    //    `f32` bone-origin + matrix quantization (`<= 4.01 px` half-ULP final rounding, vs `> 6.5 px` today)!
    let poses = vec![
        BoneTransform2d {
            pos_px: [0.0, 0.0],
            rotation_rad: 0.35,
            scale: [1.0, 1.0],
        },
        BoneTransform2d {
            pos_px: [12.0, 0.0],
            rotation_rad: -0.25,
            scale: [1.0, 1.0],
        },
    ];
    let origin_draw = mesh.deform(&rig, &poses, [0.0, 0.0], false, None, 0.0);
    let far_root = [1.0e8_f32, 1.0e8_f32];
    let far_draw = mesh.deform(&rig, &poses, far_root, false, None, 0.0);
    for (v0, vf) in origin_draw.vertices.iter().zip(far_draw.vertices.iter()) {
        let rel_x = f64::from(vf.pos_px[0]) - f64::from(far_root[0]);
        let rel_y = f64::from(vf.pos_px[1]) - f64::from(far_root[1]);
        assert!(
            (rel_x - f64::from(v0.pos_px[0])).abs() <= 4.01
                && (rel_y - f64::from(v0.pos_px[1])).abs() <= 4.01,
            "+100km deform suffered multi-stage f32 quantization: origin={:?}, far_rel=({rel_x}, {rel_y})",
            v0.pos_px
        );
    }

    // 3. Non-finite `inverse_bind_poses` must fall back to `clean_root + bind_pos` instead of `(0, 0)`!
    let mut nan_mesh = mesh.clone();
    nan_mesh.inverse_bind_poses = vec![[f32::NAN; 6], [f32::NAN; 6]];
    let nan_draw = nan_mesh.deform(&rig, &poses, [500.0, 300.0], false, None, 0.0);
    assert!(
        nan_draw.vertices.iter().all(|v| v.pos_px[0] >= 490.0),
        "NaN inverse_bind_poses teleported vertices to (0, 0) instead of fallback_pos around [500, 300]: {:?}",
        nan_draw.vertices[0].pos_px
    );
}

#[test]
fn repro_s45_bug6_fow_weather_water_and_distortion_2d_preserve_subpixel_precision_at_100km() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Camera2d, FogOfWar2dPass, FogOfWar2dSettings, FogOfWarGrid2d, Layer2d, Renderer2d,
        Renderer2dConfig, Sprite2d, Water2dRegion, Weather2dSettings,
    };

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let white_slot = renderer
        .register_rgba8_texture(&mut gpu, "s45_b6_white", 4, 4, &[255_u8; 4 * 4 * 4])
        .unwrap();

    let render_at = |renderer: &mut Renderer2d, gpu: &mut GpuDevice, base: f32| -> Vec<u8> {
        let cam = Camera2d {
            center: [base + 32.0, base + 32.0],
            viewport_px: [64, 64],
            snap_to_texels: true,
        };
        let mut bg = Sprite2d::new(white_slot, [base, base], [64.0, 64.0]);
        bg.layer = Layer2d::GROUND;
        bg.tint = [0.9, 0.85, 0.75, 1.0];

        // 16x16 FoW explored grid centered directly on `[base, base]..[base+64, base+64]` (`cell_size = 4.0`):
        let mut grid = FogOfWarGrid2d::new(16, 16, [base, base], 4.0);
        grid.reveal_circle([base + 32.0, base + 32.0], 20.0);
        let fow = FogOfWar2dPass {
            settings: FogOfWar2dSettings {
                enabled: true,
                unexplored_color: [0.02, 0.02, 0.04],
                unexplored_opacity: 1.0,
                explored_tint: [1.0, 1.0, 1.0],
                explored_brightness: 1.0,
                explored_desaturation: 0.0,
            },
            polygons: &[],
            explored_grid: Some(&grid),
        };

        let mut water = Water2dRegion::new([base + 8.0, base + 40.0], [18.0, 18.0], 0.0);
        water.wave_amplitude_px = 0.0;
        water.refraction_px = 0.0;
        water.foam_thickness_px = 0.0;

        let (tex, _) = renderer
            .render_scene_2d_with_atmosphere(
                gpu,
                &cam,
                &[bg],
                &[],
                &[],
                &[],
                &[water],
                &[],
                None,
                None,
                Some(&fow),
                None,
            )
            .unwrap();
        gpu.readback_rgba8(tex).unwrap()
    };

    // 1. FoW + Water2d translation invariance at `+100 km` (`100_000_000.0`, exact multiple of 8.0):
    let px_origin = render_at(&mut renderer, &mut gpu, 0.0);
    let px_100km = render_at(&mut renderer, &mut gpu, 100_000_000.0);
    let max_diff = px_origin
        .iter()
        .zip(px_100km.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "FoW + Water2d at +100km diverged from origin due to WGSL f32 world-pos cancellation (max_channel_diff={max_diff})"
    );

    // 2. `Weather2dSettings::rain_storm` at `+100 km` must NOT quantize every 8 horizontal pixels into identical blocks!
    let cam_far = Camera2d {
        center: [100_000_032.0, 100_000_032.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let mut dark_bg = Sprite2d::new(white_slot, [100_000_000.0, 100_000_000.0], [64.0, 64.0]);
    dark_bg.tint = [0.05, 0.05, 0.08, 1.0];
    let rain = Weather2dSettings::rain_storm(0.25);
    let (w_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam_far,
            &[dark_bg],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&rain),
        )
        .unwrap();
    let w_px = gpu.readback_rgba8(w_tex).unwrap();
    let mut sub_block_variations = 0_u32;
    for y in 0..64_usize {
        let p6 = &w_px[(y * 64 + 6) * 4..(y * 64 + 6) * 4 + 3];
        let p9 = &w_px[(y * 64 + 9) * 4..(y * 64 + 9) * 4 + 3];
        if p6 != p9 {
            sub_block_variations += 1;
        }
    }
    assert!(
        sub_block_variations >= 8,
        "Weather2d rainstorm at +100km quantized x=6 and x=9 into identical 8px macro-blocks on {}/64 rows",
        64 - sub_block_variations
    );

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s46_bug3_sprites_sdf_shapes_and_sdf_text_do_not_vanish_at_100km_camera_origin() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureSlotHandle};
    use engine_gpu_2d::{
        Camera2d, Renderer2d, Renderer2dConfig, Sprite2d, VectorShape2d,
        rasterize_masked_sprites_2d,
    };

    let fake_slot = TextureSlotHandle::invalid();
    let mut sp0 = Sprite2d::new(fake_slot, [16.0, 16.0], [6.0, 6.0]);
    sp0.pivot_uv = [0.5, 0.5];
    let base = 100_000_000.0_f32; // +100 km in world pixels (exact f32, 1 ULP = 8.0 px)
    let mut sp_far = sp0;
    sp_far.pos_px = [base + 16.0, base + 16.0];

    let white_4x4 = [255_u8; 4 * 4 * 4];
    let mut img0 = vec![0_u8; 64 * 64 * 4];
    let mut img_far = vec![0_u8; 64 * 64 * 4];
    let cam0 = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let cam_far = Camera2d {
        center: [base + 32.0, base + 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    rasterize_masked_sprites_2d(
        &cam0,
        [0, 0, 0, 0],
        &[],
        &[sp0],
        |_| Some((4, 4, &white_4x4)),
        &mut img0,
        64,
        64,
    );
    rasterize_masked_sprites_2d(
        &cam_far,
        [0, 0, 0, 0],
        &[],
        &[sp_far],
        |_| Some((4, 4, &white_4x4)),
        &mut img_far,
        64,
        64,
    );
    let lit0 = img0.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
    let lit_far = img_far
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] > 0)
        .count();
    assert_eq!(lit0, 36);
    assert_eq!(
        lit0, lit_far,
        "6x6 centered sprite vanished/bloated at +100 km in CPU rasterizer: origin={lit0}, 100km={lit_far}"
    );

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mut r = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let slot = r
        .register_rgba8_texture(&mut gpu, "s46_b3_w", 4, 4, &white_4x4)
        .unwrap();
    sp0.texture = slot;
    sp_far.texture = slot;
    let mut sp_rot0 = Sprite2d::new(slot, [24.0, 16.0], [6.0, 6.0]).with_pivot_uv([0.0, 0.0]);
    sp_rot0.rotation_rad = std::f32::consts::FRAC_PI_2;
    let mut sp_rot_far = sp_rot0;
    sp_rot_far.pos_px = [base + 24.0, base + 16.0];
    let c0 = VectorShape2d::circle([40.0, 40.0], 3.0, [0.0, 1.0, 0.0, 1.0]);
    let cf = VectorShape2d::circle([base + 40.0, base + 40.0], 3.0, [0.0, 1.0, 0.0, 1.0]);
    let (t0, _) = r
        .render_scene_2d(&mut gpu, &cam0, &[sp0, sp_rot0], &[c0], &[], None, None)
        .unwrap();
    let px0 = gpu.readback_rgba8(t0).unwrap();
    let (tf, _) = r
        .render_scene_2d(
            &mut gpu,
            &cam_far,
            &[sp_far, sp_rot_far],
            &[cf],
            &[],
            None,
            None,
        )
        .unwrap();
    let pxf = gpu.readback_rgba8(tf).unwrap();
    assert_eq!(
        px0, pxf,
        "GPU Sprite2d + VectorShape2d drifted/vanished at +100 km!"
    );
    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s46_bug4_aseprite_cel_z_index_tiebreak_semitransparent_blend_and_0x0011_palette() {
    use engine_gpu_2d::{
        AseBlendMode, AseCel2d, AseColorDepth, AseFrame2d, AseLayer2d, AsepriteDoc2d,
    };

    let doc = AsepriteDoc2d {
        width: 1,
        height: 1,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: Vec::new(),
        layers: vec![
            AseLayer2d {
                index: 0,
                name: "back_promoted".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
            AseLayer2d {
                index: 1,
                name: "front_default".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
        ],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![
                AseCel2d {
                    layer_index: 0,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 1,
                    width: 1,
                    height: 1,
                    rgba8: vec![255, 0, 0, 255],
                },
                AseCel2d {
                    layer_index: 1,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 0,
                    width: 1,
                    height: 1,
                    rgba8: vec![0, 0, 255, 255],
                },
            ],
        }],
        tags: Vec::new(),
        slices: Vec::new(),
    };
    assert_eq!(
        doc.composite_frame(0).unwrap(),
        vec![255, 0, 0, 255],
        "Layer 0 with z_index=+1 (order=1, z=+1) must draw in front of Layer 1 with z_index=0 (order=1, z=0)"
    );

    let diff_doc = AsepriteDoc2d {
        layers: vec![
            AseLayer2d {
                index: 0,
                name: "half_white".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
            AseLayer2d {
                index: 1,
                name: "diff_white".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Difference,
                opacity: 255,
            },
        ],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![
                AseCel2d {
                    layer_index: 0,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 0,
                    width: 1,
                    height: 1,
                    rgba8: vec![255, 255, 255, 128],
                },
                AseCel2d {
                    layer_index: 1,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 0,
                    width: 1,
                    height: 1,
                    rgba8: vec![255, 255, 255, 255],
                },
            ],
        }],
        ..doc
    };
    let px = diff_doc.composite_frame(0).unwrap();
    assert!(
        (i32::from(px[0]) - 127).abs() <= 2 && px[3] == 255,
        "Difference White over 50%-alpha White double-blended to {px:?} instead of ~[127, 127, 127, 255]"
    );
}

#[test]
fn repro_s46_bug5_oblique_gpu_honors_foot_px_ysort_and_premultiplied_alpha_works() {
    use std::sync::Arc;

    use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy, TextureSlotHandle};
    use engine_gpu_2d::{
        Camera2d, ObliqueGeometry2d, ObliqueMesh2d, ObliqueSprite2d, Renderer2d, Renderer2dConfig,
        Sprite2d, YSort2d, rasterize_masked_sprites_2d,
    };

    // 1. PremultipliedAlpha sprite [128, 0, 0, 128] over opaque black [0, 0, 0, 255] must output R ~= 128, NOT 64!
    let fake_slot = TextureSlotHandle::invalid();
    let pm_tex = [128_u8, 0, 0, 128];
    let mut pm_sp = Sprite2d::new(fake_slot, [0.0, 0.0], [4.0, 4.0]);
    pm_sp.blend = BlendMode::PremultipliedAlpha;
    let cam_small = Camera2d {
        center: [2.0, 2.0],
        viewport_px: [4, 4],
        snap_to_texels: true,
    };
    let mut cpu_pm = vec![0_u8; 4 * 4 * 4];
    rasterize_masked_sprites_2d(
        &cam_small,
        [0, 0, 0, 255],
        &[],
        &[pm_sp],
        |_| Some((1, 1, &pm_tex)),
        &mut cpu_pm,
        4,
        4,
    );
    assert!(
        (i32::from(cpu_pm[0]) - 128).abs() <= 2,
        "PremultipliedAlpha double-multiplied alpha in CPU rasterizer: R={}",
        cpu_pm[0]
    );

    // 2. GPU `render_with_oblique` must match CPU `rasterize_oblique_scene_cpu_2d` on `ObliqueSprite2d::foot_px` YSort2d!
    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mut r = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 32,
            height: 32,
            clear_rgba8: [0, 0, 0, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let red_slot = r
        .register_rgba8_texture(&mut gpu, "s46_b5_r", 1, 1, &[255, 0, 0, 255])
        .unwrap();
    let blue_slot = r
        .register_rgba8_texture(&mut gpu, "s46_b5_b", 1, 1, &[0, 0, 255, 255])
        .unwrap();
    let pm_slot = r
        .register_rgba8_texture(&mut gpu, "s46_b5_pm", 1, 1, &pm_tex)
        .unwrap();
    let floor_geom = Arc::new(
        ObliqueGeometry2d::quad(
            [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 4.0, 0.0],
                [0.0, 4.0, 0.0],
            ],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [0.2, 0.2, 0.2, 1.0],
        )
        .unwrap(),
    );
    let floor_mesh = ObliqueMesh2d::new(floor_geom, None);
    let sprites = [
        ObliqueSprite2d::new(Sprite2d::new(red_slot, [8.0, 8.0], [16.0, 16.0]))
            .with_ysort(YSort2d::new(0.0, 0.0, 0))
            .with_foot_px([16.0, 40.0]),
        ObliqueSprite2d::new(Sprite2d::new(blue_slot, [8.0, 10.0], [16.0, 16.0]))
            .with_ysort(YSort2d::new(0.0, 0.0, 0))
            .with_foot_px([16.0, 20.0]),
    ];
    let cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [32, 32],
        snap_to_texels: true,
    };
    let (tex, _) = r
        .render_with_oblique(&mut gpu, &cam, &[floor_mesh], &sprites)
        .unwrap();
    let px = gpu.readback_rgba8(tex).unwrap();
    let mid = (16 * 32 + 16) * 4;
    assert_eq!(
        &px[mid..mid + 3],
        &[255, 0, 0],
        "Red (foot_y=40) must draw over Blue (foot_y=20) in GPU render_with_oblique!"
    );

    let mut gpu_pm_sp = Sprite2d::new(pm_slot, [0.0, 0.0], [32.0, 32.0]);
    gpu_pm_sp.blend = BlendMode::PremultipliedAlpha;
    let (pm_out, _) = r
        .render_full(&mut gpu, &cam, &[gpu_pm_sp], &[], None, None)
        .unwrap();
    let pm_px = gpu.readback_rgba8(pm_out).unwrap();
    assert!(
        (i32::from(pm_px[0]) - 128).abs() <= 2,
        "GPU PremultipliedAlpha sprite darkened to R={} instead of ~128",
        pm_px[0]
    );
    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s46_bug6_shadow2d_clears_stale_mask_when_casters_empty_and_preserves_contact_ellipse_at_100km()
 {
    use engine_gpu::{
        ClearColor, ColorAttachment, GpuDevice, NegotiationPolicy, RenderPassDesc, TextureDesc,
        TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        Camera2d, Layer2d, Renderer2d, Renderer2dConfig, Shadow2dPass, ShadowCaster2d,
        ShadowCasterInput2d, ShadowFrame2d, ShadowResolveFrame2d, ShadowSettings2d, Sprite2d,
        SpriteShadowCaster2d,
    };

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mut pass = Shadow2dPass::new(&mut gpu, 32, 32).unwrap();
    let white_tex = gpu
        .create_texture(&TextureDesc {
            label: "s46_b6_white".to_owned(),
            width: 32,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let settings = ShadowSettings2d {
        enabled: true,
        ..ShadowSettings2d::default()
    };
    let caster = ShadowCasterInput2d::contact_only(
        1,
        [16.0, 16.0],
        [16.0, 16.0],
        ShadowCaster2d::contact_only(),
    );
    let mut enc1 = gpu.create_encoder("s46_sh_f1");
    pass.encode_mask(
        &mut gpu,
        &mut enc1,
        &ShadowFrame2d {
            camera_origin_world_px: [0.0, 0.0],
            target_size_texels: [32, 32],
            art_zoom: 1,
            scene_density: 1,
            settings: &settings,
            casters: &[caster],
        },
    )
    .unwrap();
    gpu.submit(enc1);

    let mut enc2 = gpu.create_encoder("s46_sh_f2");
    enc2.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "s46_clear_white".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                white_tex,
                ClearColor {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
            )],
            depth_attachment: None,
        },
        |_| Ok(()),
    )
    .unwrap();
    pass.encode_mask(
        &mut gpu,
        &mut enc2,
        &ShadowFrame2d {
            camera_origin_world_px: [0.0, 0.0],
            target_size_texels: [32, 32],
            art_zoom: 1,
            scene_density: 1,
            settings: &settings,
            casters: &[],
        },
    )
    .unwrap();
    pass.encode_resolve(
        &mut gpu,
        &mut enc2,
        ShadowResolveFrame2d {
            target_color: white_tex,
            target_size_px: [32, 32],
            color_rgb: settings.color_rgb,
            opacity: settings.opacity,
        },
    )
    .unwrap();
    gpu.submit(enc2);
    let f2_px = gpu.readback_rgba8(white_tex).unwrap();
    assert!(
        f2_px
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [255, 255, 255, 255]),
        "stale Frame-1 ghost shadow darkened Frame 2 when casters were empty!"
    );
    gpu.destroy_texture(white_tex).unwrap();
    pass.destroy(&mut gpu).unwrap();

    // 2. `Renderer2d::render_with_shadows` contact ellipse must stay intact at `+100 km`!
    let mut r = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let w_slot = r
        .register_rgba8_texture(&mut gpu, "s46_b6_w", 1, 1, &[255, 255, 255, 255])
        .unwrap();
    let run_at = |r: &mut Renderer2d, gpu: &mut GpuDevice, base: f32| -> Vec<u8> {
        let mut bg = Sprite2d::new(w_slot, [base, base], [64.0, 64.0]);
        bg.layer = Layer2d::GROUND;
        let mut actor = Sprite2d::new(w_slot, [base + 24.0, base + 16.0], [24.0, 24.0]);
        actor.layer = Layer2d::ACTORS;
        actor.tint = [1.0, 1.0, 1.0, 0.0]; // invisible sprite body? Wait: tint_alpha=0 suppresses contact! Keep tint_alpha=1 and place actor above contact!
        actor.tint = [1.0, 1.0, 1.0, 1.0];
        let sc = SpriteShadowCaster2d::new(
            actor,
            [1, 1],
            ShadowCaster2d::contact_only().with_contact_size(Some(20.0), Some(10.0)),
        );
        let cam = Camera2d {
            center: [base + 32.0, base + 32.0],
            viewport_px: [64, 64],
            snap_to_texels: true,
        };
        let (t, _) = r
            .render_with_shadows(gpu, &cam, &[bg], &[sc], &settings)
            .unwrap();
        gpu.readback_rgba8(t).unwrap()
    };
    let px0 = run_at(&mut r, &mut gpu, 0.0);
    let pxf = run_at(&mut r, &mut gpu, 100_000_000.0);
    assert_eq!(
        px0, pxf,
        "Renderer2d::render_with_shadows contact shadow ellipse shattered at +100 km!"
    );
    r.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug3_post_resolve_and_composite_multi_encode_ubo_bgra_swapchain_and_sub_density_zoom()
{
    use bytemuck::Zeroable;
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        CompositeUpscaler2d, FOG_FLAT_2D, PostResolve2dPass, PostResolveUniform2d,
        PostViewUniform2d, ScalingMode2d, ViewportConfig2d, ViewportLayout2d,
    };

    // 1. Pure-math sub-density zoom step: `scale = 1, scene_density = 2, zoom_steps = 1` must step
    //    `layout.scale` from `1` (`zoom_steps = 0`) to `2` (`1 * 2`), NOT jump straight to `4`!
    let l_z0 = ViewportLayout2d::compute_clamped(
        &ViewportConfig2d {
            internal_size_px: [640, 360],
            scene_density: 2,
            zoom_steps: 0,
            scaling_mode: ScalingMode2d::Expand,
            ..ViewportConfig2d::default()
        },
        [640, 360],
        4096,
    );
    let l_z1 = ViewportLayout2d::compute_clamped(
        &ViewportConfig2d {
            internal_size_px: [640, 360],
            scene_density: 2,
            zoom_steps: 1,
            scaling_mode: ScalingMode2d::Expand,
            ..ViewportConfig2d::default()
        },
        [640, 360],
        4096,
    );
    assert_eq!(l_z0.scale, 1);
    assert_eq!(
        l_z1.scale, 2,
        "sub-density zoom_steps=1 jumped from scale=1 straight to {} instead of 2!",
        l_z1.scale
    );

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };

    // 2. `PostResolve2dPass`: encoding twice on ONE `FrameEncoder` (exactly as `LookPasses2d` does
    //    when `RenderPhase2d::PostFog` runs!) must NOT overwrite Pass 1's fog/vignette/sRGB uniform
    //    with Pass 2's identity/sRGB uniform, AND must support `Bgra8UnormSrgb` swapchain targets!
    let mut post_resolve = PostResolve2dPass::new(&mut gpu).unwrap();
    let mk_tex = |gpu: &mut GpuDevice, label: &str, fmt: TextureFormat| {
        gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: 8,
            height: 8,
            format: fmt,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap()
    };
    let src_tex = mk_tex(&mut gpu, "s47_pr_src", TextureFormat::Rgba8Unorm);
    gpu.write_texture_2d(src_tex, &[40, 40, 40, 255].repeat(64))
        .unwrap();
    let ping_tex = mk_tex(&mut gpu, "s47_pr_ping", TextureFormat::Rgba8Unorm);
    let out_srgb = mk_tex(&mut gpu, "s47_pr_srgb", TextureFormat::Rgba8UnormSrgb);
    let out_bgra = mk_tex(&mut gpu, "s47_pr_bgra", TextureFormat::Bgra8UnormSrgb);

    let view = PostViewUniform2d {
        surface_size: [8.0, 8.0],
        px_per_logical: [1.0, 1.0],
        dst_origin: [0, 0],
        dst_size: [8, 8],
        shift: [0, 0],
        texel_upscale: 1,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [8.0, 8.0],
        _pad: [0.0, 0.0],
        globals: [0.0, 0.0, 0.0, 0.0],
    };
    let foggy_resolve = PostResolveUniform2d {
        flags: [0, 0, FOG_FLAT_2D, 0], // linear Rgba8Unorm intermediate (`srgb_encode = 0`), flat fog active!
        fog_color_opacity: [0.9, 0.2, 0.1, 1.0], // 100% dense warm fog -> R >> 40!
        ..PostResolveUniform2d::zeroed()
    };
    let identity_srgb_resolve = PostResolveUniform2d {
        flags: [1, 0, 0, 0], // sRGB output (`srgb_encode = 1`), zero fog!
        ..PostResolveUniform2d::zeroed()
    };
    let mut enc = gpu.create_encoder("s47_pr_two_pass");
    post_resolve
        .encode(
            &mut gpu,
            &mut enc,
            src_tex,
            ping_tex,
            TextureFormat::Rgba8Unorm,
            &view,
            &foggy_resolve,
            None,
            None,
        )
        .unwrap();
    post_resolve
        .encode(
            &mut gpu,
            &mut enc,
            ping_tex,
            out_srgb,
            TextureFormat::Rgba8UnormSrgb,
            &view,
            &identity_srgb_resolve,
            None,
            None,
        )
        .unwrap();
    // Also verify `Bgra8UnormSrgb` swapchain target is accepted cleanly!
    post_resolve
        .encode(
            &mut gpu,
            &mut enc,
            ping_tex,
            out_bgra,
            TextureFormat::Bgra8UnormSrgb,
            &view,
            &identity_srgb_resolve,
            None,
            None,
        )
        .expect("PostResolve2dPass must support Bgra8UnormSrgb swapchain targets");
    gpu.submit(enc);

    let ping_px = gpu.readback_rgba8(ping_tex).unwrap();
    assert!(
        ping_px[0] > 180,
        "Pass 1 fog was wiped out by Pass 2 UBO overwrite on same FrameEncoder! got R={}",
        ping_px[0]
    );

    // 3. `CompositeUpscaler2d`: encoding two viewports with different `dst_origin_px`
    //    onto two targets in ONE `FrameEncoder` must NOT clobber Viewport A's `CompositeUniform2d`!
    let mut comp = CompositeUpscaler2d::new(&mut gpu).unwrap();
    let margin_tex = gpu
        .create_texture(&TextureDesc {
            label: "s47_comp_margin".to_owned(),
            width: 6,
            height: 6,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    // 6x6 margin around 4x4 scene: left half red, right half blue
    let mut m_rgba = vec![0u8; 6 * 6 * 4];
    for y in 0..6usize {
        for x in 0..6usize {
            let o = (y * 6 + x) * 4;
            m_rgba[o..o + 4].copy_from_slice(if x < 3 {
                &[240, 20, 20, 255]
            } else {
                &[20, 40, 240, 255]
            });
        }
    }
    gpu.write_texture_2d(margin_tex, &m_rgba).unwrap();
    let dst_a = mk_tex(&mut gpu, "s47_comp_a", TextureFormat::Rgba8Unorm);
    let dst_b = mk_tex(&mut gpu, "s47_comp_b", TextureFormat::Rgba8Unorm);
    let mut layout_a = ViewportLayout2d::compute(
        &ViewportConfig2d {
            internal_size_px: [4, 4],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [0, 0, 0, 255],
            },
            ..ViewportConfig2d::default()
        },
        [8, 8],
    );
    let mut layout_b = layout_a;
    // Shift layout_b's dst_origin_px by +4 px so x=5 samples wildly different texel if UBO is overwritten!
    layout_b.dst_origin_px = [4, 0];
    layout_a.dst_origin_px = [0, 0];
    let mut c_enc = gpu.create_encoder("s47_comp_multi");
    comp.encode_to_texture(
        &mut gpu,
        &mut c_enc,
        margin_tex,
        dst_a,
        TextureFormat::Rgba8Unorm,
        &layout_a,
        [0.0, 0.0],
    )
    .unwrap();
    comp.encode_to_texture(
        &mut gpu,
        &mut c_enc,
        margin_tex,
        dst_b,
        TextureFormat::Rgba8Unorm,
        &layout_b,
        [0.0, 0.0],
    )
    .unwrap();
    gpu.submit(c_enc);
    let px_a = gpu.readback_rgba8(dst_a).unwrap();
    // At pixel (5, 4) in dst_a (`layout_a.dst_origin_px = [0,0]`), `x=5 >= 4` is the BLUE right half!
    // If `layout_b` (`dst_origin_px = [4,0]`) overwrote `self.ubo`, `(5 - 4)/2 = 0.5` samples the RED left half!
    let idx_right = (4 * 8 + 5) * 4;
    assert!(
        px_a[idx_right + 2] > 200 && px_a[idx_right] < 60,
        "CompositeUpscaler2d Pass 1 UBO was overwritten by Pass 2: pixel(5,4)={:?}",
        &px_a[idx_right..idx_right + 4]
    );

    comp.destroy(&mut gpu).unwrap();
    post_resolve.destroy(&mut gpu).unwrap();
    for t in [
        src_tex, ping_tex, out_srgb, out_bgra, margin_tex, dst_a, dst_b,
    ] {
        gpu.destroy_texture(t).unwrap();
    }
}

#[test]
fn repro_s47_bug4_transition_grade_and_material_in_flight_retirement_and_grade_multi_encode_ubo() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        Grade2dPass, GradeFrame2d, GradeLut2d, PostMaterialView2d, ScreenTransition2d,
        Transition2dPass, TransitionDirection2d, TransitionKind2d, TransitionRequest2d,
    };

    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let mk_scene = |gpu: &mut GpuDevice, label: &str, w: u32, h: u32, rgba: [u8; 4]| {
        let t = gpu
            .create_texture(&TextureDesc {
                label: label.to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC
                    | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.write_texture_2d(t, &rgba.repeat((w * h) as usize))
            .unwrap();
        t
    };

    // 1. `Transition2dPass`: encoding two viewports of DIFFERENT sizes (`16x16` then `32x32`) on ONE
    //    `FrameEncoder` must NOT destroy the `16x16` snapshot texture while Pass 1's render pass on
    //    the open `FrameEncoder` still samples it!
    let mut tr_pass = Transition2dPass::new(&mut gpu).unwrap();
    let tr_small = mk_scene(&mut gpu, "s47_tr_16", 16, 16, [200, 180, 160, 255]);
    let tr_large = mk_scene(&mut gpu, "s47_tr_32", 32, 32, [160, 180, 200, 255]);
    let mut tr_wipe = ScreenTransition2d::new_ms(
        1,
        TransitionKind2d::Wipe,
        [0.0, 0.0, 0.0, 1.0],
        TransitionDirection2d::Cover,
        1000,
    );
    tr_wipe.advance_ns(500_000_000);
    let req = TransitionRequest2d::BuiltIn {
        transition: tr_wipe,
        now_ns: 0,
        flash_enabled: false,
    };
    let mut enc = gpu.create_encoder("s47_tr_resize_mid_enc");
    tr_pass.begin_frame(&mut gpu);
    tr_pass
        .encode(
            &mut gpu,
            &mut enc,
            tr_small,
            [16, 16],
            None,
            false,
            &req,
            None,
            PostMaterialView2d::default(),
        )
        .unwrap();
    tr_pass
        .encode(
            &mut gpu,
            &mut enc,
            tr_large,
            [32, 32],
            None,
            false,
            &req,
            None,
            PostMaterialView2d::default(),
        )
        .unwrap();
    gpu.try_submit(enc).expect(
        "Transition2dPass must retire resized snapshot texture instead of destroying mid-encoder",
    );

    // 2. `Grade2dPass`: encoding two viewports on ONE `FrameEncoder` (first `16x16` with `strength = 1.0`,
    //    second `32x32` with `strength = 0.05`) must neither destroy the `16x16` scratch mid-encoder
    //    NOR overwrite Viewport 1's `strength = 1.0` UBO with Viewport 2's `strength = 0.05`!
    let mut grade = Grade2dPass::new(&mut gpu).unwrap();
    let mut inv_lut = GradeLut2d::identity(8).unwrap();
    // Replace LUT bytes with solid bright green `[0, 255, 0, 255]` so `strength = 1.0` -> `[0, 255, 0]`,
    // whereas `strength = 0.05` leaves `[200, 0, 0]` almost pure red!
    for px in inv_lut.rgba8.as_chunks_mut::<4>().0 {
        *px = [0, 255, 0, 255];
    }
    let (lut_tex, lut_size) = grade
        .upload_lut_texture(&mut gpu, "s47_green_lut", &inv_lut)
        .unwrap();
    let g_small = mk_scene(&mut gpu, "s47_gr_16", 16, 16, [200, 0, 0, 255]);
    let g_large = mk_scene(&mut gpu, "s47_gr_32", 32, 32, [200, 0, 0, 255]);
    let mut g_enc = gpu.create_encoder("s47_gr_multi");
    grade.begin_frame(&mut gpu);
    grade
        .encode(
            &mut gpu,
            &mut g_enc,
            &GradeFrame2d {
                scene_target: g_small,
                scene_size_texels: [16, 16],
                lut_a_texture: lut_tex,
                lut_a_size: lut_size,
                lut_b: None,
                blend: 0.0,
                strength: 1.0,
                bypass: 0.0,
                lamp_share_texture: None,
            },
        )
        .unwrap();
    grade
        .encode(
            &mut gpu,
            &mut g_enc,
            &GradeFrame2d {
                scene_target: g_large,
                scene_size_texels: [32, 32],
                lut_a_texture: lut_tex,
                lut_a_size: lut_size,
                lut_b: None,
                blend: 0.0,
                strength: 0.05,
                bypass: 0.0,
                lamp_share_texture: None,
            },
        )
        .unwrap();
    gpu.try_submit(g_enc)
        .expect("Grade2dPass must retire resized scratch instead of destroying mid-encoder");
    let small_px = gpu.readback_rgba8(g_small).unwrap();
    assert!(
        small_px[1] > 230 && small_px[0] < 25,
        "Grade2dPass Pass 1 (strength=1.0 -> green) was overwritten by Pass 2 (strength=0.05): {:?}",
        &small_px[0..4]
    );

    gpu.destroy_texture(lut_tex).unwrap();
    for t in [tr_small, tr_large, g_small, g_large] {
        gpu.destroy_texture(t).unwrap();
    }
    grade.destroy(&mut gpu).unwrap();
    tr_pass.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s47_bug5_gable_negative_eave_reject_capsule_flat_sole_exit_normal_and_shade_nan_guard() {
    use engine_gpu_2d::{
        DirectionalRigLight2d, GableAxis2d, LightProxy2d, LightingSettings2d, PaintedLightingRig2d,
        PartShape2d, ProxyPart2d, ReferenceRig2d, ShadeIn2d, SkyRig2d, UP_NORMAL_2D,
        part_interval_2d, shade_painted_art_2d,
    };

    // 1. `PartShape2d::Gable` with negative `eave` (`-8.0 <= -2.0`) forms an empty volume against
    //    the `H >= 0` floor plane and MUST be rejected by `LightProxy2d::validate()`!
    let bad_gable = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Gable {
        min: [-4.0, -4.0],
        max: [4.0, 4.0],
        eave: -8.0,
        ridge: -2.0,
        axis: GableAxis2d::X,
    })]);
    assert!(
        bad_gable.validate().is_err(),
        "Gable with negative eave (-8.0) must be rejected by LightProxy2d::validate()"
    );

    // 2. `PartShape2d::Capsule` truncated at flat bottom sole `H = lo = 4.0`: a descending ray
    //    `origin = [3.0, 0.0, 12.0], dir = [0.0, 0.0, -1.0]` exits through the flat sole `H = 4.0`
    //    at `t1 = 8.0`, so its exit normal `n1` MUST be `[0.0, 0.0, -1.0]`, NOT the curved sphere normal!
    let cap = PartShape2d::Capsule {
        center: [0.0, 0.0],
        radius: 10.0,
        h: [4.0, 13.0],
    };
    let hit = part_interval_2d(&cap, [3.0, 0.0, 12.0], [0.0, 0.0, -1.0]);
    assert!(hit.hit, "descending ray must hit capsule");
    assert!(
        (hit.t1 - 8.0).abs() < 1e-4,
        "expected t1=8.0 at H=4.0 sole, got {}",
        hit.t1
    );
    assert_eq!(
        hit.n1,
        [0.0, 0.0, -1.0],
        "descending ray exiting flat H=lo capsule sole must report flat [0, 0, -1] normal, got {:?}",
        hit.n1
    );

    // 3. `shade_painted_art_2d`: non-finite `emissive = NaN` or `h = NaN` must sanitize cleanly
    //    without poisoning `ShadeOut2d.ratio` or `ShadeOut2d.lin` with `NaN`!
    let sky = SkyRig2d {
        sky: [0.35, 0.35, 0.4],
        bounce: [0.1, 0.1, 0.1],
    };
    let sun = DirectionalRigLight2d {
        l: [0.0, 0.0, 1.0],
        d: [0.0, 0.0],
        ci: [0.65, 0.65, 0.6],
    };
    let rig = PaintedLightingRig2d {
        lights: vec![sun],
        sky,
        lamp_scale: 1.0,
        exposure: 1.0,
        is_reference: false,
        reference: ReferenceRig2d {
            lights: vec![sun],
            sky,
        },
    };
    let settings = LightingSettings2d::default();
    let out = shade_painted_art_2d(
        &ShadeIn2d {
            albedo: [180, 140, 100],
            n: UP_NORMAL_2D,
            p: [10.0, 20.0, 0.0],
            h: f32::NAN,
            vis: &[f32::NAN],
            ao_contact: true,
            wrap: f32::NAN,
            emissive: f32::NAN,
            floor: f32::NAN,
            relative: false,
            tint_unit: None,
        },
        &rig,
        &[],
        &settings,
    );
    assert!(
        out.ratio.iter().all(|v| v.is_finite())
            && out.lin.iter().all(|v| v.is_finite())
            && out.ao_t.is_finite(),
        "shade_painted_art_2d leaked NaN on non-finite inputs: {out:?}"
    );
}

#[test]
fn repro_s47_bug6_100km_gpu_particle_exact_pos_zoomed_camera_crlf_pixel_font_and_png_trailing_bytes()
 {
    use engine_gpu_2d::{
        Camera2d, GpuParticleBatch2d, IndexedImage2d, Palette2d, ParticleEmitterConfig2d,
        ParticlePool2d, PixelFont2d, TextStyle2d, decode_indexed_png_2d, encode_indexed_png_2d,
    };

    // 1. `GpuParticleBatch2d::from_pool` at `+100 km` (`1.0e8 px`) with sub-pixel velocity
    //    (`0.5 px/tick` for 3 ticks = `+1.5 px`) must preserve `pos_exact_px` in `f64`
    //    instead of truncating through `p.pos_px` (`f32`, 1 ULP = 8.0 px -> frozen at 0.0)!
    let cfg = ParticleEmitterConfig2d {
        origin_px: [100_000_000.0, 100_000_000.0],
        spawn_jitter_px: [0.0, 0.0],
        base_vel_px_per_tick: [0.5, 0.0],
        vel_jitter_px_per_tick: [0.0, 0.0],
        gravity_px_per_tick2: [0.0, 0.0],
        drag_per_tick: 1.0,
        lifetime_ticks_range: [60, 60],
        ..ParticleEmitterConfig2d::default()
    };
    let mut pool_far = ParticlePool2d::new(cfg, 8, 0x1234);
    pool_far.spawn(1);
    for _ in 0..3 {
        pool_far.step_tick();
    }
    let batch_far =
        GpuParticleBatch2d::from_pool(&pool_far, None, [-100_000_000.0, -100_000_000.0]);
    assert_eq!(batch_far.particles.len(), 1);
    assert!(
        (batch_far.particles[0].origin_world[0] - 1.5).abs() < 1e-4,
        "GpuParticleBatch2d::from_pool froze sub-pixel particle at +100 km: got {}, expected 1.5",
        batch_far.particles[0].origin_world[0]
    );

    // 2. `Camera2d::to_uniform_zoomed(3.0)` at `center = 8_388_609.0` (exact integer `f32`) with
    //    `viewport_px = [60, 60]` (`eff_w * 0.5 = 10.0`, exact integer `origin = 8_388_599.0`)
    //    must compute `(raw_x * z).floor() / z` in `f64` instead of overflowing `2^24` odd integer
    //    precision in `f32` (`8_388_599 * 3 = 25_165_797 -> 25_165_796 / 3 = 8_388_598.5`)!
    let cam_zoom_far = Camera2d {
        center: [8_388_609.0, 8_388_609.0],
        viewport_px: [60, 60],
        snap_to_texels: true,
    };
    let u_zoom_far = cam_zoom_far.to_uniform_zoomed(3.0);
    assert_eq!(
        u_zoom_far.origin_inv_size[0], 8_388_599.0,
        "to_uniform_zoomed(3.0) lost integer texel precision in f32 multiply/divide: got {}",
        u_zoom_far.origin_inv_size[0]
    );

    // 3. `PixelFont2d::wrap_lines`: CRLF `"AB\r\nCD"` must NOT leave trailing `\r` (`'?'` glyph),
    //    and multi-space `"HP   100"` within `max_width_px` must NOT collapse to `"HP 100"`!
    let style_unwrapped = TextStyle2d {
        max_width_px: None,
        ..TextStyle2d::default()
    };
    assert_eq!(
        PixelFont2d::wrap_lines("AB\r\nCD", &style_unwrapped),
        vec!["AB".to_owned(), "CD".to_owned()]
    );
    let style_wrapped = TextStyle2d {
        max_width_px: Some(200.0),
        ..TextStyle2d::default()
    };
    assert_eq!(
        PixelFont2d::wrap_lines("HP   100", &style_wrapped),
        vec!["HP   100".to_owned()]
    );

    // 4. `decode_indexed_png_2d`: trailing bytes appended after `IEND` must be rejected!
    let pal = Palette2d {
        entries: vec![[0, 0, 0, 0], [255, 0, 0, 255]],
    };
    let img = IndexedImage2d {
        width: 2,
        height: 2,
        indices: vec![0, 1, 1, 0],
    };
    let mut png_bytes = encode_indexed_png_2d(&img, 8, Some(&pal)).unwrap();
    png_bytes.extend_from_slice(b"TRAILING_JUNK");
    assert!(
        decode_indexed_png_2d(&png_bytes).is_err(),
        "decode_indexed_png_2d must reject trailing garbage bytes after IEND"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn repro_hardening2_sorting_group_mixed_blend_psd_and_shared_group_ordering() {
    use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        Camera2d, Layer2d, PsdBlendMode, PsdCompression, PsdDocument2d, PsdLayer2d, RenderLayer2d,
        Renderer2d, Renderer2dConfig, SortingGroup2d, Sprite2d, emit_psd_layer_sprites, encode_psd,
        parse_psd, pick_top_sprite_2d,
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let px = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * W + x) * 4).unwrap();
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [0, 0, 0, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    // 3-layer sandwiched PSD:
    // Layer 0 (Normal -> AlphaBlend): 32x32 opaque dark navy [20, 30, 60, 255]
    // Layer 1 (LinearDodgeAdd -> Additive): 24x24 at (4, 4) bright amber [220, 160, 20, 255]
    // Layer 2 (Normal -> AlphaBlend): 12x12 at (10, 10) opaque teal occluder [16, 140, 200, 255]
    let doc = PsdDocument2d {
        width: W,
        height: H,
        layers: vec![
            PsdLayer2d {
                name: "base".to_owned(),
                left: 0,
                top: 0,
                width: W,
                height: H,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [20, 30, 60, 255].repeat(32 * 32),
            },
            PsdLayer2d {
                name: "core_glow".to_owned(),
                left: 4,
                top: 4,
                width: 24,
                height: 24,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::LinearDodgeAdd,
                rgba8: [220, 160, 20, 255].repeat(24 * 24),
            },
            PsdLayer2d {
                name: "armor_occluder".to_owned(),
                left: 10,
                top: 10,
                width: 12,
                height: 12,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [16, 140, 200, 255].repeat(12 * 12),
            },
        ],
    };

    let psd_bytes = encode_psd(&doc, PsdCompression::PackBitsRle);
    let parsed = parse_psd(&psd_bytes).expect("PSD parse failed");
    let uploaded = parsed
        .upload_visible_layers(&mut renderer, &mut gpu, "hardening2_psd")
        .expect("upload_visible_layers failed");

    let mut sprites = Vec::new();
    emit_psd_layer_sprites(
        &uploaded,
        [0.0, 0.0],
        Layer2d::ACTORS,
        40.0,
        100,
        &mut sprites,
    );
    assert_eq!(sprites.len(), 3);

    let cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Case 1: Direct `emit_psd_layer_sprites` (`SortingGroup2d::new`) must render Layer 1 (Additive)
    // UNDERNEATH Layer 2 (Normal opaque occluder) at (16, 16), while still glowing at (6, 6).
    let (tex1, _) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let rgba1 = gpu.readback_rgba8(tex1).unwrap();
    assert_eq!(
        px(&rgba1, 6, 6),
        [240, 190, 80, 255],
        "unoccluded glow ring at (6, 6) must add [220, 160, 20] onto [20, 30, 60]"
    );
    assert_eq!(
        px(&rgba1, 16, 16),
        [16, 140, 200, 255],
        "top Normal PSD layer at (16, 16) must occlude sandwiched LinearDodgeAdd layer below it"
    );
    assert_eq!(
        pick_top_sprite_2d([16.0, 16.0], &sprites).map(|h| h.stable_id),
        Some(102),
        "pick_top_sprite_2d at (16, 16) must pick top Normal layer (102), not sandwiched Additive layer (101)"
    );

    // Case 2: Wrapping the PSD into a shared `SortingGroup2d::shared(7, RenderLayer2d::ACTORS, 0)`
    // at `sort_y = 40.0` alongside a foreground `AlphaBlend` occluder at `sort_y = 80.0` covering (0..16, 0..16).
    let fg_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "hardening2_fg_occluder",
            16,
            16,
            &[90, 20, 140, 255].repeat(16 * 16),
        )
        .unwrap();
    let mut shared_scene: Vec<Sprite2d> = sprites
        .iter()
        .cloned()
        .map(|mut s| {
            s.sorting_group = Some(SortingGroup2d::shared(7, RenderLayer2d::ACTORS, 0));
            s
        })
        .collect();
    let mut fg = Sprite2d::new(fg_tex, [0.0, 0.0], [16.0, 16.0]);
    fg.pivot_uv = [0.0, 0.0];
    fg.layer = Layer2d::ACTORS;
    fg.render_layer = Some(RenderLayer2d::ACTORS);
    fg.blend = BlendMode::AlphaBlend;
    fg.sort_y = 80.0;
    fg.stable_id = 200;
    shared_scene.push(fg);

    let (tex2, _) = renderer
        .render(&mut gpu, &cam, &shared_scene, None)
        .unwrap();
    let rgba2 = gpu.readback_rgba8(tex2).unwrap();
    assert_eq!(
        px(&rgba2, 18, 18),
        [16, 140, 200, 255],
        "inside shared SortingGroup2d, top Normal layer must still occlude sandwiched Additive layer at (18, 18)"
    );
    assert_eq!(
        px(&rgba2, 6, 6),
        [90, 20, 140, 255],
        "foreground AlphaBlend actor at sort_y=80 must occlude background SortingGroup2d Additive glow at sort_y=40"
    );
    assert_eq!(
        pick_top_sprite_2d([6.0, 6.0], &shared_scene).map(|h| h.stable_id),
        Some(200),
        "pick_top_sprite_2d at (6, 6) must pick foreground actor (200) at sort_y=80"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(
        (leaked.buffers, leaked.textures, leaked.bind_groups),
        (0, 0, 0)
    );
}

#[test]
fn repro_hardening3_parse_aseprite_enforces_total_cel_bytes_before_single_frame_decompression() {
    use engine_gpu_2d::{
        AseBlendMode, AseCel2d, AseColorDepth, AseError, AseFrame2d, AseLayer2d, AsepriteDoc2d,
        MAX_ASE_TOTAL_CEL_BYTES, encode_aseprite, parse_aseprite,
    };

    // Encode 1 compressed 16 MiB zero buffer (2048x2048x4 == 4096x4096x1 = 16,777,216 bytes -> ~16.3 KiB).
    let base = AsepriteDoc2d {
        width: 2048,
        height: 2048,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: Vec::new(),
        layers: vec![AseLayer2d {
            index: 0,
            name: "bg".to_owned(),
            visible: true,
            is_group: false,
            blend_mode: AseBlendMode::Normal,
            opacity: 255,
        }],
        frames: vec![AseFrame2d {
            duration_ms: 100,
            cels: vec![AseCel2d {
                layer_index: 0,
                x: 0,
                y: 0,
                opacity: 255,
                z_index: 0,
                width: 2048,
                height: 2048,
                rgba8: vec![0u8; 2048 * 2048 * 4],
            }],
        }],
        tags: Vec::new(),
        slices: Vec::new(),
    };
    let mut bytes = encode_aseprite(&base, true);

    // Re-tag header + Cel 0 as 4096x4096 Indexed8 (16 MiB raw indexed == 64 MiB expanded RGBA8 == MAX_ASE_TOTAL_CEL_BYTES).
    bytes[8..10].copy_from_slice(&4096u16.to_le_bytes());
    bytes[10..12].copy_from_slice(&4096u16.to_le_bytes());
    bytes[12..14].copy_from_slice(&8u16.to_le_bytes());
    let layer_chunk_len =
        usize::try_from(u32::from_le_bytes(bytes[144..148].try_into().unwrap())).unwrap();
    let cel0 = 144 + layer_chunk_len;
    bytes[cel0 + 22..cel0 + 24].copy_from_slice(&4096u16.to_le_bytes());
    bytes[cel0 + 24..cel0 + 26].copy_from_slice(&4096u16.to_le_bytes());

    // Append a 2nd compressed cel (1x1 -> +4 RGBA8 bytes = 64 MiB + 4 > MAX_ASE_TOTAL_CEL_BYTES)
    // in the SAME Frame 0 with invalid zlib bytes `[0xFF, 0xFF]`.
    // Pre-fix: fails to check MAX_ASE_TOTAL_CEL_BYTES before allocating/decompressing into
    // `raw_cels_deferred` and attempts decompression (returning DecompressionFailed instead of TooLarge).
    let mut cel1 = Vec::with_capacity(28);
    cel1.extend_from_slice(&28u32.to_le_bytes());
    cel1.extend_from_slice(&0x2005u16.to_le_bytes());
    cel1.extend_from_slice(&0u16.to_le_bytes());
    cel1.extend_from_slice(&0i16.to_le_bytes());
    cel1.extend_from_slice(&0i16.to_le_bytes());
    cel1.push(255);
    cel1.extend_from_slice(&2u16.to_le_bytes());
    cel1.extend_from_slice(&0i16.to_le_bytes());
    cel1.extend_from_slice(&[0u8; 5]);
    cel1.extend_from_slice(&1u16.to_le_bytes());
    cel1.extend_from_slice(&1u16.to_le_bytes());
    cel1.extend_from_slice(&[0xFF, 0xFF]);
    bytes.extend_from_slice(&cel1);

    let total_len = u32::try_from(bytes.len()).unwrap();
    let frame0_len = u32::try_from(bytes.len() - 128).unwrap();
    bytes[0..4].copy_from_slice(&total_len.to_le_bytes());
    bytes[128..132].copy_from_slice(&frame0_len.to_le_bytes());
    bytes[134..136].copy_from_slice(&3u16.to_le_bytes());
    bytes[140..144].copy_from_slice(&3u32.to_le_bytes());

    assert_eq!(
        parse_aseprite(&bytes),
        Err(AseError::TooLarge {
            context: "total_cel_bytes",
            actual: MAX_ASE_TOTAL_CEL_BYTES + 4,
            limit: MAX_ASE_TOTAL_CEL_BYTES,
        }),
        "CHUNK_CEL must enforce MAX_ASE_TOTAL_CEL_BYTES before allocating/decompressing into raw_cels_deferred"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn repro_hardening5_ui_layer_2d_pass_multi_encode_ubo_ring_and_inflight_release_canvas() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{ExtractedUi2d, UiLayer2dPass, UiQuad2d, UiTarget2d};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut ui_pass = UiLayer2dPass::new(&mut gpu).unwrap();

    let mk_dst = |gpu: &mut GpuDevice, label: &str, dim: u32, fmt: TextureFormat| {
        let t = gpu
            .create_texture(&TextureDesc {
                label: label.to_owned(),
                width: dim,
                height: dim,
                format: fmt,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::COPY_SRC
                    | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        let px_count = usize::try_from(dim * dim).unwrap();
        gpu.write_texture_2d(t, &[0, 0, 0, 255].repeat(px_count))
            .unwrap();
        t
    };

    let dst_a = mk_dst(&mut gpu, "h5_ui_16_unorm", 16, TextureFormat::Rgba8Unorm);
    let dst_b = mk_dst(&mut gpu, "h5_ui_64_srgb", 64, TextureFormat::Rgba8UnormSrgb);

    let target_a = UiTarget2d::from_scale([16, 16], 1, 4096);
    let mut ui_a = ExtractedUi2d::new();
    ui_a.push(UiQuad2d::solid(
        [0.0, 0.0, 16.0, 16.0],
        [200.0 / 255.0, 0.0, 0.0, 1.0],
    ));

    let target_b = UiTarget2d::from_scale([64, 64], 1, 4096);
    let mut ui_b = ExtractedUi2d::new();
    ui_b.push(UiQuad2d::solid(
        [0.0, 0.0, 64.0, 64.0],
        [0.0, 0.0, 1.0, 1.0],
    ));

    let mut enc = gpu.create_encoder("h5_ui_layer_2d_multi_enc");
    ui_pass.begin_frame(&mut gpu);
    ui_pass
        .encode_to_texture(
            &mut gpu,
            &mut enc,
            &target_a,
            &ui_a,
            dst_a,
            TextureFormat::Rgba8Unorm,
        )
        .unwrap();

    // Simulate `LookPasses2d::encode_frame` encoding a 2nd viewport on the same open `FrameEncoder`
    // (which calls `ui_pass.begin_frame` mid-encoder and resizes the UI canvas from 18x18 to 66x66),
    // followed by a 3rd UI-less viewport calling `ui_pass.release_canvas` before `enc` submits!
    ui_pass.begin_frame(&mut gpu);
    ui_pass
        .encode_to_texture(
            &mut gpu,
            &mut enc,
            &target_b,
            &ui_b,
            dst_b,
            TextureFormat::Rgba8UnormSrgb,
        )
        .unwrap();
    ui_pass.release_canvas(&mut gpu).unwrap();
    assert!(!ui_pass.canvas_allocated() && ui_pass.canvas_texture_bytes() == 0);

    gpu.try_submit(enc).expect(
        "UiLayer2dPass must not destroy in-flight canvas textures before FrameEncoder submits",
    );

    let px_a = gpu.readback_rgba8(dst_a).unwrap();
    let sample_a = &px_a[(12 * 16 + 12) * 4..(12 * 16 + 12) * 4 + 4];
    assert!(
        (i32::from(sample_a[0]) - 200).abs() <= 2 && sample_a[1] == 0 && sample_a[2] == 0,
        "Pass 1 (16x16 Rgba8Unorm) UBO was clobbered by Pass 2 (64x64 Srgb): pixel(12,12)={sample_a:?}"
    );

    let px_b = gpu.readback_rgba8(dst_b).unwrap();
    let sample_b = &px_b[(48 * 64 + 48) * 4..(48 * 64 + 48) * 4 + 4];
    assert!(
        sample_b[0] == 0 && sample_b[1] == 0 && sample_b[2] >= 253,
        "Pass 2 (64x64 Rgba8UnormSrgb) expected blue at (48,48), got {sample_b:?}"
    );

    for _ in 0..3 {
        ui_pass.begin_frame(&mut gpu);
    }

    gpu.destroy_texture(dst_a).unwrap();
    gpu.destroy_texture(dst_b).unwrap();
    ui_pass.destroy(&mut gpu).unwrap();
    assert_eq!(
        gpu.resource_stats(),
        baseline,
        "UiLayer2dPass::destroy must leave 0 leaked buffers/textures/bind_groups"
    );
}

/// Two encoders open at once (say a viewport and an offscreen capture) both use the pass's
/// canvas and ring slots. Submitting the newer one must not let `begin_frame` advance the rings
/// or `release_canvas` destroy the canvas while the older one is still recording: the older
/// encoder then submits and draws its own colour. (Before the pass tracked every open encoder,
/// only the newest was remembered, so the canvas was destroyed under the older one.)
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn ui_layer_2d_pass_keeps_resources_for_every_open_encoder() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{ExtractedUi2d, UiLayer2dPass, UiQuad2d, UiTarget2d};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut ui_pass = UiLayer2dPass::new(&mut gpu).unwrap();
    let mk_dst = |gpu: &mut GpuDevice, label: &str| {
        let t = gpu
            .create_texture(&TextureDesc {
                label: label.to_owned(),
                width: 16,
                height: 16,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::COPY_SRC
                    | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.write_texture_2d(t, &[0, 0, 0, 255].repeat(256))
            .unwrap();
        t
    };
    let solid = |rgb: [f32; 3]| {
        let mut ui = ExtractedUi2d::new();
        ui.push(UiQuad2d::solid(
            [0.0, 0.0, 16.0, 16.0],
            [rgb[0], rgb[1], rgb[2], 1.0],
        ));
        ui
    };
    let target = UiTarget2d::from_scale([16, 16], 1, 4096);
    let dst_a = mk_dst(&mut gpu, "open_a");
    let dst_b = mk_dst(&mut gpu, "open_b");

    ui_pass.begin_frame(&mut gpu);
    let mut enc_a = gpu.create_encoder("open_encoder_a");
    ui_pass
        .encode_to_texture(
            &mut gpu,
            &mut enc_a,
            &target,
            &solid([1.0, 0.0, 0.0]),
            dst_a,
            TextureFormat::Rgba8Unorm,
        )
        .unwrap();
    // Newer encoders use the same canvas and are submitted, frame after frame, while A records.
    for _ in 0..4 {
        ui_pass.begin_frame(&mut gpu);
        let mut enc_b = gpu.create_encoder("open_encoder_b");
        ui_pass
            .encode_to_texture(
                &mut gpu,
                &mut enc_b,
                &target,
                &solid([0.0, 1.0, 0.0]),
                dst_b,
                TextureFormat::Rgba8Unorm,
            )
            .unwrap();
        gpu.try_submit(enc_b).unwrap();
    }
    ui_pass.release_canvas(&mut gpu).unwrap();
    gpu.try_submit(enc_a)
        .expect("the canvas an open encoder uses must outlive a newer encoder's submit");

    let px = gpu.readback_rgba8(dst_a).unwrap();
    let a = &px[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
    assert!(
        a[0] >= 253 && a[1] == 0 && a[2] == 0,
        "encoder A drew {a:?}, not its own red"
    );
    let px = gpu.readback_rgba8(dst_b).unwrap();
    let b = &px[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
    assert!(
        b[0] == 0 && b[1] >= 253 && b[2] == 0,
        "encoder B drew {b:?}"
    );

    for _ in 0..4 {
        ui_pass.begin_frame(&mut gpu);
    }
    gpu.destroy_texture(dst_a).unwrap();
    gpu.destroy_texture(dst_b).unwrap();
    ui_pass.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// `Lit2dPass` encoded twice on one open encoder, the second time with more sprites than its
/// vertex buffers hold (as `LookPasses2d` encodes a second, busier viewport): growing them must
/// not destroy the buffers the first encode's draws still use before the encoder submits.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn lit_2d_pass_growth_keeps_buffers_an_open_encoder_uses() {
    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        ExtractedLighting2d, LightingSettings2d, Lit2dPass, LitFrame2d, LitSpriteInput2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut lit = Lit2dPass::new(&mut gpu).unwrap();
    let mk = |gpu: &mut GpuDevice, label: &str, usage: TextureUsage| {
        gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage,
            ..TextureDesc::default()
        })
        .unwrap()
    };
    let art = mk(
        &mut gpu,
        "lit_growth_art",
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    gpu.write_texture_2d(art, &[200, 40, 40, 255].repeat(256))
        .unwrap();
    let target_usage = TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC;
    let dst_a = mk(&mut gpu, "lit_growth_a", target_usage);
    let dst_b = mk(&mut gpu, "lit_growth_b", target_usage);
    let settings = LightingSettings2d::default();
    let rig = ExtractedLighting2d::default();
    let sprites = |n: u64| -> Vec<LitSpriteInput2d> {
        (0..n)
            .map(|i| LitSpriteInput2d::ground_rgba(i + 1, art, [16, 16], [0.0, 0.0]))
            .collect()
    };
    fn frame<'a>(
        target: engine_gpu::TextureHandle,
        sprites: &'a [LitSpriteInput2d],
        settings: &'a LightingSettings2d,
        rig: &'a ExtractedLighting2d,
    ) -> LitFrame2d<'a> {
        LitFrame2d {
            color_target: target,
            clear_color: Some(ClearColor::BLACK),
            lamp_share_target: None,
            depth_stencil_target: None,
            target_size: [16, 16],
            target_origin_texels: [0, 0],
            art_zoom: 1,
            density: 1,
            lamp_intensity_scale: 1.0,
            lighting_enabled: false,
            settings,
            rig,
            occlusion_maps: None,
            contacts_texture: None,
            sprites,
            oblique_meshes: &[],
        }
    }

    let one = sprites(1);
    let many = sprites(40);
    let mut enc = gpu.create_encoder("lit_growth_enc");
    lit.prepare_and_encode(&mut gpu, &mut enc, &frame(dst_a, &one, &settings, &rig))
        .unwrap();
    lit.prepare_and_encode(&mut gpu, &mut enc, &frame(dst_b, &many, &settings, &rig))
        .unwrap();
    gpu.try_submit(enc)
        .expect("growing Lit2dPass buffers must not destroy ones an open encoder still uses");

    for t in [art, dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    lit.destroy(&mut gpu);
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Two `Lit2dPass` encodes before their encoders submit, each with its own view: every encode must
/// draw with its own uniforms, whether both share one encoder or the second uses another encoder
/// submitted first. Copies made for overlapping encodes are freed once their encoders finish.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn lit_2d_pass_overlapping_encodes_keep_their_own_view() {
    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        ExtractedLighting2d, LightingSettings2d, Lit2dPass, LitFrame2d, LitSpriteInput2d,
        SkyLight2d,
    };

    fn frame<'a>(
        target: engine_gpu::TextureHandle,
        origin_x: i64,
        sprites: &'a [LitSpriteInput2d],
        settings: &'a LightingSettings2d,
        rig: &'a ExtractedLighting2d,
    ) -> LitFrame2d<'a> {
        LitFrame2d {
            color_target: target,
            clear_color: Some(ClearColor::BLACK),
            lamp_share_target: None,
            depth_stencil_target: None,
            target_size: [16, 16],
            target_origin_texels: [origin_x, 0],
            art_zoom: 1,
            density: 1,
            lamp_intensity_scale: 1.0,
            lighting_enabled: true,
            settings,
            rig,
            occlusion_maps: None,
            contacts_texture: None,
            sprites,
            oblique_meshes: &[],
        }
    }
    // Red channel along the middle row: the 16 px sprite at x = 0 seen from `origin_x`.
    fn row(gpu: &mut GpuDevice, target: engine_gpu::TextureHandle) -> Vec<u8> {
        let px = gpu.readback_rgba8(target).unwrap();
        (0..16).map(|x| px[(8 * 16 + x) * 4]).collect()
    }

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut lit = Lit2dPass::new(&mut gpu).unwrap();
    let steady = gpu.resource_stats();
    let mk = |gpu: &mut GpuDevice, usage: TextureUsage| {
        gpu.create_texture(&TextureDesc {
            label: "lit_overlap".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage,
            ..TextureDesc::default()
        })
        .unwrap()
    };
    let art = mk(&mut gpu, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    gpu.write_texture_2d(art, &[200, 40, 40, 255].repeat(256))
        .unwrap();
    let target_usage = TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC;
    let dst_a = mk(&mut gpu, target_usage);
    let dst_b = mk(&mut gpu, target_usage);
    let settings = LightingSettings2d::default();
    let rig = ExtractedLighting2d {
        sky: SkyLight2d::new([1.0; 3], [1.0; 3]),
        ..ExtractedLighting2d::default()
    };
    let sprites = [LitSpriteInput2d::ground_rgba(1, art, [16, 16], [0.0, 0.0])];
    let full = vec![200_u8; 16];
    let half: Vec<u8> = [vec![200_u8; 8], vec![0_u8; 8]].concat();

    // One encoder, two views.
    let mut enc = gpu.create_encoder("lit_overlap_one");
    lit.prepare_and_encode(
        &mut gpu,
        &mut enc,
        &frame(dst_a, 0, &sprites, &settings, &rig),
    )
    .unwrap();
    lit.prepare_and_encode(
        &mut gpu,
        &mut enc,
        &frame(dst_b, 8, &sprites, &settings, &rig),
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    assert_eq!(row(&mut gpu, dst_a), full, "first view on a shared encoder");
    assert_eq!(
        row(&mut gpu, dst_b),
        half,
        "second view on a shared encoder"
    );

    // Two encoders open at once; the later one submits first.
    let mut first = gpu.create_encoder("lit_overlap_first");
    lit.prepare_and_encode(
        &mut gpu,
        &mut first,
        &frame(dst_a, 0, &sprites, &settings, &rig),
    )
    .unwrap();
    let mut second = gpu.create_encoder("lit_overlap_second");
    lit.prepare_and_encode(
        &mut gpu,
        &mut second,
        &frame(dst_b, 8, &sprites, &settings, &rig),
    )
    .unwrap();
    gpu.try_submit(second).unwrap();
    gpu.try_submit(first).unwrap();
    assert_eq!(row(&mut gpu, dst_a), full, "older encoder submitted last");
    assert_eq!(row(&mut gpu, dst_b), half, "newer encoder submitted first");

    // With nothing open, the next encode frees every superseded copy and allocates none.
    let mut enc = gpu.create_encoder("lit_overlap_settle");
    lit.prepare_and_encode(
        &mut gpu,
        &mut enc,
        &frame(dst_a, 0, &sprites, &settings, &rig),
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    let settled = gpu.resource_stats();
    assert_eq!(
        (settled.buffers, settled.bind_groups),
        (steady.buffers, steady.bind_groups),
        "superseded copies freed once their encoders finished"
    );
    assert_eq!(
        settled.textures,
        steady.textures + 3,
        "only the test's own textures remain"
    );

    for t in [art, dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    lit.destroy(&mut gpu);
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// `Lit2dPass` with a stencil-masked sprite (so it manages its own depth-stencil texture) encoded
/// at one size and then another on the same open encoder: replacing the depth texture for the
/// second size must not destroy the one the first encode's pass still uses.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn lit_2d_pass_resize_keeps_the_depth_an_open_encoder_uses() {
    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        ExtractedLighting2d, LightingSettings2d, Lit2dPass, LitFrame2d, LitSpriteInput2d,
        MaskInteraction,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut lit = Lit2dPass::new(&mut gpu).unwrap();
    let mk = |gpu: &mut GpuDevice, side: u32, usage: TextureUsage| {
        gpu.create_texture(&TextureDesc {
            label: "lit_resize".to_owned(),
            width: side,
            height: side,
            format: TextureFormat::Rgba8Unorm,
            usage,
            ..TextureDesc::default()
        })
        .unwrap()
    };
    let art = mk(&mut gpu, 16, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    gpu.write_texture_2d(art, &[200, 40, 40, 255].repeat(256))
        .unwrap();
    let target_usage = TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC;
    let small = mk(&mut gpu, 16, target_usage);
    let large = mk(&mut gpu, 32, target_usage);
    let settings = LightingSettings2d::default();
    let rig = ExtractedLighting2d::default();
    let mut sprite = LitSpriteInput2d::ground_rgba(1, art, [16, 16], [0.0, 0.0]);
    sprite.stencil_mask.mode = MaskInteraction::VisibleOutsideMask;
    let sprites = [sprite];
    let frame = |target, side: u32| LitFrame2d {
        color_target: target,
        clear_color: Some(ClearColor::BLACK),
        lamp_share_target: None,
        depth_stencil_target: None,
        target_size: [side, side],
        target_origin_texels: [0, 0],
        art_zoom: 1,
        density: 1,
        lamp_intensity_scale: 1.0,
        lighting_enabled: false,
        settings: &settings,
        rig: &rig,
        occlusion_maps: None,
        contacts_texture: None,
        sprites: &sprites,
        oblique_meshes: &[],
    };

    let mut enc = gpu.create_encoder("lit_resize_enc");
    lit.prepare_and_encode(&mut gpu, &mut enc, &frame(small, 16))
        .unwrap();
    lit.prepare_and_encode(&mut gpu, &mut enc, &frame(large, 32))
        .unwrap();
    gpu.try_submit(enc)
        .expect("a resize must not destroy the depth texture an open encoder still uses");

    for t in [art, small, large] {
        gpu.destroy_texture(t).unwrap();
    }
    lit.destroy(&mut gpu);
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Shared setup for the overlapping-encode tests of the passes below: a headless device and
/// 16x16 (or `side`) black `Rgba8Unorm` targets those passes can load, sample and read back.
fn overlap_target(gpu: &mut engine_gpu::GpuDevice, side: u32) -> engine_gpu::TextureHandle {
    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    let t = gpu
        .create_texture(&TextureDesc {
            label: "overlap_target".to_owned(),
            width: side,
            height: side,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let n = usize::try_from(side * side).unwrap();
    gpu.write_texture_2d(t, &[0, 0, 0, 255].repeat(n)).unwrap();
    t
}

/// The RGBA texel at (`x`, `y`) of a `side`-wide target.
fn overlap_texel(
    gpu: &mut engine_gpu::GpuDevice,
    t: engine_gpu::TextureHandle,
    side: usize,
    x: usize,
    y: usize,
) -> [u8; 4] {
    let px = gpu.readback_rgba8(t).unwrap();
    let i = (y * side + x) * 4;
    [px[i], px[i + 1], px[i + 2], px[i + 3]]
}

/// Two `Particle2dPass` encodes before one submit, on one encoder or on two submitted out of
/// order, each draw their own particles: every encode used to queue-write its instances and view
/// into the same buffers, so the first target drew the second encode's particles. Copies made for
/// overlapping encodes are kept for reuse, so a repeat of the pattern allocates nothing.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn particle_2d_pass_overlapping_encodes_keep_their_own_instances() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureHandle};
    use engine_gpu_2d::{
        GpuParticleBatch2d, GpuParticleInput2d, Particle2dPass, ParticleBlend2d, ParticleFrame2d,
    };

    fn batch(rgb: [f32; 3], n: usize) -> GpuParticleBatch2d {
        GpuParticleBatch2d {
            texture: None,
            blend: ParticleBlend2d::Alpha,
            pixel_snap: false,
            particles: vec![
                GpuParticleInput2d::stationary_quad(
                    [8.0, 8.0],
                    16.0,
                    [rgb[0], rgb[1], rgb[2], 1.0]
                );
                n
            ],
        }
    }
    fn frame(t: TextureHandle, batches: &[GpuParticleBatch2d]) -> ParticleFrame2d<'_> {
        ParticleFrame2d {
            color_target: t,
            lamp_share_target: None,
            target_size: [16, 16],
            target_origin_texels: [0, 0],
            art_zoom: 1,
            density: 1,
            wind_accel_px_per_sec2: [0.0, 0.0],
            batches,
        }
    }
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pp = Particle2dPass::new(&mut gpu).unwrap();
    let dst_a = overlap_target(&mut gpu, 16);
    let dst_b = overlap_target(&mut gpu, 16);
    let red = [batch([1.0, 0.0, 0.0], 1)];
    let green = [batch([0.0, 1.0, 0.0], 1)];

    let round = |gpu: &mut GpuDevice, pp: &mut Particle2dPass| {
        let mut enc = gpu.create_encoder("p_overlap_one");
        pp.encode(gpu, &mut enc, &frame(dst_a, &red)).unwrap();
        pp.encode(gpu, &mut enc, &frame(dst_b, &green)).unwrap();
        gpu.try_submit(enc).unwrap();
        assert_eq!(
            overlap_texel(gpu, dst_a, 16, 8, 8),
            RED,
            "first encode on a shared encoder"
        );
        assert_eq!(
            overlap_texel(gpu, dst_b, 16, 8, 8),
            GREEN,
            "second encode on a shared encoder"
        );

        let mut first = gpu.create_encoder("p_overlap_first");
        pp.encode(gpu, &mut first, &frame(dst_b, &red)).unwrap();
        let mut second = gpu.create_encoder("p_overlap_second");
        pp.encode(gpu, &mut second, &frame(dst_a, &green)).unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        assert_eq!(
            overlap_texel(gpu, dst_b, 16, 8, 8),
            RED,
            "older encoder submitted last"
        );
        assert_eq!(
            overlap_texel(gpu, dst_a, 16, 8, 8),
            GREEN,
            "newer encoder submitted first"
        );
    };
    round(&mut gpu, &mut pp);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut pp);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    for t in [dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    pp.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Growing `Particle2dPass`'s instance buffer while an open encoder still draws from the old one
/// used to destroy it, so that encoder's submit failed.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn particle_2d_pass_growth_keeps_the_instance_buffer_an_open_encoder_uses() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        GpuParticleBatch2d, GpuParticleInput2d, Particle2dPass, ParticleBlend2d, ParticleFrame2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pp = Particle2dPass::new(&mut gpu).unwrap();
    let dst_a = overlap_target(&mut gpu, 16);
    let dst_b = overlap_target(&mut gpu, 16);
    let batch = |rgb: [f32; 3], n: usize| GpuParticleBatch2d {
        texture: None,
        blend: ParticleBlend2d::Alpha,
        pixel_snap: false,
        particles: vec![
            GpuParticleInput2d::stationary_quad(
                [8.0, 8.0],
                16.0,
                [rgb[0], rgb[1], rgb[2], 1.0]
            );
            n
        ],
    };
    let frame = |t, batches| ParticleFrame2d {
        color_target: t,
        lamp_share_target: None,
        target_size: [16, 16],
        target_origin_texels: [0, 0],
        art_zoom: 1,
        density: 1,
        wind_accel_px_per_sec2: [0.0, 0.0],
        batches,
    };
    let one = [batch([1.0, 0.0, 0.0], 1)];
    // More than the 32 instances the pass starts with.
    let many = [batch([0.0, 1.0, 0.0], 40)];
    let mut first = gpu.create_encoder("p_growth_first");
    pp.encode(&mut gpu, &mut first, &frame(dst_a, &one))
        .unwrap();
    let mut second = gpu.create_encoder("p_growth_second");
    pp.encode(&mut gpu, &mut second, &frame(dst_b, &many))
        .unwrap();
    gpu.try_submit(second).unwrap();
    gpu.try_submit(first)
        .expect("growing the instance buffer must not destroy one an open encoder uses");
    assert_eq!(overlap_texel(&mut gpu, dst_a, 16, 8, 8), [255, 0, 0, 255]);
    assert_eq!(overlap_texel(&mut gpu, dst_b, 16, 8, 8), [0, 255, 0, 255]);

    for t in [dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    pp.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Two `PostLights2dPass` draws before one submit, on one encoder or on two submitted out of
/// order, each use their own lights and view: both used to queue-write into one instance buffer
/// and one view uniform, so the first target was lit by the second draw's lights.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn post_lights_2d_pass_overlapping_encodes_keep_their_own_lights() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{LightInstance2d, PostLights2dPass, PostViewUniform2d};

    let view = PostViewUniform2d {
        surface_size: [16.0, 16.0],
        px_per_logical: [1.0, 1.0],
        dst_origin: [0, 0],
        dst_size: [16, 16],
        shift: [0, 0],
        texel_upscale: 1,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [16.0, 16.0],
        _pad: [0.0, 0.0],
        globals: [0.0; 4],
    };
    let light = |color: [f32; 4]| {
        [LightInstance2d {
            center: [8.0, 8.0],
            radius: 32.0,
            bands: 1.0,
            color,
        }]
    };
    let red = light([1.0, 0.0, 0.0, 1.0]);
    let green = light([0.0, 1.0, 0.0, 1.0]);
    let is_red = |p: [u8; 4]| p[0] > 200 && p[1] < 50;
    let is_green = |p: [u8; 4]| p[1] > 200 && p[0] < 50;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pl = PostLights2dPass::new(&mut gpu).unwrap();
    let round = |gpu: &mut GpuDevice, pl: &mut PostLights2dPass| {
        let dst_a = overlap_target(gpu, 16);
        let dst_b = overlap_target(gpu, 16);
        let mut enc = gpu.create_encoder("pl_overlap_one");
        pl.apply(gpu, &mut enc, dst_a, &view, &red).unwrap();
        pl.apply(gpu, &mut enc, dst_b, &view, &green).unwrap();
        gpu.try_submit(enc).unwrap();
        let (a, b) = (
            overlap_texel(gpu, dst_a, 16, 8, 8),
            overlap_texel(gpu, dst_b, 16, 8, 8),
        );
        assert!(is_red(a), "first draw on a shared encoder: {a:?}");
        assert!(is_green(b), "second draw on a shared encoder: {b:?}");
        for t in [dst_a, dst_b] {
            gpu.write_texture_2d(t, &[0, 0, 0, 255].repeat(256))
                .unwrap();
        }

        let mut first = gpu.create_encoder("pl_overlap_first");
        pl.apply(gpu, &mut first, dst_a, &view, &red).unwrap();
        let mut second = gpu.create_encoder("pl_overlap_second");
        pl.apply(gpu, &mut second, dst_b, &view, &green).unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        let (a, b) = (
            overlap_texel(gpu, dst_a, 16, 8, 8),
            overlap_texel(gpu, dst_b, 16, 8, 8),
        );
        assert!(is_red(a), "older encoder submitted last: {a:?}");
        assert!(is_green(b), "newer encoder submitted first: {b:?}");
        for t in [dst_a, dst_b] {
            gpu.destroy_texture(t).unwrap();
        }
    };
    round(&mut gpu, &mut pl);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut pl);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );
    pl.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// `PostResolve2dPass::begin_frame` used to count frames, not finished encoders: after three
/// calls with an encoder still open, a later encode reused that encoder's uniform slots (so it
/// resolved with the later uniforms), and a ring grown while it was open was destroyed under it.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn post_resolve_2d_pass_keeps_uniforms_an_open_encoder_uses_across_frames() {
    use bytemuck::Zeroable;
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureFormat};
    use engine_gpu_2d::{FOG_FLAT_2D, PostResolve2dPass, PostResolveUniform2d, PostViewUniform2d};

    let view = PostViewUniform2d {
        surface_size: [8.0, 8.0],
        px_per_logical: [1.0, 1.0],
        dst_origin: [0, 0],
        dst_size: [8, 8],
        shift: [0, 0],
        texel_upscale: 1,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [8.0, 8.0],
        _pad: [0.0, 0.0],
        globals: [0.0; 4],
    };
    // Dense warm fog (red far above the source's 40), and a pass-through.
    let foggy = PostResolveUniform2d {
        flags: [0, 0, FOG_FLAT_2D, 0],
        fog_color_opacity: [0.9, 0.2, 0.1, 1.0],
        ..PostResolveUniform2d::zeroed()
    };
    let identity = PostResolveUniform2d::zeroed();

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pr = PostResolve2dPass::new(&mut gpu).unwrap();
    let src = overlap_target(&mut gpu, 8);
    gpu.write_texture_2d(src, &[40, 40, 40, 255].repeat(64))
        .unwrap();
    let dst_a = overlap_target(&mut gpu, 8);
    let dst_b = overlap_target(&mut gpu, 8);
    let rgba = TextureFormat::Rgba8Unorm;

    // Slot reuse: A stays open across three frames while B encodes and submits.
    let mut enc_a = gpu.create_encoder("pr_open_a");
    pr.encode(
        &mut gpu, &mut enc_a, src, dst_a, rgba, &view, &foggy, None, None,
    )
    .unwrap();
    for _ in 0..3 {
        pr.begin_frame(&mut gpu);
    }
    let mut enc_b = gpu.create_encoder("pr_open_b");
    pr.encode(
        &mut gpu, &mut enc_b, src, dst_b, rgba, &view, &identity, None, None,
    )
    .unwrap();
    gpu.try_submit(enc_b).unwrap();
    gpu.try_submit(enc_a).unwrap();
    let a = overlap_texel(&mut gpu, dst_a, 8, 4, 4);
    assert!(a[0] > 180, "the open encoder keeps its fog: {a:?}");
    assert_eq!(
        overlap_texel(&mut gpu, dst_b, 8, 4, 4)[0],
        40,
        "pass-through"
    );

    // Growth: enough encodes into one open encoder to outgrow the ring, then three frames.
    let mut enc = gpu.create_encoder("pr_grow");
    for _ in 0..40 {
        pr.encode(
            &mut gpu, &mut enc, src, dst_a, rgba, &view, &foggy, None, None,
        )
        .unwrap();
    }
    for _ in 0..3 {
        pr.begin_frame(&mut gpu);
    }
    gpu.try_submit(enc)
        .expect("a ring grown while an encoder was open must outlive that encoder");
    assert!(overlap_texel(&mut gpu, dst_a, 8, 4, 4)[0] > 180);

    for t in [src, dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    pr.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Shared setup for the `Shadow2dPass` overlap tests: a contact shadow whose core is fully
/// covered, resolved onto white 32x32 targets.
mod shadow_overlap {
    use engine_gpu::{GpuDevice, TextureHandle};
    use engine_gpu_2d::{
        ShadowCaster2d, ShadowCasterInput2d, ShadowFrame2d, ShadowResolveFrame2d, ShadowSettings2d,
    };

    pub fn caster(at: [f64; 2]) -> ShadowCasterInput2d {
        ShadowCasterInput2d::contact_only(1, at, [16.0, 16.0], ShadowCaster2d::contact_only())
    }
    pub fn frame<'a>(
        size: u32,
        art_zoom: u32,
        settings: &'a ShadowSettings2d,
        casters: &'a [ShadowCasterInput2d],
    ) -> ShadowFrame2d<'a> {
        ShadowFrame2d {
            camera_origin_world_px: [0.0, 0.0],
            target_size_texels: [size, size],
            art_zoom,
            scene_density: 1,
            settings,
            casters,
        }
    }
    pub fn resolve(target: TextureHandle, rgb: f32) -> ShadowResolveFrame2d {
        ShadowResolveFrame2d {
            target_color: target,
            target_size_px: [32, 32],
            color_rgb: [rgb; 3],
            opacity: 1.0,
        }
    }
    pub fn white(gpu: &mut GpuDevice, t: TextureHandle) {
        gpu.write_texture_2d(t, &[255; 4].repeat(32 * 32)).unwrap();
    }
    pub fn pixels(gpu: &mut GpuDevice, t: TextureHandle) -> Vec<u8> {
        gpu.readback_rgba8(t).unwrap()
    }
    pub fn darkest(gpu: &mut GpuDevice, t: TextureHandle) -> u8 {
        pixels(gpu, t).chunks(4).map(|p| p[0]).min().unwrap()
    }
}

/// Two `Shadow2dPass` masks or resolves before one submit, on one encoder or on two submitted
/// out of order, each use their own uniforms: both used to queue-write into one mask uniform and
/// one resolve uniform, so the first view's shadow took the second view's zoom and colour. Its
/// vertex ring also used to be reused two frames on while an encoder that drew from it was open.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn shadow_2d_pass_overlapping_encodes_keep_their_own_uniforms() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{Shadow2dPass, ShadowSettings2d};
    use shadow_overlap::{caster, darkest, frame, pixels, resolve, white};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pass = Shadow2dPass::new(&mut gpu, 32, 32).unwrap();
    let settings = ShadowSettings2d::enabled_default();
    let here = [caster([8.0, 8.0])];
    let elsewhere = [caster([12.0, 0.0])];
    let dst_a = overlap_target(&mut gpu, 32);
    let dst_b = overlap_target(&mut gpu, 32);

    // The reference: one mask and a black resolve, alone.
    white(&mut gpu, dst_a);
    let mut enc = gpu.create_encoder("sh_reference");
    pass.encode_mask(&mut gpu, &mut enc, &frame(32, 1, &settings, &here))
        .unwrap();
    pass.encode_resolve(&mut gpu, &mut enc, resolve(dst_a, 0.0))
        .unwrap();
    gpu.try_submit(enc).unwrap();
    let reference = pixels(&mut gpu, dst_a);
    assert_eq!(
        darkest(&mut gpu, dst_a),
        0,
        "the reference has a black core"
    );

    let round = |gpu: &mut GpuDevice, pass: &mut Shadow2dPass| {
        // Resolve colour: black onto A, then white onto B, from one mask on one encoder.
        white(gpu, dst_a);
        white(gpu, dst_b);
        let mut enc = gpu.create_encoder("sh_overlap_resolve");
        pass.encode_mask(gpu, &mut enc, &frame(32, 1, &settings, &here))
            .unwrap();
        pass.encode_resolve(gpu, &mut enc, resolve(dst_a, 0.0))
            .unwrap();
        pass.encode_resolve(gpu, &mut enc, resolve(dst_b, 1.0))
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert_eq!(
            pixels(gpu, dst_a),
            reference,
            "first resolve keeps its colour"
        );
        assert_eq!(darkest(gpu, dst_b), 255, "second resolve is white");

        // Mask zoom: A at zoom 1, then B at zoom 2, on one encoder.
        white(gpu, dst_a);
        white(gpu, dst_b);
        let mut enc = gpu.create_encoder("sh_overlap_mask");
        pass.encode_mask(gpu, &mut enc, &frame(32, 1, &settings, &here))
            .unwrap();
        pass.encode_resolve(gpu, &mut enc, resolve(dst_a, 0.0))
            .unwrap();
        pass.encode_mask(gpu, &mut enc, &frame(32, 2, &settings, &here))
            .unwrap();
        pass.encode_resolve(gpu, &mut enc, resolve(dst_b, 0.0))
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert_eq!(pixels(gpu, dst_a), reference, "first mask keeps its zoom");

        // Two encoders, the newer submitted first, two frames apart, the newer casting elsewhere.
        white(gpu, dst_a);
        white(gpu, dst_b);
        pass.begin_frame(gpu);
        let mut first = gpu.create_encoder("sh_overlap_first");
        pass.encode_mask(gpu, &mut first, &frame(32, 1, &settings, &here))
            .unwrap();
        pass.encode_resolve(gpu, &mut first, resolve(dst_a, 0.0))
            .unwrap();
        pass.begin_frame(gpu);
        pass.begin_frame(gpu);
        let mut second = gpu.create_encoder("sh_overlap_second");
        pass.encode_mask(gpu, &mut second, &frame(32, 1, &settings, &elsewhere))
            .unwrap();
        pass.encode_resolve(gpu, &mut second, resolve(dst_b, 1.0))
            .unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        assert_eq!(
            pixels(gpu, dst_a),
            reference,
            "older encoder submitted last"
        );
    };
    round(&mut gpu, &mut pass);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut pass);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    for t in [dst_a, dst_b] {
        gpu.destroy_texture(t).unwrap();
    }
    pass.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Resizing `Shadow2dPass`'s mask (a mask encode at another size) while an open encoder still
/// draws into and resolves the old one used to destroy it, so that encoder's submit failed.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn shadow_2d_pass_resize_keeps_the_mask_an_open_encoder_uses() {
    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{Shadow2dPass, ShadowSettings2d};
    use shadow_overlap::{caster, darkest, frame, resolve, white};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut pass = Shadow2dPass::new(&mut gpu, 32, 32).unwrap();
    let settings = ShadowSettings2d::enabled_default();
    let here = [caster([8.0, 8.0])];
    let dst = overlap_target(&mut gpu, 32);
    white(&mut gpu, dst);

    let mut enc = gpu.create_encoder("sh_resize");
    pass.encode_mask(&mut gpu, &mut enc, &frame(32, 1, &settings, &here))
        .unwrap();
    pass.encode_resolve(&mut gpu, &mut enc, resolve(dst, 0.0))
        .unwrap();
    pass.encode_mask(&mut gpu, &mut enc, &frame(16, 1, &settings, &here))
        .unwrap();
    gpu.try_submit(enc)
        .expect("a resize must not destroy the mask an open encoder uses");
    assert_eq!(
        darkest(&mut gpu, dst),
        0,
        "the first view's shadow is drawn"
    );

    // Once that encoder has finished, the next frame frees the old mask.
    pass.begin_frame(&mut gpu);
    gpu.destroy_texture(dst).unwrap();
    pass.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// `MaterialLibrary2d::begin_frame` used to count frames, not finished encoders: after three calls
/// with an encoder still open, a later post material reused that encoder's uniform slot, and a
/// scratch texture, uniform ring or hot-reloaded program it had retired was destroyed under it.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn material_2d_library_keeps_what_an_open_encoder_uses_across_frames() {
    use std::collections::BTreeMap;

    use engine_gpu::{GpuDevice, NegotiationPolicy};
    use engine_gpu_2d::{
        MaterialBlend2d, MaterialDef, MaterialImage2d, MaterialLibrary2d, MaterialParameter2d,
        MaterialStage2d, MaterialTextureDef2d, MaterialUniformDef2d,
    };

    const RED: [u8; 4] = [255, 0, 0, 255];
    let def = MaterialDef {
        id: "tint".to_owned(),
        shader: "materials/tint.wgsl".to_owned(),
        stage: MaterialStage2d::PostFog,
        blend: MaterialBlend2d::Replace,
        vertex_hook: false,
        uniforms: vec![MaterialUniformDef2d {
            name: "tint".to_owned(),
            default: MaterialParameter2d::Vec4([0.0, 0.0, 0.0, 1.0]),
        }],
        textures: vec![MaterialTextureDef2d {
            name: "mask".to_owned(),
            path: "textures/mask.png".to_owned(),
        }],
    };
    let wgsl = "fn material_fragment(pixel: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    return vec4<f32>(param_tint().rgb * tex_mask(vec2<i32>(0, 0)).r, 1.0);\n}\n";
    let white = || [MaterialImage2d::new(1, 1, vec![255; 4])];
    let tint = |rgb: [f32; 3]| {
        BTreeMap::from([(
            "tint".to_owned(),
            MaterialParameter2d::Vec4([rgb[0], rgb[1], rgb[2], 1.0]),
        )])
    };
    let (red, green) = (tint([1.0, 0.0, 0.0]), tint([0.0, 1.0, 0.0]));

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut lib = MaterialLibrary2d::new(&mut gpu).unwrap();
    lib.register(&mut gpu, def.clone(), wgsl, &white()).unwrap();
    let dst_a = overlap_target(&mut gpu, 16);
    let dst_b = overlap_target(&mut gpu, 16);
    let dst_c = overlap_target(&mut gpu, 32);

    // Slot reuse: A stays open for three frames while B draws green and submits each frame.
    lib.begin_frame(&mut gpu);
    let mut enc_a = gpu.create_encoder("mat_open_a");
    lib.encode_post_material(&mut gpu, &mut enc_a, "tint", &red, dst_a, None)
        .unwrap();
    for _ in 0..3 {
        lib.begin_frame(&mut gpu);
        let mut enc_b = gpu.create_encoder("mat_b");
        lib.encode_post_material(&mut gpu, &mut enc_b, "tint", &green, dst_b, None)
            .unwrap();
        gpu.try_submit(enc_b).unwrap();
    }
    gpu.try_submit(enc_a).unwrap();
    assert_eq!(
        overlap_texel(&mut gpu, dst_a, 16, 8, 8),
        RED,
        "the open encoder keeps its tint"
    );

    // A scratch texture replaced at another size while A is open.
    lib.begin_frame(&mut gpu);
    let mut enc_a = gpu.create_encoder("mat_scratch_a");
    lib.encode_post_material(&mut gpu, &mut enc_a, "tint", &red, dst_a, None)
        .unwrap();
    lib.begin_frame(&mut gpu);
    let mut enc_b = gpu.create_encoder("mat_scratch_b");
    lib.encode_post_material(&mut gpu, &mut enc_b, "tint", &green, dst_c, None)
        .unwrap();
    gpu.try_submit(enc_b).unwrap();
    for _ in 0..3 {
        lib.begin_frame(&mut gpu);
    }
    gpu.try_submit(enc_a)
        .expect("a scratch replaced while an encoder was open must outlive it");

    // A hot reload while A is open.
    let mut enc_a = gpu.create_encoder("mat_reload_a");
    lib.encode_post_material(&mut gpu, &mut enc_a, "tint", &red, dst_a, None)
        .unwrap();
    lib.register(&mut gpu, def.clone(), wgsl, &white()).unwrap();
    for _ in 0..3 {
        lib.begin_frame(&mut gpu);
    }
    gpu.try_submit(enc_a)
        .expect("a program replaced while an encoder was open must outlive it");

    // Enough materials on one open encoder to outgrow the uniform ring, then three frames.
    // Each material takes 768 bytes of a 64 KiB frame partition.
    let mut enc = gpu.create_encoder("mat_grow");
    for _ in 0..120 {
        lib.encode_post_material(&mut gpu, &mut enc, "tint", &red, dst_a, None)
            .unwrap();
    }
    for _ in 0..3 {
        lib.begin_frame(&mut gpu);
    }
    gpu.try_submit(enc)
        .expect("a ring grown while an encoder was open must outlive it");
    assert_eq!(overlap_texel(&mut gpu, dst_a, 16, 8, 8), RED);

    for t in [dst_a, dst_b, dst_c] {
        gpu.destroy_texture(t).unwrap();
    }
    lib.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Two `WorldBloom2dPass` blooms before one submit, on one encoder or on two submitted out of
/// order, each use their own settings: both used to queue-write into one set of uniforms, so the
/// first target took the second bloom's intensity. A bloom at another scene size used to destroy
/// the pyramid an open encoder still used. Copies are kept for reuse.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn world_bloom_2d_pass_overlapping_encodes_keep_their_own_settings_and_chain() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureHandle};
    use engine_gpu_2d::{BloomSettings2d, LookQuality2d, WorldBloom2dPass};

    let faint = BloomSettings2d {
        enabled: true,
        threshold: 0.0,
        intensity: 0.01,
        levels: 1,
        down_offset: 2.0,
        up_offset: 0.5625,
    };
    let strong = BloomSettings2d {
        intensity: 2.0,
        ..faint
    };
    let grey = |gpu: &mut GpuDevice, t: TextureHandle, side: usize| {
        gpu.write_texture_2d(t, &[80, 80, 80, 255].repeat(side * side))
            .unwrap();
    };
    let centre = |gpu: &mut GpuDevice, t: TextureHandle| overlap_texel(gpu, t, 16, 8, 8)[0];
    let q = LookQuality2d::High;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut wb = WorldBloom2dPass::new(&mut gpu).unwrap();
    let dst_a = overlap_target(&mut gpu, 16);
    let dst_b = overlap_target(&mut gpu, 16);
    let dst_c = overlap_target(&mut gpu, 32);

    let round = |gpu: &mut GpuDevice, wb: &mut WorldBloom2dPass| {
        grey(gpu, dst_a, 16);
        grey(gpu, dst_b, 16);
        let mut enc = gpu.create_encoder("bloom_overlap_one");
        wb.apply(gpu, &mut enc, dst_a, [16, 16], [0, 0], 1, q, &faint)
            .unwrap();
        wb.apply(gpu, &mut enc, dst_b, [16, 16], [0, 0], 1, q, &strong)
            .unwrap();
        gpu.try_submit(enc).unwrap();
        let (a, b) = (centre(gpu, dst_a), centre(gpu, dst_b));
        assert!(a <= 90, "first bloom on a shared encoder stays faint: {a}");
        assert!(b >= 200, "second bloom on a shared encoder is strong: {b}");

        grey(gpu, dst_a, 16);
        grey(gpu, dst_b, 16);
        let mut first = gpu.create_encoder("bloom_overlap_first");
        wb.apply(gpu, &mut first, dst_a, [16, 16], [0, 0], 1, q, &faint)
            .unwrap();
        let mut second = gpu.create_encoder("bloom_overlap_second");
        wb.apply(gpu, &mut second, dst_b, [16, 16], [0, 0], 1, q, &strong)
            .unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        let (a, b) = (centre(gpu, dst_a), centre(gpu, dst_b));
        assert!(a <= 90, "older encoder submitted last stays faint: {a}");
        assert!(b >= 200, "newer encoder submitted first is strong: {b}");
    };
    round(&mut gpu, &mut wb);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut wb);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    // Another scene size on the same open encoder.
    grey(&mut gpu, dst_a, 16);
    grey(&mut gpu, dst_c, 32);
    let mut enc = gpu.create_encoder("bloom_resize");
    wb.apply(&mut gpu, &mut enc, dst_a, [16, 16], [0, 0], 1, q, &faint)
        .unwrap();
    wb.apply(&mut gpu, &mut enc, dst_c, [32, 32], [0, 0], 1, q, &strong)
        .unwrap();
    gpu.try_submit(enc)
        .expect("a bloom at another size must not destroy the chain an open encoder uses");

    for t in [dst_a, dst_b, dst_c] {
        gpu.destroy_texture(t).unwrap();
    }
    wb.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Two `PostScreenEffects2dPass` contact-shadow draws before one submit each use their own
/// colour: both used to queue-write into one uniform, so the first target took the second's
/// colour. A draw at another target size used to destroy the snapshot and uniform an open
/// encoder still used, for contacts and for ground-focus depth of field alike.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn post_screen_effects_2d_pass_overlapping_encodes_keep_their_own_slots() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureHandle};
    use engine_gpu_2d::{GroundFocus2d, PostContact2d, PostScreenEffects2dPass};

    let contacts = [PostContact2d {
        center: [0.5, 0.5],
        radius: [0.5, 0.5],
    }];
    let focus = GroundFocus2d {
        center_y: 0.5,
        half_width: 0.1,
        max_radius_px: 4.0,
    };
    let white = |gpu: &mut GpuDevice, t: TextureHandle, side: usize| {
        gpu.write_texture_2d(t, &[255; 4].repeat(side * side))
            .unwrap();
    };
    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
    let is_red = |p: [u8; 4]| p[0] > 200 && p[2] < 50;
    let is_blue = |p: [u8; 4]| p[2] > 200 && p[0] < 50;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let mut se = PostScreenEffects2dPass::new(&mut gpu).unwrap();
    let dst_a = overlap_target(&mut gpu, 16);
    let dst_b = overlap_target(&mut gpu, 16);
    let dst_c = overlap_target(&mut gpu, 32);
    let full = [0, 0, 16, 16];

    let round = |gpu: &mut GpuDevice, se: &mut PostScreenEffects2dPass| {
        white(gpu, dst_a, 16);
        white(gpu, dst_b, 16);
        let mut enc = gpu.create_encoder("fx_overlap_one");
        se.encode_contacts(gpu, &mut enc, dst_a, [16, 16], full, &contacts, RED)
            .unwrap();
        se.encode_contacts(gpu, &mut enc, dst_b, [16, 16], full, &contacts, BLUE)
            .unwrap();
        gpu.try_submit(enc).unwrap();
        let (a, b) = (
            overlap_texel(gpu, dst_a, 16, 8, 8),
            overlap_texel(gpu, dst_b, 16, 8, 8),
        );
        assert!(is_red(a), "first contacts on a shared encoder: {a:?}");
        assert!(is_blue(b), "second contacts on a shared encoder: {b:?}");

        white(gpu, dst_a, 16);
        white(gpu, dst_b, 16);
        let mut first = gpu.create_encoder("fx_overlap_first");
        se.encode_contacts(gpu, &mut first, dst_a, [16, 16], full, &contacts, RED)
            .unwrap();
        let mut second = gpu.create_encoder("fx_overlap_second");
        se.encode_contacts(gpu, &mut second, dst_b, [16, 16], full, &contacts, BLUE)
            .unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        let (a, b) = (
            overlap_texel(gpu, dst_a, 16, 8, 8),
            overlap_texel(gpu, dst_b, 16, 8, 8),
        );
        assert!(is_red(a), "older encoder submitted last: {a:?}");
        assert!(is_blue(b), "newer encoder submitted first: {b:?}");
    };
    round(&mut gpu, &mut se);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut se);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    // Another target size on the same open encoder, for contacts and for depth of field.
    let mut enc = gpu.create_encoder("fx_resize");
    se.encode_contacts(&mut gpu, &mut enc, dst_a, [16, 16], full, &contacts, RED)
        .unwrap();
    se.encode_contacts(
        &mut gpu,
        &mut enc,
        dst_c,
        [32, 32],
        [0, 0, 32, 32],
        &contacts,
        BLUE,
    )
    .unwrap();
    se.encode_ground_focus_dof(&mut gpu, &mut enc, dst_a, [16, 16], full, focus)
        .unwrap();
    se.encode_ground_focus_dof(&mut gpu, &mut enc, dst_c, [32, 32], [0, 0, 32, 32], focus)
        .unwrap();
    gpu.try_submit(enc)
        .expect("a draw at another size must not destroy what an open encoder uses");

    for t in [dst_a, dst_b, dst_c] {
        gpu.destroy_texture(t).unwrap();
    }
    se.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Shared setup for the `ProxyMask2dPass` / `OcclusionMap2dPass` overlap tests: box casters on a
/// white 1x1 texture, lit from one direction.
mod proxy_overlap {
    use engine_gpu::{GpuDevice, TextureDesc, TextureFormat, TextureHandle, TextureUsage};
    use engine_gpu_2d::{
        IRect2d, LightProxy2d, LightingSettings2d, LookQuality2d, OcclusionFrame2d, PartShape2d,
        ProxyCasterInput2d, ProxyMaskFrame2d, ProxyPart2d, ShadowSettings2d,
    };

    pub fn white_1x1(gpu: &mut GpuDevice) -> TextureHandle {
        let t = gpu
            .create_texture(&TextureDesc {
                label: "proxy_overlap_1x1".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.write_texture_2d(t, &[255; 4]).unwrap();
        t
    }
    pub fn casters(tex: TextureHandle, n: u64) -> Vec<ProxyCasterInput2d> {
        (1..=n)
            .map(|id| {
                ProxyCasterInput2d::rgba_proxy(
                    id,
                    tex,
                    [1, 1],
                    [0.0, 0.0],
                    [8.0, 12.0],
                    LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
                        min: [-3.0, -3.0, 0.0],
                        max: [3.0, 0.0, 10.0],
                    })]),
                )
            })
            .collect()
    }
    pub fn mask_frame<'a>(
        size: u32,
        origin_x: i64,
        settings: &'a ShadowSettings2d,
        casters: &'a [ProxyCasterInput2d],
    ) -> ProxyMaskFrame2d<'a> {
        ProxyMaskFrame2d {
            target_size: [size, size],
            target_origin_texels: [origin_x, 0],
            art_zoom: 1,
            density: 1,
            direction: Some([0.5, 0.25]),
            contact_strength: 1.0,
            shadow_bias_px: 0.5,
            shadow_settings: settings,
            casters,
        }
    }
    pub fn occ_frame<'a>(
        view: IRect2d,
        lighting: &'a LightingSettings2d,
        shadows: &'a ShadowSettings2d,
        casters: &'a [ProxyCasterInput2d],
    ) -> OcclusionFrame2d<'a> {
        OcclusionFrame2d {
            view_rect: view,
            art_zoom: 1,
            quality: LookQuality2d::Medium,
            lights: [Some((1, [0.5, 0.25])), None],
            extra_receiver_and_caster_height: 0.0,
            lighting_settings: lighting,
            shadow_settings: shadows,
            sprites: casters,
            oblique_meshes: &[],
        }
    }
    /// A copy target for a `side` texture of `format`.
    pub fn snapshot(gpu: &mut GpuDevice, w: u32, h: u32, format: TextureFormat) -> TextureHandle {
        gpu.create_texture(&TextureDesc {
            label: "proxy_overlap_snapshot".to_owned(),
            width: w,
            height: h,
            format,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap()
    }
}

/// Two `ProxyMask2dPass` masks before one submit each draw their own view: both used to
/// queue-write their uniform and instances into the same buffers, so the first mask drew the
/// second view's shadows. A mask at another size, or one that outgrew the instance buffer, used to
/// destroy what an open encoder still drew into or from.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn proxy_mask_2d_pass_overlapping_encodes_keep_their_own_view() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureFormat};
    use engine_gpu_2d::{ProxyMask2dPass, ShadowSettings2d};
    use proxy_overlap::{casters, mask_frame, snapshot, white_1x1};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let tex = white_1x1(&mut gpu);
    let mut pm = ProxyMask2dPass::new(&mut gpu, 16, 16).unwrap();
    let ss = ShadowSettings2d::default();
    let one = casters(tex, 1);
    let many = casters(tex, 20);

    // References: the mask seen from x = 0 and from x = 4, each alone.
    let mut reference = Vec::new();
    for origin in [0, 4] {
        let mut enc = gpu.create_encoder("pm_reference");
        pm.encode(&mut gpu, &mut enc, &mask_frame(16, origin, &ss, &one))
            .unwrap();
        gpu.try_submit(enc).unwrap();
        reference.push(gpu.readback_texture_bytes(pm.mask_texture()).unwrap());
    }
    assert!(
        reference[0].iter().any(|&b| b > 0),
        "the caster casts a shadow"
    );
    assert_ne!(reference[0], reference[1], "the two views differ");
    let snap_a = snapshot(&mut gpu, 16, 16, TextureFormat::R8Unorm);
    let snap_b = snapshot(&mut gpu, 16, 16, TextureFormat::R8Unorm);

    let round = |gpu: &mut GpuDevice, pm: &mut ProxyMask2dPass| {
        let mut enc = gpu.create_encoder("pm_overlap_one");
        pm.encode(gpu, &mut enc, &mask_frame(16, 0, &ss, &one))
            .unwrap();
        enc.copy_texture_to_texture_mip(gpu, pm.mask_texture(), 0, snap_a, 0, 16, 16)
            .unwrap();
        pm.encode(gpu, &mut enc, &mask_frame(16, 4, &ss, &one))
            .unwrap();
        enc.copy_texture_to_texture_mip(gpu, pm.mask_texture(), 0, snap_b, 0, 16, 16)
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert_eq!(
            gpu.readback_texture_bytes(snap_a).unwrap(),
            reference[0],
            "first mask"
        );
        assert_eq!(
            gpu.readback_texture_bytes(snap_b).unwrap(),
            reference[1],
            "second mask"
        );

        let mut first = gpu.create_encoder("pm_overlap_first");
        pm.encode(gpu, &mut first, &mask_frame(16, 0, &ss, &one))
            .unwrap();
        first
            .copy_texture_to_texture_mip(gpu, pm.mask_texture(), 0, snap_a, 0, 16, 16)
            .unwrap();
        let mut second = gpu.create_encoder("pm_overlap_second");
        pm.encode(gpu, &mut second, &mask_frame(16, 4, &ss, &one))
            .unwrap();
        gpu.try_submit(second).unwrap();
        gpu.try_submit(first).unwrap();
        assert_eq!(
            gpu.readback_texture_bytes(snap_a).unwrap(),
            reference[0],
            "older encoder submitted last"
        );
    };
    round(&mut gpu, &mut pm);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut pm);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    // Another size, then more casters than the instance buffer holds, on one open encoder.
    let mut enc = gpu.create_encoder("pm_resize_grow");
    pm.encode(&mut gpu, &mut enc, &mask_frame(16, 0, &ss, &one))
        .unwrap();
    pm.encode(&mut gpu, &mut enc, &mask_frame(32, 0, &ss, &one))
        .unwrap();
    pm.encode(&mut gpu, &mut enc, &mask_frame(32, 0, &ss, &many))
        .unwrap();
    gpu.try_submit(enc)
        .expect("a resize or growth must not destroy what an open encoder uses");

    for t in [tex, snap_a, snap_b] {
        gpu.destroy_texture(t).unwrap();
    }
    pm.destroy(&mut gpu);
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}

/// Two `OcclusionMap2dPass` maps before one submit each draw their own view: both used to
/// queue-write their instances into the same buffer, so the first map drew the second view's
/// casters. A map of another size used to destroy the map and depth an open encoder still drew.
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run: needs a GPU adapter"
)]
fn occlusion_map_2d_pass_overlapping_encodes_keep_their_own_maps() {
    use engine_gpu::{GpuDevice, NegotiationPolicy, TextureFormat};
    use engine_gpu_2d::{IRect2d, LightingSettings2d, OcclusionMap2dPass, ShadowSettings2d};
    use proxy_overlap::{casters, occ_frame, snapshot, white_1x1};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let baseline = gpu.resource_stats();
    let tex = white_1x1(&mut gpu);
    let mut occ = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let lighting = LightingSettings2d {
        enabled: true,
        ..LightingSettings2d::default()
    };
    let ss = ShadowSettings2d::default();
    let one = casters(tex, 1);
    let here = IRect2d::new(0, 0, 16, 16);
    let shifted = IRect2d::new(4, 0, 20, 16);

    // References: the map for each view alone (the same fitted size).
    let mut reference = Vec::new();
    let mut map_size = (0, 0);
    for view in [here, shifted] {
        let mut enc = gpu.create_encoder("occ_reference");
        let stats = occ
            .prepare_and_encode(&mut gpu, &mut enc, &occ_frame(view, &lighting, &ss, &one))
            .unwrap();
        assert_eq!(stats.active_maps, 1);
        gpu.try_submit(enc).unwrap();
        let map = occ.map_entry(0).unwrap().texture;
        map_size = gpu.texture_dimensions(map).unwrap();
        reference.push(gpu.readback_texture_bytes(map).unwrap());
    }
    assert_eq!(reference[0].len(), reference[1].len(), "one fitted size");
    assert_ne!(reference[0], reference[1], "the two views differ");
    let (w, h) = map_size;
    let snap = snapshot(&mut gpu, w, h, TextureFormat::Rgba8Unorm);

    let round = |gpu: &mut GpuDevice, occ: &mut OcclusionMap2dPass| {
        let mut enc = gpu.create_encoder("occ_overlap_one");
        occ.prepare_and_encode(gpu, &mut enc, &occ_frame(here, &lighting, &ss, &one))
            .unwrap();
        let map = occ.map_entry(0).unwrap().texture;
        enc.copy_texture_to_texture_mip(gpu, map, 0, snap, 0, w, h)
            .unwrap();
        occ.prepare_and_encode(gpu, &mut enc, &occ_frame(shifted, &lighting, &ss, &one))
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert_eq!(
            gpu.readback_texture_bytes(snap).unwrap(),
            reference[0],
            "first map"
        );
        let map = occ.map_entry(0).unwrap().texture;
        assert_eq!(
            gpu.readback_texture_bytes(map).unwrap(),
            reference[1],
            "second map"
        );
    };
    round(&mut gpu, &mut occ);
    let after_first = gpu.resource_stats();
    round(&mut gpu, &mut occ);
    assert_eq!(
        gpu.resource_stats(),
        after_first,
        "a repeat reuses the kept copies"
    );

    // A map of another size on the same open encoder.
    let mut enc = gpu.create_encoder("occ_resize");
    occ.prepare_and_encode(&mut gpu, &mut enc, &occ_frame(here, &lighting, &ss, &one))
        .unwrap();
    occ.prepare_and_encode(
        &mut gpu,
        &mut enc,
        &occ_frame(IRect2d::new(0, 0, 32, 32), &lighting, &ss, &one),
    )
    .unwrap();
    gpu.try_submit(enc)
        .expect("a map of another size must not destroy the one an open encoder draws");

    for t in [tex, snap] {
        gpu.destroy_texture(t).unwrap();
    }
    occ.destroy(&mut gpu);
    assert_eq!(gpu.resource_stats(), baseline, "no leaked resources");
}
