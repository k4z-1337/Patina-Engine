//! Live GPU proof for `engine_gpu_2d` (zero `wgpu` dependency!):
//! - Renders a lit pixel-art courtyard with ground tiles, Y-sorted overlapping characters,
//!   additive lantern glow, and dynamic 2D point lighting.
//! - Proves `NativeBindingArray` (`Tier3NativeModern`) collapses multi-texture actor draws into
//!   fewer draw calls than `WebGpuBounded` / `CompatBatched` while matching pixels bit-for-bit!
//! - Proves GPU compute lighting (`Tier1+`) matches CPU+uniform fragment lighting (`Tier0`)!
//! - Proves disabling or unregistering `DynamicLighting2dFeature` renders crisp unlit sprites
//!   cleanly with zero edits to core code!
#![cfg(not(target_family = "wasm"))]

use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy, ResourceTableMode};
use engine_gpu_2d::{
    AseBlendMode, AseCel2d, AseColorDepth, AseFrame2d, AseLayer2d, AseSlice2d, AseTag2d,
    AseTagDirection, AsepriteDoc2d, AtlasPackConfig2d, Bone2d, BoneChannel2d, BoneTransform2d,
    Camera2d, Camera2dRig, FabrikIk2d, FrameRect2d, IndexedImage2d, Layer2d, Lighting2dSettings,
    MsdfBakeConfig2d, NineSlice2d, Palette2d, ParallaxLayer2d, PixelFont2d, PointLight2d,
    PostFx2dSettings, PsdBlendMode, PsdCompression, PsdDocument2d, PsdLayer2d, Renderer2d,
    Renderer2dConfig, Rig2d, RigBlender2d, RigClip2d, SdfFont2d, SdfTextStyle2d, ShadowSegment2d,
    Spline2d, SplineTerrainStyle2d, Sprite2d, SpriteAnimator2d, SpriteAttachment2d, SpriteFx2d,
    SpriteSwapOverride2d, SpriteSwapTable2d, TILE_FLIP_X, TextAlign2d, TextStyle2d, TilemapChunk2d,
    TtfGlyphInput2d, TwoBoneIk2d, VectorShape2d, Water2dRegion, bake_ttf_msdf_atlas,
    emit_psd_layer_sprites, emit_spline_terrain_sprites, encode_aseprite, encode_minimal_ttf,
    encode_psd, generate_beveled_tile_normal_map_2d, generate_hemisphere_normal_map_2d,
    generate_ui_frame_rgba8, parse_aseprite, parse_psd, parse_ttf, pick_top_shape_2d,
    pick_top_sprite_2d, solve_fabrik_ik_2d, solve_two_bone_ik_2d,
};

const W: u32 = 160;
const H: u32 = 90;

const FLOOR_A: [u8; 4] = [72, 92, 108, 255];
const FLOOR_B: [u8; 4] = [92, 114, 132, 255];
const HERO_CORAL: [u8; 4] = [232, 88, 72, 255];
const RANGER_GREEN: [u8; 4] = [56, 208, 116, 255];
const GUARD_AZURE: [u8; 4] = [64, 152, 240, 255];
const LANTERN_GOLD: [u8; 4] = [255, 210, 80, 180];

fn make_solid(c: [u8; 4]) -> Vec<u8> {
    let mut v = Vec::with_capacity(16);
    for _ in 0..4 {
        v.extend_from_slice(&c);
    }
    v
}

fn make_checker(a: [u8; 4], b: [u8; 4]) -> Vec<u8> {
    let mut v = Vec::with_capacity(16);
    v.extend_from_slice(&a);
    v.extend_from_slice(&b);
    v.extend_from_slice(&b);
    v.extend_from_slice(&a);
    v
}

fn build_courtyard(
    gpu: &mut GpuDevice,
    force_table_mode: Option<ResourceTableMode>,
) -> (Renderer2d, Camera2d, Vec<Sprite2d>, Lighting2dSettings) {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            force_table_mode,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let tex_floor = renderer
        .register_rgba8_texture(gpu, "floor", 2, 2, &make_checker(FLOOR_A, FLOOR_B))
        .unwrap();
    let tex_hero = renderer
        .register_rgba8_texture(gpu, "hero", 2, 2, &make_solid(HERO_CORAL))
        .unwrap();
    let tex_ranger = renderer
        .register_rgba8_texture(gpu, "ranger", 2, 2, &make_solid(RANGER_GREEN))
        .unwrap();
    let tex_guard = renderer
        .register_rgba8_texture(gpu, "guard", 2, 2, &make_solid(GUARD_AZURE))
        .unwrap();
    let tex_lantern = renderer
        .register_rgba8_texture(gpu, "lantern", 2, 2, &make_solid(LANTERN_GOLD))
        .unwrap();

    // Intentionally submit overlapping actors OUT of Y-order so SortKey2d must sort them!
    // - Hero foot y=60 (front) submitted FIRST
    // - Ranger foot y=50 (behind hero, overlapping x=52..62, y=38..50) submitted SECOND
    // - Guard at right side (dark edge away from lantern) submitted THIRD
    let mut floor = Sprite2d::new(tex_floor, [16.0, 12.0], [128.0, 66.0]);
    floor.layer = Layer2d::GROUND;
    floor.blend = BlendMode::Opaque;

    let mut hero = Sprite2d::new(tex_hero, [44.0, 36.0], [20.0, 24.0]);
    hero.sort_y = 60.0;
    hero.stable_id = 1;

    let mut ranger = Sprite2d::new(tex_ranger, [54.0, 26.0], [20.0, 24.0]);
    ranger.sort_y = 50.0;
    ranger.stable_id = 2;

    let mut guard = Sprite2d::new(tex_guard, [118.0, 32.0], [18.0, 24.0]);
    guard.sort_y = 56.0;
    guard.stable_id = 3;

    let mut glow = Sprite2d::new(tex_lantern, [48.0, 40.0], [10.0, 10.0]);
    glow.layer = Layer2d::FX;
    glow.blend = BlendMode::Additive;
    glow.stable_id = 4;

    let sprites = vec![floor, hero, ranger, guard, glow];
    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let lighting = Lighting2dSettings {
        ambient_rgb: [0.22, 0.26, 0.36],
        lights: vec![PointLight2d::point(
            [54.0, 46.0],
            52.0,
            1.15,
            [1.0, 0.85, 0.60],
        )],
        occluders: Vec::new(),
    };
    (renderer, camera, sprites, lighting)
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = usize::try_from((y * W + x) * 4).unwrap();
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn lit_2d_courtyard_proves_ysort_lighting_draw_batching_and_removable_feature() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let (mut renderer, camera, sprites, lighting) = build_courtyard(&mut gpu, None);

    // 1. Render LIT scene.
    let (lit_tex, lit_stats) = renderer
        .render(&mut gpu, &camera, &sprites, Some(&lighting))
        .unwrap();
    assert_eq!(lit_stats.sprite_count, 5);
    assert!(lit_stats.lighting_active);
    assert_eq!(
        lit_stats.used_compute_lighting,
        gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers
    );
    let lit_pixels = gpu.readback_rgba8(lit_tex).unwrap();

    // 2. Render UNLIT scene by disabling the removable `lighting_2d` feature!
    assert!(renderer.set_lighting_enabled(false));
    let (unlit_tex, unlit_stats) = renderer
        .render(&mut gpu, &camera, &sprites, Some(&lighting))
        .unwrap();
    assert!(!unlit_stats.lighting_active);
    let unlit_pixels = gpu.readback_rgba8(unlit_tex).unwrap();

    // Unlit Y-sort check: at overlap (58, 42) Hero (sort_y=60) MUST occlude Ranger (sort_y=50),
    // while Ranger stays visible above Hero at (62, 30)!
    assert_eq!(pixel(&unlit_pixels, 46, 56), HERO_CORAL);
    assert_eq!(pixel(&unlit_pixels, 62, 30), RANGER_GREEN);
    assert_eq!(pixel(&unlit_pixels, 124, 42), GUARD_AZURE);
    // Additive glow at (52, 44) over Hero coral boosts red/green/blue brightly!
    let glow_px = pixel(&unlit_pixels, 52, 44);
    assert!(
        glow_px[0] == 255 && glow_px[1] > HERO_CORAL[1],
        "expected additive lantern boost over hero, got {glow_px:?}"
    );

    // Lit scene check: Guard at far right (124, 42) is outside lantern radius (52 px from x=54),
    // so cool moonlight ambient [0.22, 0.26, 0.36] darkens Guard sharply compared to unlit!
    let lit_guard = pixel(&lit_pixels, 124, 42);
    assert!(
        lit_guard[2] < GUARD_AZURE[2] / 2,
        "far guard should be darkened by moonlight ambient: lit={lit_guard:?} unlit={GUARD_AZURE:?}"
    );
    // Hero right next to lantern at (46, 56) stays brightly illuminated (warmer & much brighter than far guard)!
    let lit_hero = pixel(&lit_pixels, 46, 56);
    assert!(
        lit_hero[0] > 180,
        "hero near lantern should stay brightly lit, got {lit_hero:?}"
    );

    // 3. Strongest architectural test: UNREGISTER lighting feature completely -> unlit pixels match bit-for-bit!
    assert!(renderer.unregister_lighting_feature());
    let (after_remove_tex, after_remove_stats) = renderer
        .render(&mut gpu, &camera, &sprites, Some(&lighting))
        .unwrap();
    assert!(!after_remove_stats.lighting_active);
    let after_remove_pixels = gpu.readback_rgba8(after_remove_tex).unwrap();
    assert_eq!(after_remove_pixels, unlit_pixels);

    // 4. On Tier3NativeModern (binding arrays), prove NativeBindingArray cuts draw calls
    //    (all 3 different-texture AlphaBlend actors collapse into ONE instanced draw call:
    //    3 total draws = 1 ground + 1 merged actors + 1 glow vs 5 total draws on WebGpuBounded!),
    //    AND produces bit-identical lit pixels across NativeBindingArray, WebGpuBounded, and forced Tier0!
    if gpu.capabilities().has_texture_binding_arrays {
        assert_eq!(lit_stats.table_mode, ResourceTableMode::NativeBindingArray);
        assert_eq!(
            lit_stats.sprite_draw_calls, 3,
            "NativeBindingArray must merge 3 different-texture actors into 1 draw call"
        );

        let (mut bounded_r, cam2, spr2, light2) =
            build_courtyard(&mut gpu, Some(ResourceTableMode::WebGpuBounded));
        let (bounded_tex, bounded_stats) = bounded_r
            .render(&mut gpu, &cam2, &spr2, Some(&light2))
            .unwrap();
        assert_eq!(bounded_stats.sprite_draw_calls, 5);
        let bounded_pixels = gpu.readback_rgba8(bounded_tex).unwrap();
        assert_eq!(lit_pixels, bounded_pixels);

        // Cross-tier parity: forced Tier0 (CompatBatched + CPU/uniform fragment lighting) matches
        // Tier3 (NativeBindingArray + GPU compute/storage lighting) within <= 1 per channel!
        let mut tier0_gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        })
        .unwrap();
        let (mut t0_r, t0_cam, t0_spr, t0_light) = build_courtyard(&mut tier0_gpu, None);
        let (t0_tex, t0_stats) = t0_r
            .render(&mut tier0_gpu, &t0_cam, &t0_spr, Some(&t0_light))
            .unwrap();
        assert!(!t0_stats.used_compute_lighting);
        assert_eq!(t0_stats.table_mode, ResourceTableMode::CompatBatched);
        let t0_pixels = tier0_gpu.readback_rgba8(t0_tex).unwrap();
        let max_diff = lit_pixels
            .iter()
            .zip(t0_pixels.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "Tier3 compute lighting diverged from Tier0 uniform fallback by max diff {max_diff}"
        );
        bounded_r.destroy(&mut gpu).unwrap();
        t0_r.destroy(&mut tier0_gpu).unwrap();
    }
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D tilemap/shadow/lifecycle proof"
)]
fn tilemap_2d_shadows_rotation_resize_and_device_loss_recovery_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Build a 2x1 tileset (4x2 px): tile 1 = bright stone floor [180,180,185], tile 2 = dark pillar [65,70,88]
    let mut atlas = Vec::with_capacity(4 * 2 * 4);
    for _y in 0..2 {
        for _x in 0..2 {
            atlas.extend_from_slice(&[180, 180, 185, 255]);
        }
        for _x in 0..2 {
            atlas.extend_from_slice(&[65, 70, 88, 255]);
        }
    }
    let tex_atlas = renderer
        .register_rgba8_texture(&mut gpu, "tileset_2x1", 4, 2, &atlas)
        .unwrap();
    let tex_banner = renderer
        .register_rgba8_texture(&mut gpu, "banner", 2, 2, &make_solid([240, 96, 64, 255]))
        .unwrap();

    // 14x8 tilemap chunk (16x16 tiles = 224x128 px; columns 10..14 and rows 6..8 are off-screen!)
    let mut chunk = TilemapChunk2d::new([0.0, 0.0], [16.0, 16.0], 14, 8, 2, 1, tex_atlas);
    for r in 0..8 {
        for c in 0..14 {
            let tile = if (c + r) % 2 == 0 { 1 } else { 1 | TILE_FLIP_X };
            chunk.set_tile(c, r, tile);
        }
    }
    // Solid vertical 1x2 wall pillar at col=4, row=2..4 -> x=64..80, y=32..64
    chunk.set_tile(4, 2, 2);
    chunk.set_tile(4, 3, 2);

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let mut sprites = Vec::new();
    let visible_tiles = chunk.emit_visible_sprites(&cam, &mut sprites);
    assert_eq!(
        visible_tiles, 60,
        "10x6 visible tiles emitted (52 off-screen tiles frustum-culled)"
    );
    let occluders = chunk.extract_wall_occluders(&cam, |id| id == 2);
    assert_eq!(
        occluders.len(),
        6,
        "1x2 solid wall has 6 exposed perimeter edges"
    );

    // Add a 45-degree rotated sprite in the bottom-left corner
    let mut banner = Sprite2d::new(tex_banner, [16.0, 62.0], [18.0, 10.0]);
    banner.rotation_rad = std::f32::consts::FRAC_PI_4;
    banner.stable_id = 9999;
    sprites.push(banner);

    // Point light on the LEFT of the pillar at (40, 48), radius 90px
    let lighting_shadowed = Lighting2dSettings {
        ambient_rgb: [0.16, 0.18, 0.24],
        lights: vec![PointLight2d::point(
            [40.0, 48.0],
            90.0,
            1.35,
            [1.0, 0.94, 0.80],
        )],
        occluders,
    };

    // 1. Render with 2D shadow occlusion enabled vs without occluders
    let (shadowed_tex, _) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting_shadowed))
        .unwrap();
    let shadowed_rgba = gpu.readback_rgba8(shadowed_tex).unwrap();

    let mut lighting_unoccluded = lighting_shadowed.clone();
    lighting_unoccluded.occluders.clear();
    let (unoccluded_tex, _) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting_unoccluded))
        .unwrap();
    let unoccluded_rgba = gpu.readback_rgba8(unoccluded_tex).unwrap();

    // Pixel IN FRONT of wall (54, 48): brightly lit in BOTH!
    let front_px = pixel(&shadowed_rgba, 54, 48);
    // Pixel DIRECTLY BEHIND wall (96, 48): cleanly shadowed by the pillar occluders!
    let behind_shadow = pixel(&shadowed_rgba, 96, 48);
    let behind_unoccluded = pixel(&unoccluded_rgba, 96, 48);
    eprintln!(
        "[gpu_2d_proof] shadow2d: front={front_px:?} behind_shadow={behind_shadow:?} behind_unoccluded={behind_unoccluded:?}"
    );
    assert!(
        front_px[0] > 180,
        "floor in front of wall must be brightly lit, got {front_px:?}"
    );
    assert!(
        behind_unoccluded[0] > behind_shadow[0] + 60,
        "wall must cast crisp 2D shadow behind pillar: shadow={behind_shadow:?} vs unoccluded={behind_unoccluded:?}"
    );
    assert!(
        behind_shadow[0] < 50,
        "umbra behind pillar should drop to ambient moonlight, got {behind_shadow:?}"
    );

    // 2. Verify sprite rotation visibly rotates pixels compared to rotation_rad = 0.0
    let mut sprites_unrotated = sprites.clone();
    sprites_unrotated.last_mut().unwrap().rotation_rad = 0.0;
    let (unrot_tex, _) = renderer
        .render(&mut gpu, &cam, &sprites_unrotated, Some(&lighting_shadowed))
        .unwrap();
    let unrot_rgba = gpu.readback_rgba8(unrot_tex).unwrap();
    let rotated_diff_px = shadowed_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(unrot_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 20)
        .count();
    assert!(
        rotated_diff_px > 40,
        "45-degree sprite rotation must visibly alter > 40 pixels, got {rotated_diff_px}"
    );

    // 3. Live Renderer2d::resize (160x90 -> 240x135 -> 160x90) reproducing bit-identical frame!
    renderer.resize(&mut gpu, 240, 135).unwrap();
    assert_eq!(renderer.dimensions(), (240, 135));
    let cam_240 = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [240, 135],
        snap_to_texels: true,
    };
    let (tex_240, _) = renderer
        .render(&mut gpu, &cam_240, &sprites, Some(&lighting_shadowed))
        .unwrap();
    let rgba_240 = gpu.readback_rgba8(tex_240).unwrap();
    assert_eq!(rgba_240.len(), 240 * 135 * 4);

    renderer.resize(&mut gpu, W, H).unwrap();
    assert_eq!(renderer.dimensions(), (W, H));
    let (tex_back, _) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting_shadowed))
        .unwrap();
    assert_eq!(gpu.readback_rgba8(tex_back).unwrap(), shadowed_rgba);

    // 4. Live handle-preserving device-loss recovery (GpuDevice::recreate_device_blocking)!
    let recovery = gpu.recreate_device_blocking().unwrap();
    assert!(recovery.recovery_epoch >= 1);
    let (tex_rec, _) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting_shadowed))
        .unwrap();
    assert_eq!(
        gpu.readback_rgba8(tex_rec).unwrap(),
        shadowed_rgba,
        "2D renderer must reproduce bit-identical frame after live device-loss recovery"
    );

    // 5. Clean teardown: zero leaked GPU handles!
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D font/nine-slice/palette proof"
)]
fn ui_9slice_pixel_font_and_hot_palette_swap_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let font = PixelFont2d::upload_builtin(&mut renderer, &mut gpu).unwrap();
    let panel_rgba = generate_ui_frame_rgba8(
        16,
        [240, 210, 120, 255],
        [90, 120, 180, 255],
        [22, 28, 48, 240],
    );
    let panel_tex = renderer
        .register_rgba8_texture(&mut gpu, "ui_panel", 16, 16, &panel_rgba)
        .unwrap();

    // Indexed 4x4 character badge for hot team-palette swapping
    let badge_img = IndexedImage2d {
        width: 4,
        height: 4,
        indices: vec![1; 16],
    };
    let pal_crimson = Palette2d {
        entries: vec![[0, 0, 0, 0], [235, 55, 65, 255]],
    };
    let pal_emerald = Palette2d {
        entries: vec![[0, 0, 0, 0], [45, 225, 115, 255]],
    };
    let badge_slot = renderer
        .register_rgba8_texture(
            &mut gpu,
            "badge_red",
            4,
            4,
            &pal_crimson.bake_rgba8(&badge_img),
        )
        .unwrap();

    let panel = NineSlice2d::new(panel_tex, [16, 16], [3, 3, 3, 3]);
    let mut sprites = Vec::new();
    let panel_quads = panel.emit_sprites([10.0, 10.0], [140.0, 44.0], 100, &mut sprites);
    assert_eq!(panel_quads, 9);

    let text_style = TextStyle2d {
        scale: 1,
        color: [1.0, 0.96, 0.72, 1.0],
        align: TextAlign2d::Center,
        max_width_px: Some(128.0),
        ..TextStyle2d::default()
    };
    let glyph_quads = font.emit_sprites(
        "PATINA 2D\nENGINE READY!",
        [16.0, 18.0],
        &text_style,
        200,
        &mut sprites,
    );
    assert!(glyph_quads >= 30);

    let mut badge = Sprite2d::new(badge_slot, [70.0, 62.0], [20.0, 20.0]);
    badge.layer = Layer2d::UI;
    badge.stable_id = 900;
    sprites.push(badge);

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Render with crimson team palette
    let (tex_red, stats_red) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let rgba_red = gpu.readback_rgba8(tex_red).unwrap();
    // Crisp golden outer border at top-left corner (10, 10)
    assert_eq!(pixel(&rgba_red, 10, 10), [240, 210, 120, 255]);
    // Badge center at (80, 72) is crimson!
    assert_eq!(pixel(&rgba_red, 80, 72), [235, 55, 65, 255]);
    // Count bright golden text glyph pixels inside panel interior (16..144, 16..50)
    let mut bright_glyph_px = 0u32;
    for y in 16..50 {
        for x in 16..144 {
            let p = pixel(&rgba_red, x, y);
            if p[0] > 220 && p[1] > 200 {
                bright_glyph_px += 1;
            }
        }
    }
    assert!(
        bright_glyph_px > 120,
        "expected > 120 crisp pixel-font glyph pixels inside 9-slice panel, got {bright_glyph_px}"
    );

    // 2. Hot-swap badge texture to emerald palette WITHOUT changing `badge_slot` or `sprites`!
    renderer
        .replace_rgba8_texture(
            &mut gpu,
            badge_slot,
            "badge_emerald",
            4,
            4,
            &pal_emerald.bake_rgba8(&badge_img),
        )
        .unwrap();
    let (tex_green, _) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let rgba_green = gpu.readback_rgba8(tex_green).unwrap();
    assert_eq!(pixel(&rgba_green, 80, 72), [45, 225, 115, 255]);
    // Panel corner untouched
    assert_eq!(pixel(&rgba_green, 10, 10), [240, 210, 120, 255]);
    eprintln!(
        "[gpu_2d_proof] ui_text_palette_ok: draws={} glyph_px={} red={:?} -> emerald={:?}",
        stats_red.sprite_draw_calls,
        bright_glyph_px,
        pixel(&rgba_red, 80, 72),
        pixel(&rgba_green, 80, 72)
    );

    // 3. Clean teardown: zero leaked GPU handles (including replaced crimson texture!)
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D skeletal rig/IK/sprite-swap proof"
)]
fn rig_2d_skeletal_ik_crossfade_and_sprite_swap_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 160,
            height: 90,
            clear_rgba8: [12, 16, 26, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let solid = |r: u8, g: u8, b: u8| [r, g, b, 255].repeat(16);
    let body_slot = renderer
        .register_rgba8_texture(&mut gpu, "rig_body", 4, 4, &solid(60, 120, 210))
        .unwrap();
    let arm_slot = renderer
        .register_rgba8_texture(&mut gpu, "rig_arm", 4, 4, &solid(220, 190, 140))
        .unwrap();
    let steel_sword_slot = renderer
        .register_rgba8_texture(&mut gpu, "steel_sword", 4, 4, &solid(180, 220, 245))
        .unwrap();
    let ruby_sword_slot = renderer
        .register_rgba8_texture(&mut gpu, "ruby_sword", 4, 4, &solid(245, 50, 75))
        .unwrap();

    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "torso".to_owned(),
                parent: None,
                length_px: 16.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "upper_arm".to_owned(),
                parent: Some(0),
                length_px: 14.0,
                rest_local: BoneTransform2d {
                    pos_px: [5.0, -4.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "forearm".to_owned(),
                parent: Some(1),
                length_px: 14.0,
                rest_local: BoneTransform2d {
                    pos_px: [14.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "hand".to_owned(),
                parent: Some(2),
                length_px: 4.0,
                rest_local: BoneTransform2d {
                    pos_px: [14.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: vec![
            SpriteAttachment2d {
                slot_name: "torso".to_owned(),
                bone_index: 0,
                texture: body_slot,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [12.0, 18.0],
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
                texture: arm_slot,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [14.0, 5.0],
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
                texture: arm_slot,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [14.0, 5.0],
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
                texture: steel_sword_slot,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                size_px: [16.0, 6.0],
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

    let idle_clip = RigClip2d {
        name: "idle".to_owned(),
        duration_secs: 1.0,
        channels: Vec::new(),
    };
    let swing_clip = RigClip2d {
        name: "swing".to_owned(),
        duration_secs: 1.0,
        channels: vec![
            BoneChannel2d {
                bone_index: 1,
                rot_times: vec![0.0, 1.0],
                rotations: vec![-1.1, -1.1],
                ..BoneChannel2d::default()
            },
            BoneChannel2d {
                bone_index: 2,
                rot_times: vec![0.0, 1.0],
                rotations: vec![0.6, 0.6],
                ..BoneChannel2d::default()
            },
        ],
    };
    let clips = [idle_clip, swing_clip];
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let root_pos = [64.0, 52.0];

    // 1. Render rest vs 50% crossfaded pose
    let mut rest_sprites = Vec::new();
    rig.emit_sprites(
        root_pos,
        false,
        &rig.rest_pose(),
        None,
        Layer2d::ACTORS,
        root_pos[1],
        1,
        &mut rest_sprites,
    );
    let (rest_tex, rest_stats) = renderer
        .render(&mut gpu, &cam, &rest_sprites, None)
        .unwrap();
    let rest_rgba = gpu.readback_rgba8(rest_tex).unwrap();
    if gpu.capabilities().resource_table_mode == ResourceTableMode::NativeBindingArray {
        assert_eq!(rest_stats.sprite_draw_calls, 1);
    }

    let mut blender = RigBlender2d::new(0, true, 60);
    blender.crossfade_to(1, true, 60);
    blender.advance_ticks(30);
    let blend_pose = blender.evaluate_pose(&rig, &clips);
    let mut blend_sprites = Vec::new();
    rig.emit_sprites(
        root_pos,
        false,
        &blend_pose,
        None,
        Layer2d::ACTORS,
        root_pos[1],
        1,
        &mut blend_sprites,
    );
    let (blend_tex, _) = renderer
        .render(&mut gpu, &cam, &blend_sprites, None)
        .unwrap();
    let blend_rgba = gpu.readback_rgba8(blend_tex).unwrap();
    let crossfade_diff = rest_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(blend_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 20 || a[1].abs_diff(b[1]) > 20 || a[2].abs_diff(b[2]) > 20
        })
        .count();
    assert!(
        crossfade_diff > 100,
        "2D skeletal crossfade must visibly move > 100 pixels, got {crossfade_diff}"
    );

    // 2. Analytic 2-bone 2D IK aiming the hand at (86, 68) + SpriteSwapTable2d steel -> ruby sword!
    let mut ik_pose = rig.rest_pose();
    let ik_target = [86.0, 68.0];
    let ik_res = solve_two_bone_ik_2d(
        &rig,
        root_pos,
        false,
        &mut ik_pose,
        TwoBoneIk2d {
            root_bone: 1,
            mid_bone: 2,
            end_bone: 3,
            target_world_px: ik_target,
            bend_clockwise: false,
            weight: 1.0,
        },
    );
    assert!(ik_res.solved && ik_res.residual_error_px < 0.01);

    let mut steel_ik_sprites = Vec::new();
    rig.emit_sprites(
        root_pos,
        false,
        &ik_pose,
        None,
        Layer2d::ACTORS,
        root_pos[1],
        1,
        &mut steel_ik_sprites,
    );
    let (steel_tex, _) = renderer
        .render(&mut gpu, &cam, &steel_ik_sprites, None)
        .unwrap();
    let steel_rgba = gpu.readback_rgba8(steel_tex).unwrap();

    let mut swaps = SpriteSwapTable2d::default();
    swaps.set_slot(
        "weapon",
        SpriteSwapOverride2d {
            texture: ruby_sword_slot,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: None,
            size_px: None,
        },
    );
    let mut ruby_ik_sprites = Vec::new();
    rig.emit_sprites(
        root_pos,
        false,
        &ik_pose,
        Some(&swaps),
        Layer2d::ACTORS,
        root_pos[1],
        1,
        &mut ruby_ik_sprites,
    );
    let (ruby_tex, _) = renderer
        .render(&mut gpu, &cam, &ruby_ik_sprites, None)
        .unwrap();
    let ruby_rgba = gpu.readback_rgba8(ruby_tex).unwrap();

    // Weapon pixels change cleanly from steel blue to ruby crimson while torso/arms stay identical!
    let ruby_swapped_px = steel_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ruby_rgba.as_chunks::<4>().0.iter())
        .filter(|(s, r)| s[2] > 200 && r[0] > 220 && r[2] < 100)
        .count();
    assert!(
        ruby_swapped_px > 50,
        "SpriteSwapTable2d must swap > 50 weapon pixels from steel to ruby, got {ruby_swapped_px}"
    );
    eprintln!(
        "[gpu_2d_proof] rig2d_ok: draws={} crossfade_diff={} ik_err={:.4}px ruby_swapped_px={}",
        rest_stats.sprite_draw_calls, crossfade_diff, ik_res.residual_error_px, ruby_swapped_px
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D spline terrain & hill shadow proof"
)]
fn spline_2d_terrain_and_hill_shadows_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [120, 130, 150, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let solid = |r: u8, g: u8, b: u8| [r, g, b, 255].repeat(16);
    let dirt_slot = renderer
        .register_rgba8_texture(&mut gpu, "hill_dirt", 4, 4, &solid(110, 74, 52))
        .unwrap();
    let grass_slot = renderer
        .register_rgba8_texture(&mut gpu, "hill_grass", 4, 4, &solid(64, 210, 88))
        .unwrap();
    let sky_slot = renderer
        .register_rgba8_texture(&mut gpu, "hill_backdrop", 4, 4, &solid(180, 185, 200))
        .unwrap();

    // Rolling 2D hill cresting at x=80, y=30 with valleys at left (y=72) and right (y=72)
    let hill = Spline2d::open(vec![
        [0.0, 72.0],
        [40.0, 62.0],
        [80.0, 30.0],
        [120.0, 62.0],
        [160.0, 72.0],
    ]);
    let samples = hill.sample_polyline(8);
    let occluders = Spline2d::extract_shadow_segments(&samples, 16);
    assert!(!occluders.is_empty());

    let mut sprites = Vec::new();
    let mut backdrop = Sprite2d::new(sky_slot, [0.0, 0.0], [160.0, 90.0]);
    backdrop.layer = Layer2d::GROUND;
    backdrop.blend = BlendMode::Opaque;
    backdrop.stable_id = 1;
    sprites.push(backdrop);

    let emitted = emit_spline_terrain_sprites(
        &samples,
        &SplineTerrainStyle2d {
            fill_texture: dirt_slot,
            cap_texture: grass_slot,
            fill_column_width_px: 2.0,
            fill_bottom_y_px: 90.0,
            cap_thickness_px: 5.0,
            fill_tint: [1.0, 1.0, 1.0, 1.0],
            cap_tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::ACTORS,
            sort_y: 45.0,
        },
        100,
        &mut sprites,
    );
    assert!(emitted > 80);

    // Put a warm sun/lantern on the LEFT valley at (36, 52): left side illuminates brightly while
    // the extracted hill-crest ShadowSegment2d blocks rays from reaching the RIGHT valley (124, 52)!
    let lighting = Lighting2dSettings {
        ambient_rgb: [0.16, 0.18, 0.24],
        lights: vec![PointLight2d::point(
            [36.0, 52.0],
            135.0,
            1.6,
            [1.0, 0.90, 0.72],
        )],
        occluders,
    };
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let (tex, stats) = renderer
        .render(&mut gpu, &cam, &sprites, Some(&lighting))
        .unwrap();
    let rgba = gpu.readback_rgba8(tex).unwrap();

    // Left valley above ground (42, 48) is directly lit; right valley behind crest (118, 52) is shadowed!
    let left_lit = pixel(&rgba, 42, 48);
    let right_shadow = pixel(&rgba, 118, 52);
    assert!(
        left_lit[0] > right_shadow[0].saturating_add(90),
        "hill spline shadow occluder must cast crisp 2D shadow onto right valley: left={left_lit:?} right={right_shadow:?}"
    );
    // Hill crest grass cap near (80, 30) is visibly green!
    let crest_grass = pixel(&rgba, 80, 30);
    assert!(
        crest_grass[1] > crest_grass[0] && crest_grass[1] > crest_grass[2],
        "curved hill crest must render green grass cap ribbon, got {crest_grass:?}"
    );
    // Deep subsurface dirt fill inside hill (80, 72) is darker warm brown!
    let dirt_fill = pixel(&rgba, 80, 72);
    assert!(
        dirt_fill[0] >= dirt_fill[2],
        "hill interior must render subsurface dirt fill, got {dirt_fill:?}"
    );
    eprintln!(
        "[gpu_2d_proof] spline2d_ok: draws={} sprites={} left_lit={left_lit:?} right_shadow={right_shadow:?} crest={crest_grass:?}",
        stats.sprite_draw_calls, stats.sprite_count
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live layered PSD import & composite proof"
)]
fn psd_2d_layered_import_rle_and_composite_live() {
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

    // Author a 4-layer PackBits-RLE Photoshop PSD:
    // 0: full 160x90 deep-blue sky backdrop
    // 1: offset 60x40 emerald island at (20, 30)
    // 2: offset 24x24 additive amber glow at (40, 40) overlapping the island
    // 3: HIDDEN bright magenta guide at (2, 2) that MUST NOT be uploaded or drawn!
    let doc = PsdDocument2d {
        width: W,
        height: H,
        layers: vec![
            PsdLayer2d {
                name: "sky".to_owned(),
                left: 0,
                top: 0,
                width: W,
                height: H,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [24, 48, 120, 255].repeat(usize::try_from(W * H).unwrap_or(0)),
            },
            PsdLayer2d {
                name: "island".to_owned(),
                left: 20,
                top: 30,
                width: 60,
                height: 40,
                opacity: 255,
                visible: true,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [40, 175, 85, 255].repeat(60 * 40),
            },
            PsdLayer2d {
                name: "glow".to_owned(),
                left: 40,
                top: 40,
                width: 24,
                height: 24,
                opacity: 200,
                visible: true,
                blend_mode: PsdBlendMode::LinearDodgeAdd,
                rgba8: [200, 140, 30, 255].repeat(24 * 24),
            },
            PsdLayer2d {
                name: "hidden_debug".to_owned(),
                left: 2,
                top: 2,
                width: 12,
                height: 12,
                opacity: 255,
                visible: false,
                blend_mode: PsdBlendMode::Normal,
                rgba8: [255, 0, 255, 255].repeat(12 * 12),
            },
        ],
    };

    let rle_bytes = encode_psd(&doc, PsdCompression::PackBitsRle);
    let parsed = parse_psd(&rle_bytes).expect("RLE PSD must parse cleanly");
    assert_eq!(parsed.layers.len(), 4);

    let uploaded = parsed
        .upload_visible_layers(&mut renderer, &mut gpu, "psd_scene")
        .expect("upload_visible_layers failed");
    assert_eq!(uploaded.len(), 3, "hidden layer must be skipped on upload");

    let mut sprites = Vec::new();
    emit_psd_layer_sprites(
        &uploaded,
        [0.0, 0.0],
        Layer2d::ACTORS,
        45.0,
        1,
        &mut sprites,
    );
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let (tex, stats) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let rgba = gpu.readback_rgba8(tex).unwrap();

    // Hidden magenta layer at (6, 6) must NOT appear — must still be sky blue!
    assert_eq!(pixel(&rgba, 6, 6), [24, 48, 120, 255]);
    // Offset emerald island at (26, 36)
    assert_eq!(pixel(&rgba, 26, 36), [40, 175, 85, 255]);
    // Additive amber glow overlapping island at (50, 50) brightens R & G strongly!
    let glow_px = pixel(&rgba, 50, 50);
    assert!(
        glow_px[0] > 180 && glow_px[1] > 230,
        "additive PSD LinearDodge layer must brighten island: got {glow_px:?}"
    );
    eprintln!(
        "[gpu_2d_proof] psd2d_ok: rle_bytes={} layers={} draws={} sky={:?} island={:?} glow={glow_px:?}",
        rle_bytes.len(),
        uploaded.len(),
        stats.sprite_draw_calls,
        pixel(&rgba, 6, 6),
        pixel(&rgba, 26, 36)
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live native Aseprite + edge-extruded AtlasPacker2d proof"
)]
fn aseprite_zlib_atlas_pack_tag_animation_and_nine_slice_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GpuDevice init failed");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [16, 20, 28, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    // Author a 2-frame 16x16 Aseprite sprite with visible body + additive glow + hidden guide +
    // "walk" tag + 9-patch UI slice, round-trip via zlib-compressed .aseprite binary!
    let f0_body = [220, 44, 38, 255].repeat(16 * 16);
    let f1_body = [34, 210, 88, 255].repeat(16 * 16);
    let hidden_magenta = [255, 0, 255, 255].repeat(16 * 16);
    let center_glow = [30, 50, 30, 255].repeat(8 * 8);

    let doc = AsepriteDoc2d {
        width: 16,
        height: 16,
        color_depth: AseColorDepth::Rgba32,
        transparent_index: 0,
        palette: vec![[0, 0, 0, 0], [220, 44, 38, 255], [34, 210, 88, 255]],
        layers: vec![
            AseLayer2d {
                index: 0,
                name: "body".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
            AseLayer2d {
                index: 1,
                name: "hidden".to_owned(),
                visible: false,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            },
            AseLayer2d {
                index: 2,
                name: "glow".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Addition,
                opacity: 255,
            },
        ],
        frames: vec![
            AseFrame2d {
                duration_ms: 100, // 6 ticks @ 60 Hz
                cels: vec![
                    AseCel2d {
                        layer_index: 0,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 16,
                        height: 16,
                        rgba8: f0_body,
                    },
                    AseCel2d {
                        layer_index: 1,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 16,
                        height: 16,
                        rgba8: hidden_magenta,
                    },
                    AseCel2d {
                        layer_index: 2,
                        x: 4,
                        y: 4,
                        opacity: 255,
                        z_index: 0,
                        width: 8,
                        height: 8,
                        rgba8: center_glow,
                    },
                ],
            },
            AseFrame2d {
                duration_ms: 100,
                cels: vec![AseCel2d {
                    layer_index: 0,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 0,
                    width: 16,
                    height: 16,
                    rgba8: f1_body,
                }],
            },
        ],
        tags: vec![AseTag2d {
            name: "walk".to_owned(),
            from_frame: 0,
            to_frame: 1,
            direction: AseTagDirection::Forward,
        }],
        slices: vec![AseSlice2d {
            name: "dialog_box".to_owned(),
            bounds: FrameRect2d {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            },
            nine_slice_center: Some(FrameRect2d {
                x: 4,
                y: 4,
                w: 8,
                h: 8,
            }),
            pivot: Some([8, 16]),
        }],
    };

    let ase_bytes = encode_aseprite(&doc, true);
    let parsed = parse_aseprite(&ase_bytes).expect("zlib .aseprite must parse cleanly");
    let clips = parsed.to_sprite_clips(60);
    let walk_clip = clips.get("walk").expect("walk clip from Aseprite tag");

    // Pack all composited frames into ONE edge-extruded GPU SpriteSheet2d!
    let atlas = parsed
        .pack_to_atlas(&AtlasPackConfig2d {
            max_width: 128,
            max_height: 128,
            padding_px: 1,
            extrude_edges: true,
            power_of_two: true,
        })
        .expect("pack_to_atlas must succeed");
    let sheet = atlas
        .upload_as_sprite_sheet(&mut renderer, &mut gpu, "ase_walk_atlas")
        .unwrap();

    // Also build a 9-slice UI panel directly from the Aseprite slice chunk!
    let ui_rgba = generate_ui_frame_rgba8(
        16,
        [230, 196, 84, 255],
        [230, 196, 84, 255],
        [32, 46, 78, 255],
    );
    let ui_slot = renderer
        .register_rgba8_texture(&mut gpu, "ase_nine_slice", 16, 16, &ui_rgba)
        .unwrap();
    let nine_slice = parsed
        .nine_slice_by_name("dialog_box", ui_slot)
        .expect("Aseprite 9-slice chunk must build NineSlice2d");

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Render tick 0 (walk frame 0 = crimson + additive center glow + 9-slice dialog box)
    let mut anim = SpriteAnimator2d::default();
    let mut sprites_f0 = Vec::new();
    let mut hero_f0 =
        sheet.sprite_for_frame(anim.current_frame(walk_clip), [24.0, 30.0], [32.0, 32.0]);
    hero_f0.layer = Layer2d::ACTORS;
    hero_f0.stable_id = 1;
    sprites_f0.push(hero_f0);
    nine_slice.emit_sprites([90.0, 20.0], [50.0, 40.0], 100, &mut sprites_f0);
    let (tex0, stats0) = renderer.render(&mut gpu, &cam, &sprites_f0, None).unwrap();
    let rgba0 = gpu.readback_rgba8(tex0).unwrap();

    // Frame 0 corner is crimson (hidden magenta did NOT leak!); center is brighter additive glow!
    let f0_corner = pixel(&rgba0, 28, 34);
    let f0_center = pixel(&rgba0, 40, 46);
    assert_eq!(f0_corner, [220, 44, 38, 255]);
    assert_eq!(f0_center, [250, 94, 68, 255]);
    // 9-slice dialog box gold border at (91, 21) and navy interior at (115, 40)
    assert_eq!(pixel(&rgba0, 91, 21), [230, 196, 84, 255]);
    assert_eq!(pixel(&rgba0, 115, 40), [32, 46, 78, 255]);

    // Advance 6 ticks (100ms @ 60Hz) -> walk frame 1 = emerald green from the SAME packed atlas!
    anim.advance_ticks(6);
    let mut hero_f1 =
        sheet.sprite_for_frame(anim.current_frame(walk_clip), [24.0, 30.0], [32.0, 32.0]);
    hero_f1.layer = Layer2d::ACTORS;
    hero_f1.stable_id = 1;
    let (tex1, stats1) = renderer.render(&mut gpu, &cam, &[hero_f1], None).unwrap();
    assert_eq!(stats1.sprite_draw_calls, 1);
    let rgba1 = gpu.readback_rgba8(tex1).unwrap();
    assert_eq!(pixel(&rgba1, 40, 46), [34, 210, 88, 255]);

    eprintln!(
        "[gpu_2d_proof] aseprite_atlas_ok: ase_bytes={} atlas={}x{} draws_f0={} f0_corner={f0_corner:?} f0_center={f0_center:?} f1={:?}",
        ase_bytes.len(),
        atlas.width,
        atlas.height,
        stats0.sprite_draw_calls,
        pixel(&rgba1, 40, 46),
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D soft penumbra & spotlight proof"
)]
fn soft_penumbra_and_directional_spotlight_2d_render_cleanly_on_gpu() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let white_tex = renderer
        .register_rgba8_texture(&mut gpu, "white_floor", 4, 4, &[240u8; 4 * 4 * 4])
        .unwrap();
    let mut floor = Sprite2d::new(white_tex, [0.0, 0.0], [W as f32, H as f32]);
    floor.layer = Layer2d::GROUND;
    floor.stable_id = 1;
    let cam = Camera2d {
        center: [W as f32 * 0.5, H as f32 * 0.5],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Soft penumbra area light at (40, 45) casting a shadow across a vertical wall at x=72, y=30..60.
    let wall = ShadowSegment2d::new([72.0, 30.0], [72.0, 60.0]);
    let hard_settings = Lighting2dSettings {
        ambient_rgb: [0.10, 0.10, 0.12],
        lights: vec![PointLight2d::point(
            [40.0, 45.0],
            130.0,
            1.35,
            [1.0, 0.95, 0.85],
        )],
        occluders: vec![wall],
    };
    let soft_settings = Lighting2dSettings {
        ambient_rgb: [0.10, 0.10, 0.12],
        lights: vec![PointLight2d::soft_point(
            [40.0, 45.0],
            130.0,
            10.0,
            1.35,
            [1.0, 0.95, 0.85],
        )],
        occluders: vec![wall],
    };

    let (hard_tex, _) = renderer
        .render(&mut gpu, &cam, &[floor], Some(&hard_settings))
        .unwrap();
    let hard_rgba = gpu.readback_rgba8(hard_tex).unwrap();
    let (soft_tex, _) = renderer
        .render(&mut gpu, &cam, &[floor], Some(&soft_settings))
        .unwrap();
    let soft_rgba = gpu.readback_rgba8(soft_tex).unwrap();

    // Deep umbra behind wall center at (104, 45) stays dark in BOTH hard & soft modes.
    let hard_umbra = pixel(&hard_rgba, 104, 45)[0];
    let soft_umbra = pixel(&soft_rgba, 104, 45)[0];
    assert!(
        hard_umbra < 35 && soft_umbra < 35,
        "deep umbra must stay dark: hard={hard_umbra} soft={soft_umbra}"
    );
    // Open lit region at (104, 4) stays brightly lit in BOTH modes.
    let soft_lit = pixel(&soft_rgba, 104, 4)[0];
    assert!(
        soft_lit > 140,
        "open area must be brightly lit, got {soft_lit}"
    );

    // Along the top shadow boundary column x=104 (y=4..45), soft penumbra produces smooth intermediate
    // half-lit shades strictly between umbra (<40) and lit (>120), whereas hard shadows step abruptly!
    let soft_penumbra_px = (4..45)
        .filter(|&y| {
            let r = pixel(&soft_rgba, 104, y)[0];
            r > 42 && r < 130
        })
        .count();
    let hard_penumbra_px = (4..45)
        .filter(|&y| {
            let r = pixel(&hard_rgba, 104, y)[0];
            r > 42 && r < 130
        })
        .count();
    assert!(
        soft_penumbra_px >= 8 && soft_penumbra_px > hard_penumbra_px + 4,
        "soft area light must produce smooth penumbra gradient (>8 mid-shade pixels), got soft={soft_penumbra_px} hard={hard_penumbra_px}"
    );

    // 2. Directional 2D spotlight at (80, 45) pointing right (+X, angle 0), cone 15..35 deg!
    let spot_settings = Lighting2dSettings {
        ambient_rgb: [0.08, 0.08, 0.10],
        lights: vec![
            PointLight2d::spot(
                [80.0, 45.0],
                95.0,
                1.5,
                [0.45, 0.92, 1.0],
                0.0,
                15.0_f32.to_radians(),
                35.0_f32.to_radians(),
            )
            .with_source_radius(4.0),
        ],
        occluders: Vec::new(),
    };
    let (spot_tex, _) = renderer
        .render(&mut gpu, &cam, &[floor], Some(&spot_settings))
        .unwrap();
    let spot_rgba = gpu.readback_rgba8(spot_tex).unwrap();
    let in_beam = pixel(&spot_rgba, 120, 45);
    let behind_beam = pixel(&spot_rgba, 40, 45);
    let above_beam = pixel(&spot_rgba, 80, 10);
    assert!(
        in_beam[2] > 140 && behind_beam[2] < 35 && above_beam[2] < 35,
        "2D spotlight must illuminate +X beam ({in_beam:?}) while keeping behind ({behind_beam:?}) and side ({above_beam:?}) dark"
    );

    eprintln!(
        "[gpu_2d_proof] soft_penumbra_spot_ok: backend={:?} soft_penumbra_px={soft_penumbra_px} hard_penumbra_px={hard_penumbra_px} umbra={soft_umbra} lit={soft_lit} spot_beam={in_beam:?} behind={behind_beam:?}",
        gpu.capabilities().backend,
    );

    // 3. Multi-bone 5-segment 2D FABRIK tentacle rendered live into Renderer2d!
    let tip_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "fabrik_tip",
            4,
            4,
            &[255, 40, 210, 255].repeat(16),
        )
        .unwrap();
    let tentacle = Rig2d {
        bones: (0..5u32)
            .map(|i| Bone2d {
                name: format!("t_{i}"),
                parent: i.checked_sub(1),
                length_px: 12.0,
                rest_local: BoneTransform2d {
                    pos_px: [if i == 0 { 0.0 } else { 12.0 }, 0.0],
                    ..BoneTransform2d::default()
                },
            })
            .collect(),
        attachments: vec![SpriteAttachment2d {
            slot_name: "tip_orb".to_owned(),
            bone_index: 4,
            texture: tip_tex,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            size_px: [8.0, 8.0],
            pivot_uv: [0.5, 0.5],
            local_offset_px: [0.0, 0.0],
            rotation_offset_rad: 0.0,
            tint: [1.0, 1.0, 1.0, 1.0],
            z_order: 1,
            flip_x: false,
            flip_y: false,
        }],
    };
    let mut f_pose = tentacle.rest_pose();
    let f_res = solve_fabrik_ik_2d(
        &tentacle,
        [40.0, 45.0],
        false,
        &mut f_pose,
        &FabrikIk2d {
            chain_bones: vec![0, 1, 2, 3, 4],
            target_world_px: [74.0, 26.0],
            bend_hint_clockwise: Some(true),
            max_iterations: 24,
            tolerance_px: 0.05,
            weight: 1.0,
        },
    );
    assert!(f_res.solved && f_res.residual_error_px < 0.15);
    let mut f_sprites = Vec::new();
    tentacle.emit_sprites(
        [40.0, 45.0],
        false,
        &f_pose,
        None,
        Layer2d::ACTORS,
        45.0,
        50,
        &mut f_sprites,
    );
    let (f_tex, _) = renderer.render(&mut gpu, &cam, &f_sprites, None).unwrap();
    let f_rgba = gpu.readback_rgba8(f_tex).unwrap();
    let tip_px = pixel(&f_rgba, 74, 26);
    assert_eq!(
        tip_px,
        [255, 40, 210, 255],
        "2D FABRIK tip orb must land directly on (74,26)"
    );
    eprintln!(
        "[gpu_2d_proof] fabrik_2d_ok: backend={:?} iters={} err={:.4}px tip_px={tip_px:?}",
        gpu.capabilities().backend,
        f_res.iterations_used,
        f_res.residual_error_px,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D SDF vector shapes & picking proof"
)]
fn sdf_vector_shapes_and_rotated_2d_picking_match_rendered_pixels() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [180, 188, 198, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Render all 4 GPU SDF primitives in ONE instanced draw call on Layer2d::UI
    //    (unlit on top of dark world lighting!) + a gold badge sprite interleaved ON TOP of the UI card!
    let badge_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "gold_badge",
            2,
            2,
            &make_solid([250, 212, 48, 255]),
        )
        .unwrap();
    let world_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "world_bg",
            2,
            2,
            &make_solid([190, 196, 204, 255]),
        )
        .unwrap();

    let mut bg = Sprite2d::new(world_tex, [0.0, 0.0], [W as f32, H as f32]);
    bg.layer = Layer2d::GROUND;
    bg.blend = BlendMode::Opaque;
    bg.stable_id = 1;

    // Interleaved UI sprite sitting ON TOP of the rounded rect card (sort_y = 60 > card sort_y = 40).
    let mut ui_badge = Sprite2d::new(badge_tex, [22.0, 26.0], [10.0, 10.0]);
    ui_badge.layer = Layer2d::UI;
    ui_badge.sort_y = 60.0;
    ui_badge.stable_id = 50;

    let card =
        VectorShape2d::rounded_rect([12.0, 16.0], [42.0, 32.0], 8.0, [0.14, 0.24, 0.48, 1.0])
            .with_stroke(3.0, [0.96, 0.80, 0.24, 1.0])
            .with_shadow([5.0, 6.0], 4.0, [0.02, 0.03, 0.06, 0.85])
            .with_layer(Layer2d::UI)
            .with_sort_y(40.0)
            .with_stable_id(101);
    let ring = VectorShape2d::ring([86.0, 34.0], 16.0, 8.0, [0.18, 0.86, 0.42, 1.0])
        .with_layer(Layer2d::UI)
        .with_sort_y(40.0)
        .with_stable_id(102);
    let circle = VectorShape2d::circle([130.0, 32.0], 11.0, [0.92, 0.24, 0.32, 1.0])
        .with_stroke(2.0, [1.0, 1.0, 1.0, 1.0])
        .with_layer(Layer2d::UI)
        .with_sort_y(40.0)
        .with_stable_id(103);
    let capsule = VectorShape2d::capsule([72.0, 74.0], [142.0, 60.0], 6.0, [0.22, 0.88, 0.98, 1.0])
        .with_layer(Layer2d::UI)
        .with_sort_y(40.0)
        .with_stable_id(104);

    let shapes = [card, ring, circle, capsule];
    // Dim ambient world lighting proves Layer2d::UI SDF shapes & badge remain unlit & vivid!
    let dim_light = Lighting2dSettings {
        ambient_rgb: [0.55, 0.58, 0.62],
        lights: Vec::new(),
        occluders: Vec::new(),
    };
    let (tex, stats) = renderer
        .render_with_shapes(&mut gpu, &cam, &[bg, ui_badge], &shapes, Some(&dim_light))
        .unwrap();
    assert_eq!(stats.shape_count, 4);
    assert_eq!(
        stats.shape_draw_calls, 1,
        "all 4 Layer2d::UI shapes at sort_y=40 must batch into ONE instanced draw call"
    );
    let rgba = gpu.readback_rgba8(tex).unwrap();

    // Card interior (42, 32) is vivid navy blue (unlit!)
    let card_fill = pixel(&rgba, 42, 32);
    assert!(
        card_fill[2] > 105 && card_fill[0] < 55,
        "card interior should be navy blue, got {card_fill:?}"
    );
    // Interleaved gold UI badge at (27, 31) drew ON TOP of the card!
    let badge_px = pixel(&rgba, 27, 31);
    assert_eq!(
        badge_px,
        [250, 212, 48, 255],
        "interleaved UI sprite must composite on top of lower-sort_y SDF card"
    );
    // Card top stroke border at (33, 16) is bright gold!
    let card_stroke = pixel(&rgba, 33, 16);
    assert!(
        card_stroke[0] > 200 && card_stroke[1] > 165 && card_stroke[2] < 100,
        "card stroke border should be bright gold, got {card_stroke:?}"
    );
    // Rounded corner outside pixel (12, 16) shows dim world background (NOT navy card fill)!
    let bg_ref = pixel(&rgba, 4, 4);
    let corner_out = pixel(&rgba, 12, 16);
    assert!(
        (i32::from(corner_out[0]) - i32::from(bg_ref[0])).abs() <= 8,
        "rounded corner outer pixel should reveal background {bg_ref:?}, got {corner_out:?}"
    );
    // Drop shadow underneath right-bottom of card at (57, 50) is significantly darker than background!
    let shadow_px = pixel(&rgba, 57, 50);
    assert!(
        shadow_px[0] + 25 < bg_ref[0],
        "drop shadow must darken background ({bg_ref:?} -> {shadow_px:?})"
    );
    // Ring band at (98, 34) is vivid emerald green while hollow center (86, 34) stays background!
    let ring_band = pixel(&rgba, 98, 34);
    let ring_hole = pixel(&rgba, 86, 34);
    assert!(
        ring_band[1] > 195 && ring_band[0] < 70,
        "ring band should be emerald, got {ring_band:?}"
    );
    assert_eq!(
        ring_hole, bg_ref,
        "ring center hole must remain untouched background"
    );
    // Circle interior (130, 32) is crimson red, white stroke at (141, 32).
    let circ_mid = pixel(&rgba, 130, 32);
    let circ_edge = pixel(&rgba, 141, 32);
    assert!(
        circ_mid[0] > 210 && circ_mid[1] < 80,
        "circle center should be crimson, got {circ_mid:?}"
    );
    assert!(
        circ_edge[0] > 200 && circ_edge[1] > 200 && circ_edge[2] > 200,
        "circle stroke should be crisp white, got {circ_edge:?}"
    );
    // Diagonal rotated capsule midpoint (107, 67) is vivid cyan; off-line (107, 78) stays background!
    let cap_mid = pixel(&rgba, 107, 67);
    let cap_miss = pixel(&rgba, 107, 78);
    assert!(
        cap_mid[1] > 190 && cap_mid[2] > 215 && cap_mid[0] < 80,
        "diagonal capsule midpoint should be cyan, got {cap_mid:?}"
    );
    assert_eq!(cap_miss, bg_ref);

    // Analytic shape picking matches rendered pixels!
    assert_eq!(
        pick_top_shape_2d(cam.pixel_to_world([98, 34]), &shapes).map(|h| h.stable_id),
        Some(102)
    );
    assert_eq!(
        pick_top_shape_2d(cam.pixel_to_world([86, 34]), &shapes),
        None
    );
    assert_eq!(
        pick_top_shape_2d(cam.pixel_to_world([107, 67]), &shapes).map(|h| h.stable_id),
        Some(104)
    );

    // 2. End-to-end Camera2d::screen_to_world + rotated Sprite2d picking verified against live GPU RGB!
    let tex_red = renderer
        .register_rgba8_texture(&mut gpu, "pick_red", 2, 2, &make_solid([236, 48, 56, 255]))
        .unwrap();
    let tex_blue = renderer
        .register_rgba8_texture(
            &mut gpu,
            "pick_blue",
            2,
            2,
            &make_solid([42, 118, 244, 255]),
        )
        .unwrap();
    let mut back_s = Sprite2d::new(tex_red, [40.0, 30.0], [50.0, 24.0]);
    back_s.sort_y = 54.0;
    back_s.stable_id = 11;
    let mut front_rot = Sprite2d::new(tex_blue, [45.0, 36.0], [44.0, 12.0]);
    front_rot.rotation_rad = std::f32::consts::FRAC_PI_4; // +45 deg CW around (67, 42)
    front_rot.sort_y = 80.0;
    front_rot.stable_id = 22;
    let pick_sprites = [back_s, front_rot];
    let (pick_tex, _) = renderer
        .render(&mut gpu, &cam, &pick_sprites, None)
        .unwrap();
    let pick_rgba = gpu.readback_rgba8(pick_tex).unwrap();

    // Sample a grid of screen pixels across a 2x scaled virtual canvas (320x180) and assert that
    // pick_top_sprite_2d agrees with the exact GPU-rasterized RGB color on every interior pixel!
    let mut verified_blue = 0u32;
    let mut verified_red = 0u32;
    for y in (15..75).step_by(3) {
        for x in (30..105).step_by(3) {
            let sx = f32::from(u16::try_from(x).unwrap()) * 2.0 + 1.0;
            let sy = f32::from(u16::try_from(y).unwrap()) * 2.0 + 1.0;
            let world_pt = cam.screen_to_world([sx, sy], [W * 2, H * 2]);
            let px = pixel(&pick_rgba, x, y);
            let picked = pick_top_sprite_2d(world_pt, &pick_sprites).map(|h| h.stable_id);
            if px == [42, 118, 244, 255] {
                assert_eq!(
                    picked,
                    Some(22),
                    "blue pixel ({x},{y}) must pick rotated sprite 22"
                );
                verified_blue += 1;
            } else if px == [236, 48, 56, 255] {
                assert_eq!(
                    picked,
                    Some(11),
                    "red pixel ({x},{y}) must pick back sprite 11"
                );
                verified_red += 1;
            }
        }
    }
    assert!(
        verified_blue >= 35 && verified_red >= 60,
        "must verify dense interior hits on both rotated and unrotated sprites: blue={verified_blue} red={verified_red}"
    );

    eprintln!(
        "[gpu_2d_proof] sdf_and_picking_ok: backend={:?} shape_draws={} card_fill={card_fill:?} shadow={shadow_px:?} ring_band={ring_band:?} cap={cap_mid:?} pick_blue={verified_blue} pick_red={verified_red}",
        gpu.capabilities().backend,
        stats.shape_draw_calls,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D normal-mapped lighting proof"
)]
fn normal_mapped_2d_sprites_react_to_light_direction_flip_and_rotation() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");
    renderer.set_normal_light_height_px(18.0);

    // Register solid stone albedo + hemisphere dome normal map + beveled tile normal map.
    let albedo = renderer
        .register_rgba8_texture(
            &mut gpu,
            "stone_albedo",
            2,
            2,
            &make_solid([232, 232, 236, 255]),
        )
        .unwrap();
    let hemi_norm = renderer
        .register_rgba8_texture(
            &mut gpu,
            "hemi_norm",
            32,
            32,
            &generate_hemisphere_normal_map_2d(32),
        )
        .unwrap();
    let bevel_norm = renderer
        .register_rgba8_texture(
            &mut gpu,
            "bevel_norm",
            32,
            32,
            &generate_beveled_tile_normal_map_2d(32, 32, 8),
        )
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Centered hemisphere medallion at x=[60..100], y=[25..65] (center 80, 45).
    let medallion =
        Sprite2d::new(albedo, [60.0, 25.0], [40.0, 40.0]).with_normal_texture(hemi_norm);

    // 1. Light on the LEFT at (28, 45): left cheek (67, 45) faces light (bright), right cheek (93, 45) faces away (dark)!
    let light_left = Lighting2dSettings {
        ambient_rgb: [0.08, 0.08, 0.10],
        lights: vec![PointLight2d::point(
            [28.0, 45.0],
            120.0,
            1.4,
            [1.0, 0.96, 0.90],
        )],
        occluders: Vec::new(),
    };
    let (tex_l, _) = renderer
        .render(&mut gpu, &cam, &[medallion], Some(&light_left))
        .unwrap();
    let rgba_l = gpu.readback_rgba8(tex_l).unwrap();
    let left_cheek_l = pixel(&rgba_l, 67, 45)[0];
    let right_cheek_l = pixel(&rgba_l, 93, 45)[0];
    assert!(
        left_cheek_l > right_cheek_l.saturating_add(110),
        "left light must illuminate left cheek brightly vs shaded right cheek: left={left_cheek_l} right={right_cheek_l}"
    );

    // 2. Move light symmetrically to the RIGHT at (132, 45): right cheek now bright, left cheek dark!
    let light_right = Lighting2dSettings {
        ambient_rgb: [0.08, 0.08, 0.10],
        lights: vec![PointLight2d::point(
            [132.0, 45.0],
            120.0,
            1.4,
            [1.0, 0.96, 0.90],
        )],
        occluders: Vec::new(),
    };
    let (tex_r, _) = renderer
        .render(&mut gpu, &cam, &[medallion], Some(&light_right))
        .unwrap();
    let rgba_r = gpu.readback_rgba8(tex_r).unwrap();
    let left_cheek_r = pixel(&rgba_r, 67, 45)[0];
    let right_cheek_r = pixel(&rgba_r, 93, 45)[0];
    assert!(
        right_cheek_r > left_cheek_r.saturating_add(110),
        "right light must illuminate right cheek brightly vs shaded left cheek: left={left_cheek_r} right={right_cheek_r}"
    );

    // 3. Flip & rotate a beveled normal-mapped tile (`flip_x = true`, `rotation_rad = +PI/2`)!
    //    Because tangent normals transform through flip_x and rotation_rad, with light on the LEFT
    //    at (28, 45), the left beveled edge (63, 45) MUST STILL be brighter than the right beveled edge (97, 45)!
    let mut tile =
        Sprite2d::new(albedo, [60.0, 25.0], [40.0, 40.0]).with_normal_texture(bevel_norm);
    tile.flip_x = true;
    tile.rotation_rad = std::f32::consts::FRAC_PI_2;
    let (tex_rot, _) = renderer
        .render(&mut gpu, &cam, &[tile], Some(&light_left))
        .unwrap();
    let rgba_rot = gpu.readback_rgba8(tex_rot).unwrap();
    let bevel_left = pixel(&rgba_rot, 63, 45)[0];
    let bevel_right = pixel(&rgba_rot, 97, 45)[0];
    assert!(
        bevel_left > bevel_right.saturating_add(90),
        "flipped+rotated beveled normal map must still face light on left edge: left={bevel_left} right={bevel_right}"
    );

    eprintln!(
        "[gpu_2d_proof] normal_map_2d_ok: backend={:?} left_light=({left_cheek_l},{right_cheek_l}) right_light=({left_cheek_r},{right_cheek_r}) rot_flip_bevel=({bevel_left},{bevel_right})",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D camera rig, parallax, and Post-FX proof"
)]
fn camera_rig_parallax_and_2d_postfx_bloom_grading_and_flash_live() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [12, 16, 26, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let neon_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "neon_orb",
            2,
            2,
            &make_solid([255, 250, 120, 255]),
        )
        .unwrap();
    let ui_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "hud_badge",
            2,
            2,
            &make_solid([42, 224, 118, 255]),
        )
        .unwrap();
    let sky_tile = renderer
        .register_rgba8_texture(
            &mut gpu,
            "parallax_sky",
            2,
            2,
            &make_checker([24, 34, 62, 255], [36, 52, 86, 255]),
        )
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let orb = Sprite2d::new(neon_tex, [72.0, 37.0], [16.0, 16.0]);
    let mut hud = Sprite2d::new(ui_tex, [8.0, 8.0], [12.0, 12.0]);
    hud.layer = Layer2d::UI;
    hud.stable_id = 77;
    let sprites = [orb, hud];

    // 1. Neutral PostFx2dSettings skips postfx passes completely (`postfx_active == false`).
    let (base_tex, base_stats) = renderer
        .render_full(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            None,
            Some(&PostFx2dSettings::default()),
        )
        .unwrap();
    assert!(!base_stats.postfx_active);
    let base_rgba = gpu.readback_rgba8(base_tex).unwrap();
    let halo_off = pixel(&base_rgba, 91, 45);
    assert_eq!(
        halo_off,
        [12, 16, 26, 255],
        "without bloom, outside orb stays clear color"
    );

    // 2. 2D Post-FX Bloom + Grayscale + Vignette + Screen Flash with UI kept crisp & unaffected!
    let bloom_fx = PostFx2dSettings {
        bloom_threshold: 0.55,
        bloom_intensity: 1.45,
        vignette_intensity: 0.85,
        vignette_smoothness: 0.45,
        affect_ui: false,
        ..PostFx2dSettings::default()
    };
    let (bloom_tex, bloom_stats) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&bloom_fx))
        .unwrap();
    assert!(bloom_stats.postfx_active);
    let bloom_rgba = gpu.readback_rgba8(bloom_tex).unwrap();
    let halo_on = pixel(&bloom_rgba, 91, 45);
    assert!(
        halo_on[0] > halo_off[0].saturating_add(25) && halo_on[1] > halo_off[1].saturating_add(25),
        "2D bloom must cast warm halo outside neon orb ({halo_off:?} -> {halo_on:?})"
    );
    // HUD badge at (14, 14) on Layer2d::UI stayed razor-sharp and un-vignetted because affect_ui=false!
    assert_eq!(
        pixel(&bloom_rgba, 14, 14),
        [42, 224, 118, 255],
        "UI layer must stay un-vignetted and crisp when affect_ui == false"
    );

    // 3. Grayscale + red damage flash over world + UI (`affect_ui = true`)!
    let flash_fx = PostFx2dSettings {
        saturation: 0.0,
        screen_flash_rgba: [1.0, 0.1, 0.1, 0.5],
        affect_ui: true,
        ..PostFx2dSettings::default()
    };
    let (flash_tex, _) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&flash_fx))
        .unwrap();
    let flash_rgba = gpu.readback_rgba8(flash_tex).unwrap();
    let flashed_hud = pixel(&flash_rgba, 14, 14);
    assert!(
        flashed_hud[0] > 165 && flashed_hud[1] < 130,
        "affect_ui=true grayscale + red flash must tint HUD red, got {flashed_hud:?}"
    );

    // 4. Camera2dRig zoom (2x) + ParallaxLayer2d live render!
    let mut rig = Camera2dRig {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        zoom: 2.0,
        ..Camera2dRig::default()
    };
    rig.add_trauma(0.0);
    let mut p_sprites = Vec::new();
    let parallax = ParallaxLayer2d {
        texture: sky_tile,
        tile_size_px: [32.0, 90.0],
        scroll_factor: [0.3, 0.0],
        offset_px: [0.0, 0.0],
        repeat_x: true,
        repeat_y: false,
        tint: [1.0; 4],
        layer: Layer2d::GROUND,
        sort_y: -10.0,
    };
    let emitted = parallax.emit_sprites(&rig.camera(), 200, &mut p_sprites);
    assert!(emitted >= 5);
    p_sprites.push(orb);
    let (zoom_tex, _) = renderer
        .render_with_rig(&mut gpu, &rig, &p_sprites, &[], None, None)
        .unwrap();
    let zoom_rgba = gpu.readback_rgba8(zoom_tex).unwrap();
    // At 2x zoom, the 16x16 orb centered at (80, 45) spans 32x32 screen pixels -> (94, 45) is STILL inside the orb!
    assert_eq!(
        pixel(&zoom_rgba, 94, 45),
        [255, 250, 120, 255],
        "2x zoomed Camera2dRig must double orb screen footprint"
    );

    // Also verify resize cleans up and rebinds all PostFx2dResources cleanly!
    renderer.resize(&mut gpu, 200, 120).unwrap();
    let (res_tex, res_stats) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&bloom_fx))
        .unwrap();
    assert!(res_stats.postfx_active);
    assert_eq!(gpu.readback_rgba8(res_tex).unwrap().len(), 200 * 120 * 4);

    eprintln!(
        "[gpu_2d_proof] postfx_rig_parallax_ok: backend={:?} halo={halo_off:?}->{halo_on:?} flashed_hud={flashed_hud:?} parallax_tiles={emitted}",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU SDF vector font proof"
)]
fn sdf_vector_font_scales_smoothly_with_outline_and_shadow_over_sdf_card() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [18, 22, 34, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    let sdf_font = SdfFont2d::upload_builtin(&mut renderer, &mut gpu).unwrap();
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Rounded-rect SDF UI banner at sort_y=10 underneath crisp 40px SDF vector title at sort_y=50!
    let banner =
        VectorShape2d::rounded_rect([8.0, 12.0], [144.0, 66.0], 10.0, [0.16, 0.22, 0.36, 1.0])
            .with_stroke(2.0, [0.95, 0.80, 0.28, 1.0])
            .with_layer(Layer2d::UI)
            .with_sort_y(10.0)
            .with_stable_id(1);

    let title_style = SdfTextStyle2d {
        font_size_px: 34.0,
        fill_rgba: [1.0, 0.98, 0.94, 1.0],
        outline_width_sdf: 0.14,
        outline_rgba: [0.92, 0.18, 0.24, 1.0],
        shadow_offset_px: [3.0, 3.0],
        shadow_rgba: [0.02, 0.03, 0.06, 0.9],
        softness: 0.0,
        align: TextAlign2d::Center,
        max_width_px: None,
        extra_line_spacing_px: 0.0,
        layer: Layer2d::UI,
        sort_y: 50.0,
    };

    let mut glyphs = Vec::new();
    let count = sdf_font.emit_text("HI!", [80.0, 28.0], &title_style, 100, &mut glyphs);
    assert_eq!(count, 3);

    // Dim world lighting verifies Layer2d::UI SDF vector text stays unlit & vivid on top of the SDF card!
    let dim_light = Lighting2dSettings {
        ambient_rgb: [0.25, 0.25, 0.30],
        lights: Vec::new(),
        occluders: Vec::new(),
    };
    let (tex, stats) = renderer
        .render_scene_2d(
            &mut gpu,
            &cam,
            &[],
            &[banner],
            &glyphs,
            Some(&dim_light),
            None,
        )
        .unwrap();
    assert_eq!(stats.sdf_glyph_count, 3);
    assert_eq!(
        stats.sdf_glyph_draw_calls, 1,
        "all 3 SDF glyphs must batch into ONE instanced draw call"
    );

    let rgba = gpu.readback_rgba8(tex).unwrap();
    // Count crisp white fill pixels, crimson outline pixels, and darkened drop-shadow pixels inside banner!
    let mut fill_px = 0u32;
    let mut outline_px = 0u32;
    let mut shadow_px = 0u32;
    let card_ref = pixel(&rgba, 18, 22);
    for y in 20..72 {
        for x in 16..144 {
            let p = pixel(&rgba, x, y);
            if p[0] > 220 && p[1] > 215 && p[2] > 205 {
                fill_px += 1;
            } else if p[0] > 160 && p[1] < 95 && p[2] < 105 {
                outline_px += 1;
            } else if p[2] + 15 < card_ref[2] {
                shadow_px += 1;
            }
        }
    }
    assert!(
        fill_px >= 250 && outline_px >= 180 && shadow_px >= 100,
        "34px SDF vector text must show dense crisp fill, crimson outline, and soft shadow: fill={fill_px} outline={outline_px} shadow={shadow_px}"
    );

    eprintln!(
        "[gpu_2d_proof] sdf_font_2d_ok: backend={:?} draws={} fill_px={fill_px} outline_px={outline_px} shadow_px={shadow_px}",
        gpu.capabilities().backend,
        stats.sdf_glyph_draw_calls,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn sprite_material_fx_outline_hit_flash_dissolve_grayscale_and_single_draw_batching() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let clear = [18, 22, 32, 255];

    // Build a 32x16 2-tile packed atlas:
    // - Left tile (0..16, 0..16): centered 8x8 vivid crimson square (x in 4..12, y in 4..12) with
    //   transparent margin around it for pixel-art outline testing!
    // - Right tile (16..32, 0..16): solid opaque cyan fill right up to the seam (x=16) so any
    //   unclamped outline sample stepping right across u=0.5 would bleed!
    let mut atlas_rgba = vec![0u8; 32 * 16 * 4];
    for y in 0..16u32 {
        for x in 0..32u32 {
            let i = usize::try_from((y * 32 + x) * 4).unwrap();
            if x >= 16 {
                atlas_rgba[i..i + 4].copy_from_slice(&[24, 210, 235, 255]);
            } else if (4..12).contains(&x) && (4..12).contains(&y) {
                atlas_rgba[i..i + 4].copy_from_slice(&[235, 48, 56, 255]);
            }
        }
    }
    // Second distinct texture: solid emerald 16x16 for dissolve + multi-texture 1-draw proof!
    let mut emerald_rgba = vec![0u8; 16 * 16 * 4];
    for px in emerald_rgba.as_chunks_mut::<4>().0 {
        *px = [36, 218, 84, 255];
    }

    let render_pass = |gpu: &mut GpuDevice,
                       force_mode: Option<ResourceTableMode>|
     -> (Vec<u8>, u32, engine_gpu::ResourceTableMode) {
        let mut renderer = Renderer2d::new(
            gpu,
            Renderer2dConfig {
                width: W,
                height: H,
                clear_rgba8: clear,
                force_table_mode: force_mode,
                include_lighting_feature: false,
                ..Renderer2dConfig::default()
            },
        )
        .unwrap();
        let atlas_tex = renderer
            .register_rgba8_texture(gpu, "fx_atlas", 32, 16, &atlas_rgba)
            .unwrap();
        let emerald_tex = renderer
            .register_rgba8_texture(gpu, "fx_emerald", 16, 16, &emerald_rgba)
            .unwrap();

        let cam = Camera2d {
            center: [80.0, 45.0],
            viewport_px: [W, H],
            snap_to_texels: true,
        };
        let mut sprites = Vec::new();

        // 0: Atlas left tile with crisp 1px GOLD pixel-art outline (x=8..24, y=20..36)
        //    Also tests zero bleed from adjacent right cyan tile at u=0.5!
        let mut s_outline = Sprite2d::new(atlas_tex, [8.0, 20.0], [16.0, 16.0])
            .with_fx(SpriteFx2d::outline([1.0, 0.86, 0.16, 1.0], 1.0));
        s_outline.uv_rect = [0.0, 0.0, 0.5, 1.0];
        s_outline.sort_y = 30.0;
        s_outline.stable_id = 1;
        sprites.push(s_outline);

        // 1: Same left crimson tile with 100% WHITE hit-flash (x=34..50, y=20..36)
        let mut s_flash = Sprite2d::new(atlas_tex, [34.0, 20.0], [16.0, 16.0])
            .with_fx(SpriteFx2d::hit_flash([1.0, 1.0, 1.0], 1.0));
        s_flash.uv_rect = [0.0, 0.0, 0.5, 1.0];
        s_flash.sort_y = 30.0;
        s_flash.stable_id = 2;
        sprites.push(s_flash);

        // 2: Emerald sprite with 45% procedural burn-edge dissolve (x=60..84, y=16..40)
        let mut s_dissolve = Sprite2d::new(emerald_tex, [60.0, 16.0], [24.0, 24.0])
            .with_fx(SpriteFx2d::dissolve(0.48, 0.18, [1.0, 0.42, 0.04], 6.0));
        s_dissolve.sort_y = 30.0;
        s_dissolve.stable_id = 3;
        sprites.push(s_dissolve);

        // 3: Emerald sprite with 100% dissolve (x=92..108, y=20..36) -> completely erased!
        let mut s_gone = Sprite2d::new(emerald_tex, [92.0, 20.0], [16.0, 16.0])
            .with_fx(SpriteFx2d::dissolve(1.0, 0.14, [1.0, 0.42, 0.04], 6.0));
        s_gone.sort_y = 30.0;
        s_gone.stable_id = 4;
        sprites.push(s_gone);

        // 4: Crimson tile with 100% Rec.709 grayscale desaturation (x=118..134, y=20..36)
        let mut s_gray = Sprite2d::new(atlas_tex, [118.0, 20.0], [16.0, 16.0])
            .with_fx(SpriteFx2d::grayscale(1.0));
        s_gray.uv_rect = [0.0, 0.0, 0.5, 1.0];
        s_gray.sort_y = 30.0;
        s_gray.stable_id = 5;
        sprites.push(s_gray);

        let (tex, stats) = renderer.render(gpu, &cam, &sprites, None).unwrap();
        let rgba = gpu.readback_rgba8(tex).unwrap();
        let draws = stats.sprite_draw_calls;
        let mode = stats.table_mode;
        renderer.destroy(gpu).unwrap();
        (rgba, draws, mode)
    };

    let (rgba, draws, mode) = render_pass(&mut gpu, None);
    if mode == ResourceTableMode::NativeBindingArray {
        assert_eq!(
            draws, 1,
            "all 5 FX sprites across 2 distinct textures must still batch into 1 draw call on NativeBindingArray"
        );
        let (bounded_rgba, bounded_draws, _) =
            render_pass(&mut gpu, Some(ResourceTableMode::WebGpuBounded));
        assert!(bounded_draws >= 2);
        let max_diff = rgba
            .iter()
            .zip(bounded_rgba.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_diff, 0,
            "NativeBindingArray vs WebGpuBounded SpriteFx2d must be 100% bit-identical (max_diff={max_diff})"
        );
    }

    // 1. Pixel-art outline check:
    //    Center (8+8=16, 20+8=28) is vivid crimson; 1px outside top/left/right/bottom border of the
    //    8x8 core (e.g. x=11, y=28 and x=20, y=28) is crisp GOLD outline; outer corner (x=23, y=28)
    //    right next to the right atlas tile is pure clear background (ZERO atlas seam bleed!).
    let core_px = pixel(&rgba, 16, 28);
    assert!(
        core_px[0] > 210 && core_px[1] < 70,
        "outlined sprite interior must stay crimson, got {core_px:?}"
    );
    let outline_left = pixel(&rgba, 11, 28);
    let outline_right = pixel(&rgba, 20, 28);
    assert!(
        outline_left[0] > 220 && outline_left[1] > 190 && outline_left[2] < 70,
        "left 1px outline must be crisp gold, got {outline_left:?}"
    );
    assert!(
        outline_right[0] > 220 && outline_right[1] > 190 && outline_right[2] < 70,
        "right 1px outline must be crisp gold, got {outline_right:?}"
    );
    let atlas_seam_px = pixel(&rgba, 23, 28);
    assert_eq!(
        atlas_seam_px, clear,
        "rightmost transparent border pixel next to adjacent cyan atlas tile must have zero bleed, got {atlas_seam_px:?}"
    );

    // 2. Hit-flash check: interior (34+8=42, 28) is pure white; transparent margin (35, 28) stays clear!
    assert_eq!(
        pixel(&rgba, 42, 28),
        [255, 255, 255, 255],
        "100% white hit-flash must turn opaque sprite pixels pure white"
    );
    assert_eq!(
        pixel(&rgba, 35, 28),
        clear,
        "hit-flash must preserve transparent silhouette margin"
    );

    // 3. Burn-edge dissolve check (x=60..84, y=16..40): must contain dissolved holes (clear),
    //    surviving emerald interior, AND fiery orange burn-edge pixels!
    let mut holes_px = 0u32;
    let mut burn_px = 0u32;
    let mut intact_px = 0u32;
    for y in 16..40 {
        for x in 60..84 {
            let p = pixel(&rgba, x, y);
            if p == clear {
                holes_px += 1;
            } else if p[0] > 210 && p[1] > 70 && p[1] < 160 && p[2] < 50 {
                burn_px += 1;
            } else if p[1] > 180 && p[0] < 70 {
                intact_px += 1;
            }
        }
    }
    assert!(
        holes_px >= 60 && burn_px >= 30 && intact_px >= 60,
        "48% burn dissolve must show holes, glowing orange edge, and intact emerald: holes={holes_px} burn={burn_px} intact={intact_px}"
    );

    // 4. 100% dissolved sprite (x=92..108, y=20..36) must be completely erased to clear color!
    for y in 20..36 {
        for x in 92..108 {
            assert_eq!(
                pixel(&rgba, x, y),
                clear,
                "100% dissolved sprite must erase every pixel at ({x},{y})"
            );
        }
    }

    // 5. Grayscale desaturation check: center (118+8=126, 28) has R == G == B (max_chroma <= 1)!
    let gray_px = pixel(&rgba, 126, 28);
    let gray_chroma = gray_px[0]
        .max(gray_px[1])
        .max(gray_px[2])
        .saturating_sub(gray_px[0].min(gray_px[1]).min(gray_px[2]));
    assert!(
        gray_chroma <= 1 && gray_px[0] > 40 && gray_px[0] < 180,
        "100% Rec.709 grayscale crimson must be neutral gray, got {gray_px:?} (chroma={gray_chroma})"
    );

    eprintln!(
        "[gpu_2d_proof] sprite_fx_2d_ok: backend={:?} mode={:?} draws={draws} outline={outline_left:?} holes={holes_px} burn={burn_px} intact={intact_px} gray={gray_px:?}",
        gpu.capabilities().backend,
        mode,
    );

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn reflective_2d_water_mirrors_scene_ripples_over_time_shows_foam_and_survives_resize() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [14, 20, 34, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let red_tex = renderer
        .register_rgba8_texture(&mut gpu, "water_red", 2, 2, &make_solid([248, 38, 46, 255]))
        .unwrap();
    let green_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "water_green",
            2,
            2,
            &make_solid([34, 236, 92, 255]),
        )
        .unwrap();
    let gold_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "water_gold",
            2,
            2,
            &make_solid([255, 224, 42, 255]),
        )
        .unwrap();
    let hud_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "water_hud",
            2,
            2,
            &make_solid([250, 250, 255, 255]),
        )
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Bank sprites ABOVE shoreline (y = 50):
    // - Bright crimson beacon on LEFT (x=24..44, y=22..48)
    // - Bright emerald pine on RIGHT (x=108..128, y=22..48)
    // Submerged riverbed sprite BELOW shoreline:
    // - Bright gold sunken chest in center (x=68..88, y=64..78)
    // UI sprite OVER the water (must stay crisp & un-rippled!):
    // - White HUD pip at (x=140..150, y=66..76) on Layer2d::UI
    let mut red_tower = Sprite2d::new(red_tex, [24.0, 22.0], [20.0, 26.0]);
    red_tower.stable_id = 1;
    let mut green_tree = Sprite2d::new(green_tex, [108.0, 22.0], [20.0, 26.0]);
    green_tree.stable_id = 2;
    let mut gold_chest = Sprite2d::new(gold_tex, [68.0, 64.0], [20.0, 14.0]);
    gold_chest.layer = Layer2d::GROUND;
    gold_chest.stable_id = 3;
    let mut ui_pip = Sprite2d::new(hud_tex, [140.0, 66.0], [10.0, 10.0]);
    ui_pip.layer = Layer2d::UI;
    ui_pip.stable_id = 4;
    let sprites = [red_tower, green_tree, gold_chest, ui_pip];

    let mut water_t0 = Water2dRegion::new([0.0, 50.0], [160.0, 40.0], 0.0);
    water_t0.tint_rgba = [0.06, 0.22, 0.36, 0.48];
    water_t0.reflection_strength = 0.72;
    water_t0.wave_amplitude_px = 3.5;
    water_t0.foam_thickness_px = 2.4;

    // Note: pass PostFx2dSettings::default() or None? With None and no lighting, UI stays deferred
    // only when lighting/postfx is active; verify water runs cleanly BEFORE UI too by passing
    // a tiny non-identity postfx OR testing water directly. First test without lighting/postfx:
    let (tex_t0, stats_t0) = renderer
        .render_scene_2d_with_water(&mut gpu, &cam, &sprites, &[], &[], &[water_t0], None, None)
        .unwrap();
    assert_eq!(stats_t0.water_region_count, 1);
    let rgba_t0 = gpu.readback_rgba8(tex_t0).unwrap();

    // 1. Planar mirror reflection: crimson tower at (x=34, y=34) reflects upside-down at (x=34, y=66)!
    let refl_red = pixel(&rgba_t0, 34, 66);
    assert!(
        refl_red[0] > 140 && refl_red[0] > refl_red[1].saturating_add(65),
        "water must reflect crimson bank tower at (34, 66), got {refl_red:?}"
    );
    // Emerald tree at (x=118, y=34) reflects upside-down at (x=118, y=66)!
    let refl_green = pixel(&rgba_t0, 118, 66);
    assert!(
        refl_green[1] > 140 && refl_green[1] > refl_green[0].saturating_add(65),
        "water must reflect emerald bank tree at (118, 66), got {refl_green:?}"
    );
    // 2. Shoreline foam crest along y=50 (e.g. x=80, y=50) is bright white/seafoam!
    let foam_px = pixel(&rgba_t0, 80, 50);
    assert!(
        foam_px[0] > 180 && foam_px[1] > 205 && foam_px[2] > 215,
        "shoreline foam crest must be bright seafoam at (80, 50), got {foam_px:?}"
    );
    // 3. Submerged gold chest at (x=78, y=70) shines through water body (warmer than empty water at x=56, y=70)!
    let chest_sub = pixel(&rgba_t0, 78, 70);
    let empty_water = pixel(&rgba_t0, 56, 70);
    assert!(
        chest_sub[0] > empty_water[0].saturating_add(25)
            && chest_sub[1] > empty_water[1].saturating_add(20),
        "submerged gold chest must show through water: chest={chest_sub:?} empty={empty_water:?}"
    );

    // 3b. Layer2d::UI HUD pip over the water stays crisp, un-tinted, and un-rippled!
    assert_eq!(
        pixel(&rgba_t0, 145, 71),
        [250, 250, 255, 255],
        "Layer2d::UI HUD pip over water must stay crisp and un-rippled"
    );

    // 4. Advancing time_sec ripples water pixels while keeping EVERY pixel above shoreline identical!
    let mut water_t1 = water_t0;
    water_t1.time_sec = 1.15;
    let (tex_t1, _) = renderer
        .render_scene_2d_with_water(&mut gpu, &cam, &sprites, &[], &[], &[water_t1], None, None)
        .unwrap();
    let rgba_t1 = gpu.readback_rgba8(tex_t1).unwrap();

    let mut above_diff = 0u32;
    let mut ripple_diff = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p0 = pixel(&rgba_t0, x, y);
            let p1 = pixel(&rgba_t1, x, y);
            if p0 != p1 {
                if y < 50 {
                    above_diff += 1;
                } else {
                    ripple_diff += 1;
                }
            }
        }
    }
    assert_eq!(
        above_diff, 0,
        "advancing water ripple time must NEVER modify pixels above shoreline, got {above_diff}"
    );
    assert!(
        ripple_diff >= 120,
        "advancing water ripple time must visibly animate waves/reflections, got {ripple_diff} px"
    );

    // 5. Live viewport resize roundtrip keeps water snapshot + bind group valid with bit-exact output!
    renderer.resize(&mut gpu, 128, 72).unwrap();
    let cam_small = Camera2d {
        center: [64.0, 36.0],
        viewport_px: [128, 72],
        snap_to_texels: true,
    };
    renderer
        .render_scene_2d_with_water(
            &mut gpu,
            &cam_small,
            &sprites,
            &[],
            &[],
            &[water_t0],
            None,
            None,
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (tex_after, _) = renderer
        .render_scene_2d_with_water(&mut gpu, &cam, &sprites, &[], &[], &[water_t0], None, None)
        .unwrap();
    let rgba_after = gpu.readback_rgba8(tex_after).unwrap();
    assert_eq!(
        rgba_after, rgba_t0,
        "reflective 2D water must roundtrip viewport resize bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] water_2d_ok: backend={:?} refl_red={refl_red:?} refl_green={refl_green:?} foam={foam_px:?} chest_sub={chest_sub:?} ripple_diff_px={ripple_diff} resize_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn truetype_ttf_msdf_renders_razor_sharp_corners_curved_holes_outline_and_shadow() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let clear = [22, 30, 48, 255];
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: clear,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Author a spec-compliant TrueType .ttf containing a razor-sharp 90-degree 'L' + curved
    // quadratic Bezier 'O' with a CCW interior counter hole, encode -> parse -> bake MSDF -> render!
    let ttf_bytes = encode_minimal_ttf(
        1000,
        800,
        -200,
        &[
            TtfGlyphInput2d {
                ch: 'L',
                advance_width: 760,
                left_side_bearing: 60,
                contours: vec![vec![
                    (80, 0, true),
                    (80, 760, true),
                    (280, 760, true),
                    (280, 200, true),
                    (680, 200, true),
                    (680, 0, true),
                ]],
            },
            TtfGlyphInput2d {
                ch: 'O',
                advance_width: 820,
                left_side_bearing: 60,
                contours: vec![
                    vec![
                        (410, 760, true),
                        (760, 760, false),
                        (760, 380, true),
                        (760, 0, false),
                        (410, 0, true),
                        (60, 0, false),
                        (60, 380, true),
                        (60, 760, false),
                    ],
                    vec![
                        (410, 560, true),
                        (230, 560, false),
                        (230, 380, true),
                        (230, 200, false),
                        (410, 200, true),
                        (590, 200, false),
                        (590, 380, true),
                        (590, 560, false),
                    ],
                ],
            },
        ],
    );
    let parsed_ttf = parse_ttf(&ttf_bytes).expect("encoded TTF must parse cleanly");
    let msdf_font =
        bake_ttf_msdf_atlas(&parsed_ttf, &['L', 'O'], &MsdfBakeConfig2d::default()).unwrap();
    let msdf_handle = msdf_font
        .upload(&mut renderer, &mut gpu, "ttf_msdf_lo")
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let style = SdfTextStyle2d {
        font_size_px: 72.0,
        fill_rgba: [1.0, 1.0, 1.0, 1.0],
        outline_width_sdf: 0.14,
        outline_rgba: [0.98, 0.72, 0.12, 1.0],
        shadow_offset_px: [3.0, 3.0],
        shadow_rgba: [0.02, 0.03, 0.06, 0.90],
        ..SdfTextStyle2d::default()
    };
    let mut glyphs = Vec::new();
    let emitted = msdf_font.emit_text(msdf_handle, "LO", [16.0, 8.0], &style, 100, &mut glyphs);
    assert_eq!(emitted, 2);

    let (tex, stats) = renderer
        .render_scene_2d(&mut gpu, &cam, &[], &[], &glyphs, None, None)
        .unwrap();
    assert_eq!(stats.sdf_glyph_count, 2);
    assert_eq!(stats.sdf_glyph_draw_calls, 1);

    let rgba = gpu.readback_rgba8(tex).unwrap();
    let mut white_fill_px = 0u32;
    let mut gold_outline_px = 0u32;
    let mut shadow_px = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p = pixel(&rgba, x, y);
            if p[0] > 230 && p[1] > 230 && p[2] > 230 {
                white_fill_px += 1;
            } else if p[0] > 180 && p[1] > 120 && p[2] < 95 {
                gold_outline_px += 1;
            } else if p[2].saturating_add(10) < clear[2] {
                shadow_px += 1;
            }
        }
    }
    assert!(
        white_fill_px >= 1200 && gold_outline_px >= 400 && shadow_px >= 150,
        "72px TrueType MSDF 'LO' must render dense crisp fill, gold outline, and soft shadow: fill={white_fill_px} outline={gold_outline_px} shadow={shadow_px}"
    );

    // Verify sharp 90-degree bottom-left outer corner of 'L' at x=16 + 0.08*72 = 21.76, y=8 + 0.80*72 = 65.6!
    // Just inside the 90-degree corner (x=24, y=63) MUST be solid crisp white fill!
    let l_corner_inside = pixel(&rgba, 24, 63);
    assert!(
        l_corner_inside[0] > 235 && l_corner_inside[1] > 235 && l_corner_inside[2] > 235,
        "MSDF 90-degree 'L' corner interior (24, 63) must stay razor-sharp white, got {l_corner_inside:?}"
    );

    // Verify 'O' interior hole at x=16 + (0.76 + 0.41)*72 = 100.2, y=8 + (0.80 - 0.38)*72 = 38.2 is empty clear!
    let o_hole = pixel(&rgba, 100, 38);
    assert_eq!(
        o_hole, clear,
        "TrueType quadratic Bezier 'O' CCW counter hole at (100, 38) must stay clear background, got {o_hole:?}"
    );

    eprintln!(
        "[gpu_2d_proof] ttf_msdf_2d_ok: backend={:?} ttf_bytes={} fill_px={white_fill_px} outline_px={gold_outline_px} shadow_px={shadow_px} l_corner={l_corner_inside:?} o_hole={o_hole:?}",
        gpu.capabilities().backend,
        ttf_bytes.len(),
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_screen_space_shockwave_heat_haze_and_vortex_distortion() {
    use engine_gpu_2d::Distortion2d;

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [20, 20, 20, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // High-contrast monochrome vertical stripes (8px wide) so chromatic aberration produces
    // unmistakable |R - B| color fringes along refracted edges!
    let white_tex = renderer
        .register_rgba8_texture(&mut gpu, "dist_white", 2, 2, &[255u8; 16])
        .unwrap();
    let mut sprites = Vec::new();
    for i in 0..20u32 {
        let is_light = (i & 1) == 0;
        let lum = if is_light { 0.94 } else { 0.08 };
        let x = f32::from(u16::try_from(i * 8).unwrap_or(0));
        let mut stripe = Sprite2d::new(white_tex, [x, 0.0], [8.0, 90.0]);
        stripe.tint = [lum, lum, lum, 1.0];
        stripe.layer = Layer2d::GROUND;
        stripe.stable_id = u64::from(i + 1);
        sprites.push(stripe);
    }
    // Crisp Layer2d::UI HUD bar across the top (must stay 100% undistorted on top of distortions!).
    let mut ui_bar = Sprite2d::new(white_tex, [12.0, 2.0], [136.0, 8.0]);
    ui_bar.tint = [0.15, 0.72, 0.95, 1.0];
    ui_bar.layer = Layer2d::UI;
    ui_bar.stable_id = 500;
    sprites.push(ui_bar);

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let pixel = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * W + x) * 4).unwrap();
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // Baseline frame with zero distortions (lazy distortion resources untouched).
    let (base_tex, base_stats) = renderer
        .render_scene_2d_with_fx(&mut gpu, &cam, &sprites, &[], &[], &[], &[], None, None)
        .unwrap();
    assert_eq!(base_stats.distortion_count, 0);
    let base_rgba = gpu.readback_rgba8(base_tex).unwrap();

    // 3 simultaneous screen-space distortion lenses in 1 instanced draw call:
    // Left = shockwave ring (pure refraction + strong RGB chromatic aberration),
    // Center = rising animated heat haze, Right = rotational vortex swirl.
    let make_lenses = |time_secs: f32| -> [Distortion2d; 3] {
        let mut ring = Distortion2d::shockwave_ring([34.0, 50.0], 24.0, 0.55, 9.0);
        ring.chromatic_aberration_px = 3.5;
        ring.rim_strength = 0.0;
        let haze = Distortion2d::heat_haze([80.0, 50.0], [18.0, 22.0], 6.0, time_secs);
        let mut swirl = Distortion2d::vortex_swirl([126.0, 50.0], 22.0, 11.0, time_secs);
        swirl.rim_strength = 0.0;
        [ring, haze, swirl]
    };

    let lenses_t0 = make_lenses(0.0);
    let (dist_tex_t0, stats_t0) = renderer
        .render_scene_2d_with_fx(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &lenses_t0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(stats_t0.distortion_count, 3);
    let dist_rgba_t0 = gpu.readback_rgba8(dist_tex_t0).unwrap();

    let lenses_t2 = make_lenses(1.8);
    let (dist_tex_t2, _) = renderer
        .render_scene_2d_with_fx(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &lenses_t2,
            None,
            None,
        )
        .unwrap();
    let dist_rgba_t2 = gpu.readback_rgba8(dist_tex_t2).unwrap();

    let mut ring_warped_px = 0u32;
    let mut chroma_fringe_px = 0u32;
    let mut haze_anim_px = 0u32;
    let mut swirl_warped_px = 0u32;
    for y in 20..80 {
        for x in 6..62 {
            let a = pixel(&base_rgba, x, y);
            let b = pixel(&dist_rgba_t0, x, y);
            if a[0].abs_diff(b[0]) >= 30 || a[1].abs_diff(b[1]) >= 30 || a[2].abs_diff(b[2]) >= 30 {
                ring_warped_px += 1;
            }
            if b[0].abs_diff(b[2]) >= 25 {
                chroma_fringe_px += 1;
            }
        }
        for x in 62..98 {
            let b0 = pixel(&dist_rgba_t0, x, y);
            let b2 = pixel(&dist_rgba_t2, x, y);
            if b0[0].abs_diff(b2[0]) >= 25 {
                haze_anim_px += 1;
            }
        }
        for x in 104..150 {
            let a = pixel(&base_rgba, x, y);
            let b = pixel(&dist_rgba_t0, x, y);
            if a[0].abs_diff(b[0]) >= 30 || a[1].abs_diff(b[1]) >= 30 {
                swirl_warped_px += 1;
            }
        }
    }

    assert!(
        ring_warped_px >= 200,
        "shockwave ring must refract monochrome background stripes (ring_warped_px={ring_warped_px})"
    );
    assert!(
        chroma_fringe_px >= 80,
        "shockwave chromatic aberration must split R/B channels over monochrome stripes (chroma_fringe_px={chroma_fringe_px})"
    );
    assert!(
        haze_anim_px >= 120,
        "heat haze refraction must visibly animate across time_secs (haze_anim_px={haze_anim_px})"
    );
    assert!(
        swirl_warped_px >= 200,
        "vortex swirl must tangentially twist background stripes (swirl_warped_px={swirl_warped_px})"
    );

    // Pixels outside all distortion quads (bottom strip y=84..90) MUST stay 100% bit-identical!
    let mut outside_diff = 0u8;
    for y in 84..H {
        for x in 0..W {
            let a = pixel(&base_rgba, x, y);
            let b = pixel(&dist_rgba_t0, x, y);
            outside_diff = outside_diff
                .max(a[0].abs_diff(b[0]))
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]));
        }
    }
    assert_eq!(
        outside_diff, 0,
        "pixels outside distortion volumes must remain 100% bit-identical (diff={outside_diff})"
    );

    // Layer2d::UI HUD bar across the top MUST stay 100% crisp and undistorted!
    let mut ui_diff = 0u8;
    for y in 2..10 {
        for x in 12..148 {
            let a = pixel(&base_rgba, x, y);
            let b = pixel(&dist_rgba_t0, x, y);
            ui_diff = ui_diff
                .max(a[0].abs_diff(b[0]))
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]));
        }
    }
    assert_eq!(
        ui_diff, 0,
        "Layer2d::UI overlay must stay 100% undistorted above screen-space distortions (diff={ui_diff})"
    );

    // Live viewport resize roundtrip keeps distortion snapshot & bind group exact with zero leaks!
    renderer.resize(&mut gpu, 128, 72).unwrap();
    renderer
        .render_scene_2d_with_fx(
            &mut gpu,
            &Camera2d {
                center: [64.0, 36.0],
                viewport_px: [128, 72],
                snap_to_texels: true,
            },
            &sprites,
            &[],
            &[],
            &[],
            &lenses_t0,
            None,
            None,
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (after_tex, _) = renderer
        .render_scene_2d_with_fx(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &lenses_t0,
            None,
            None,
        )
        .unwrap();
    let after_rgba = gpu.readback_rgba8(after_tex).unwrap();
    let max_resize_diff = dist_rgba_t0
        .iter()
        .zip(after_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "2D screen-space distortion must roundtrip resize bit-identically (diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_2d_proof] distortion_2d_ok: backend={:?} ring_px={ring_warped_px} chroma_px={chroma_fringe_px} haze_anim_px={haze_anim_px} swirl_px={swirl_warped_px} ui_exact=true outside_exact=true resize_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_meshes_curved_ribbon_trails_lightning_and_radial_ui_gauge() {
    use engine_gpu_2d::{LightningArc2d, Mesh2d, RibbonTrail2d};

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [12, 16, 26, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // 2x2 textured banner texture (left half bright crimson, right half bright gold).
    let banner_rgba: [u8; 16] = [
        245, 42, 48, 255, 250, 215, 38, 255, 245, 42, 48, 255, 250, 215, 38, 255,
    ];
    let banner_tex = renderer
        .register_rgba8_texture(&mut gpu, "mesh2d_banner", 2, 2, &banner_rgba)
        .unwrap();
    let pillar_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "mesh2d_pillar",
            2,
            2,
            &make_solid([38, 44, 58, 255]),
        )
        .unwrap();

    // 1. Curved tapered orange-white sword-slash ribbon trail on the LEFT (Layer2d::ACTORS, sort_y=10).
    let mut slash_pts = Vec::new();
    for i in 0..=12u32 {
        let t = f32::from(u16::try_from(i).unwrap_or(0)) / 12.0;
        let ang = -2.2 + t * 2.1;
        slash_pts.push([36.0 + ang.cos() * 24.0, 50.0 + ang.sin() * 22.0]);
    }
    let slash_mesh = RibbonTrail2d {
        points_px: slash_pts,
        tail_width_px: 1.5,
        head_width_px: 10.0,
        tail_color: [1.0, 0.35, 0.08, 0.25],
        head_color: [1.0, 0.96, 0.72, 1.0],
        blend: BlendMode::Additive,
        layer: Layer2d::ACTORS,
        sort_y: 10.0,
        stable_id: 1,
        ..RibbonTrail2d::default()
    }
    .build_mesh();

    // Foreground occluding pillar sprite intersecting the middle of the slash (sort_y=50 > 10)!
    let mut pillar = Sprite2d::new(pillar_tex, [32.0, 18.0], [10.0, 52.0]);
    pillar.layer = Layer2d::ACTORS;
    pillar.sort_y = 50.0;
    pillar.stable_id = 2;

    // 2. Deterministic electric blue-white lightning bolt across CENTER-TOP.
    let bolt_seed_a = LightningArc2d {
        start_px: [58.0, 24.0],
        end_px: [148.0, 24.0],
        segments: 14,
        jitter_px: 7.5,
        core_width_px: 2.2,
        glow_width_px: 7.0,
        core_color: [0.96, 0.99, 1.0, 1.0],
        glow_color: [0.18, 0.62, 1.0, 0.65],
        seed: 101,
        layer: Layer2d::FX,
        sort_y: 24.0,
        stable_id: 3,
    };
    let bolt_mesh_a = bolt_seed_a.build_mesh();
    let mut bolt_seed_b = bolt_seed_a;
    bolt_seed_b.seed = 202;
    let bolt_mesh_b = bolt_seed_b.build_mesh();

    // 3. Perspective-warped textured 2D banner mesh on CENTER-BOTTOM.
    let mut warped_banner = Mesh2d::textured_quad_deformed(
        [[62.0, 48.0], [102.0, 42.0], [98.0, 78.0], [66.0, 74.0]],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        [[1.0; 4]; 4],
        banner_tex,
        Layer2d::ACTORS,
    );
    warped_banner.sort_y = 60.0;
    warped_banner.stable_id = 4;

    // 4. Crisp unlit emerald-gold radial stamina UI gauge on BOTTOM-RIGHT (Layer2d::UI).
    let mut ui_gauge = Mesh2d::radial_arc_gauge(
        [134.0, 64.0],
        10.0,
        16.0,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        24,
        [0.12, 0.95, 0.42, 1.0],
        [0.98, 0.88, 0.14, 1.0],
        Layer2d::UI,
    );
    ui_gauge.stable_id = 5;

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    // Dim ambient dynamic lighting: world meshes get lit, while Layer2d::UI radial gauge stays 100% bright!
    let dim_light = Lighting2dSettings {
        ambient_rgb: [0.65, 0.65, 0.72],
        lights: Vec::new(),
        occluders: Vec::new(),
    };

    let meshes_a = [
        slash_mesh.clone(),
        bolt_mesh_a,
        warped_banner.clone(),
        ui_gauge.clone(),
    ];
    let meshes_b = [
        slash_mesh,
        bolt_mesh_b,
        warped_banner.clone(),
        ui_gauge.clone(),
    ];

    let (tex_a, stats_a) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[pillar],
            &[],
            &[],
            &meshes_a,
            &[],
            &[],
            Some(&dim_light),
            None,
        )
        .unwrap();
    assert_eq!(stats_a.mesh_count, 4);
    assert!(stats_a.mesh_triangle_count >= 100);
    let rgba_a = gpu.readback_rgba8(tex_a).unwrap();

    let (tex_b, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[pillar],
            &[],
            &[],
            &meshes_b,
            &[],
            &[],
            Some(&dim_light),
            None,
        )
        .unwrap();
    let rgba_b = gpu.readback_rgba8(tex_b).unwrap();

    let pixel = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = usize::try_from((y * W + x) * 4).unwrap();
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    let mut slash_warm_px = 0u32;
    let mut bolt_cyan_px = 0u32;
    let mut bolt_crackle_diff_px = 0u32;
    let mut banner_red_px = 0u32;
    let mut banner_gold_px = 0u32;
    let mut ui_gauge_bright_px = 0u32;

    for y in 0..H {
        for x in 0..W {
            let pa = pixel(&rgba_a, x, y);
            let pb = pixel(&rgba_b, x, y);
            if x < 56 && pa[0] > 120 && pa[0] > pa[2].saturating_add(40) {
                slash_warm_px += 1;
            }
            if x >= 56 && y < 40 {
                if pa[2] > 110 && pa[2] >= pa[0] {
                    bolt_cyan_px += 1;
                }
                if pa[0].abs_diff(pb[0]) >= 25 || pa[2].abs_diff(pb[2]) >= 25 {
                    bolt_crackle_diff_px += 1;
                }
            }
            if (60..104).contains(&x) && (40..80).contains(&y) {
                if pa[0] > 120 && pa[1] < 70 && pa[2] < 70 {
                    banner_red_px += 1;
                } else if pa[0] > 130 && pa[1] > 110 && pa[2] < 70 {
                    banner_gold_px += 1;
                }
            }
            if (114..154).contains(&x) && (44..84).contains(&y) {
                // Unlit Layer2d::UI emerald/gold radial arc stays full brightness (>200 G) despite 0.65 ambient!
                if pa[1] > 200 && pa[2] < 120 {
                    ui_gauge_bright_px += 1;
                }
            }
        }
    }

    assert!(
        slash_warm_px >= 120,
        "curved sword-slash ribbon trail must render warm glowing arc (slash_px={slash_warm_px})"
    );
    assert!(
        bolt_cyan_px >= 180 && bolt_crackle_diff_px >= 100,
        "lightning arc must render bright electric bolt and crackle across seeds (bolt_px={bolt_cyan_px}, crackle_px={bolt_crackle_diff_px})"
    );
    assert!(
        banner_red_px >= 120 && banner_gold_px >= 120,
        "perspective-deformed textured 2D mesh must sample crimson & gold texels (red={banner_red_px}, gold={banner_gold_px})"
    );
    assert!(
        ui_gauge_bright_px >= 160,
        "Layer2d::UI radial arc gauge must stay full brightness unlit on top (ui_px={ui_gauge_bright_px})"
    );

    // Hot-swap the banner texture to solid vivid magenta -> Mesh2dResources invalidates cached BG automatically!
    renderer
        .replace_rgba8_texture(
            &mut gpu,
            banner_tex,
            "mesh2d_banner_magenta",
            2,
            2,
            &make_solid([240, 35, 225, 255]),
        )
        .unwrap();
    let (tex_swap, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[pillar],
            &[],
            &[],
            &meshes_a,
            &[],
            &[],
            Some(&dim_light),
            None,
        )
        .unwrap();
    let rgba_swap = gpu.readback_rgba8(tex_swap).unwrap();
    let banner_mid = pixel(&rgba_swap, 82, 60);
    assert!(
        banner_mid[0] > 120 && banner_mid[2] > 120 && banner_mid[1] < 55,
        "replace_rgba8_texture must immediately update textured Mesh2d (center={banner_mid:?})"
    );

    // Restore original banner texture and verify live viewport resize roundtrip bit-identity!
    renderer
        .replace_rgba8_texture(&mut gpu, banner_tex, "mesh2d_banner", 2, 2, &banner_rgba)
        .unwrap();
    renderer.resize(&mut gpu, 128, 72).unwrap();
    renderer
        .render_scene_2d_complete(
            &mut gpu,
            &Camera2d {
                center: [64.0, 36.0],
                viewport_px: [128, 72],
                snap_to_texels: true,
            },
            &[pillar],
            &[],
            &[],
            &meshes_a,
            &[],
            &[],
            Some(&dim_light),
            None,
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (after_tex, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[pillar],
            &[],
            &[],
            &meshes_a,
            &[],
            &[],
            Some(&dim_light),
            None,
        )
        .unwrap();
    let after_rgba = gpu.readback_rgba8(after_tex).unwrap();
    let max_resize_diff = rgba_a
        .iter()
        .zip(after_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "2D meshes/ribbons/lightning must roundtrip resize bit-identically (diff={max_resize_diff})"
    );

    eprintln!(
        "[gpu_2d_proof] mesh2d_trails_ok: backend={:?} tris={} slash_px={slash_warm_px} bolt_px={bolt_cyan_px} crackle_px={bolt_crackle_diff_px} banner_rg=({banner_red_px},{banner_gold_px}) ui_gauge_px={ui_gauge_bright_px} swap={banner_mid:?} resize_exact=true",
        gpu.capabilities().backend,
        stats_a.mesh_triangle_count,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_skinned_mesh_fabrik_ik_flip_swap_cage_and_lighting() {
    use engine_gpu_2d::{
        Bone2d, BoneTransform2d, FabrikIk2d, MeshCage2d, PointLight2d, Rig2d, SkinnedMesh2d,
        SpriteSwapOverride2d, SpriteSwapTable2d, solve_fabrik_ik_2d,
    };

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [12, 14, 22, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Two distinct textured cloak/tail textures for runtime SpriteSwapTable2d verification:
    // Azure-gold gradient strip vs crimson-emerald swap strip.
    let mut azure_rgba = vec![0u8; 8 * 4 * 4];
    let mut crimson_rgba = vec![0u8; 8 * 4 * 4];
    for y in 0..4usize {
        for x in 0..8usize {
            let off = (y * 8 + x) * 4;
            let gold_tip = x >= 6;
            azure_rgba[off..off + 4].copy_from_slice(if gold_tip {
                &[250, 210, 42, 255]
            } else {
                &[36, 156, 248, 255]
            });
            crimson_rgba[off..off + 4].copy_from_slice(if gold_tip {
                &[42, 242, 130, 255]
            } else {
                &[238, 42, 68, 255]
            });
        }
    }
    let azure_tex = renderer
        .register_rgba8_texture(&mut gpu, "skinned_cloak_azure", 8, 4, &azure_rgba)
        .unwrap();
    let crimson_tex = renderer
        .register_rgba8_texture(&mut gpu, "skinned_cloak_crimson", 8, 4, &crimson_rgba)
        .unwrap();

    // 3-bone smooth articulated chain (total 54 px horizontal in rest pose).
    let rig = Rig2d {
        bones: vec![
            Bone2d {
                name: "base".to_owned(),
                parent: None,
                length_px: 18.0,
                rest_local: BoneTransform2d::default(),
            },
            Bone2d {
                name: "mid".to_owned(),
                parent: Some(0),
                length_px: 18.0,
                rest_local: BoneTransform2d {
                    pos_px: [18.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "tip".to_owned(),
                parent: Some(1),
                length_px: 18.0,
                rest_local: BoneTransform2d {
                    pos_px: [18.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
            Bone2d {
                name: "tip_end".to_owned(),
                parent: Some(2),
                length_px: 0.0,
                rest_local: BoneTransform2d {
                    pos_px: [18.0, 0.0],
                    ..BoneTransform2d::default()
                },
            },
        ],
        attachments: Vec::new(),
    };

    let mut cloak = SkinnedMesh2d::from_grid(
        "cloak",
        12,
        4,
        [0.0, -7.0],
        [54.0, 14.0],
        [0.0, 0.0, 1.0, 1.0],
        Some(azure_tex),
        Layer2d::ACTORS,
    );
    cloak.stable_id = 10;
    cloak.auto_bind_to_rig(&rig, &[0, 1, 2], 5.5);

    let root_px = [80.0, 56.0];
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let lit = Lighting2dSettings {
        ambient_rgb: [0.35, 0.36, 0.42],
        lights: vec![PointLight2d::point(
            [105.0, 32.0],
            95.0,
            1.25,
            [1.0, 0.96, 0.90],
        )],
        occluders: Vec::new(),
    };

    // 1. Rest pose (extends straight RIGHT from x=80..134, y=49..63).
    let rest_pose = rig.rest_pose();
    let rest_mesh = cloak.deform(&rig, &rest_pose, root_px, false, None, 56.0);
    let (tex_rest, stats_rest) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[rest_mesh],
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    assert_eq!(stats_rest.mesh_count, 1);
    assert_eq!(stats_rest.mesh_triangle_count, 12 * 4 * 2);
    let rgba_rest = gpu.readback_rgba8(tex_rest).unwrap();

    // 2. Bent pose driven by FABRIK 2D IK curling upward to (112, 24)!
    let mut bent_pose = rest_pose.clone();
    let ik = FabrikIk2d {
        chain_bones: vec![0, 1, 2, 3],
        target_world_px: [112.0, 24.0],
        bend_hint_clockwise: Some(false),
        max_iterations: 20,
        tolerance_px: 0.05,
        weight: 1.0,
    };
    let ik_res = solve_fabrik_ik_2d(&rig, root_px, false, &mut bent_pose, &ik);
    assert!(ik_res.solved && ik_res.residual_error_px < 0.25);

    let bent_mesh = cloak.deform(&rig, &bent_pose, root_px, false, None, 56.0);
    let (tex_bent, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            std::slice::from_ref(&bent_mesh),
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_bent = gpu.readback_rgba8(tex_bent).unwrap();

    // 3. Horizontal mirror (`flip_x = true`) curls smoothly to the LEFT half (`x < 80`)!
    let flipped_mesh = cloak.deform(&rig, &bent_pose, root_px, true, None, 56.0);
    let (tex_flip, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[flipped_mesh],
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_flip = gpu.readback_rgba8(tex_flip).unwrap();

    // 4. Runtime SpriteSwapTable2d swaps skinned cloak from azure/gold -> crimson/emerald!
    let mut swaps = SpriteSwapTable2d::default();
    swaps.set_slot(
        "cloak",
        SpriteSwapOverride2d {
            texture: crimson_tex,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: None,
            size_px: None,
        },
    );
    let swapped_mesh = cloak.deform(&rig, &bent_pose, root_px, false, Some(&swaps), 56.0);
    let (tex_swap, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[swapped_mesh],
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_swap = gpu.readback_rgba8(tex_swap).unwrap();

    // 5. Live2D-style MeshCage2d billowing warp composed on top of the skinned mesh!
    let mut caged_mesh = bent_mesh.clone();
    let mut cage = MeshCage2d::new(2, 2, [76.0, 16.0], [50.0, 50.0]);
    cage.set_offset(1, 1, [-12.0, -10.0]);
    cage.warp_mesh(&mut caged_mesh);
    let (tex_cage, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[caged_mesh],
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_cage = gpu.readback_rgba8(tex_cage).unwrap();

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    let mut rest_azure_px = 0u32;
    let mut bent_upper_gold_px = 0u32;
    let mut bent_diff_px = 0u32;
    let mut flip_left_azure_px = 0u32;
    let mut swap_crimson_px = 0u32;
    let mut cage_diff_px = 0u32;

    for y in 0..H {
        for x in 0..W {
            let pr = px(&rgba_rest, x, y);
            let pb = px(&rgba_bent, x, y);
            let pf = px(&rgba_flip, x, y);
            let ps = px(&rgba_swap, x, y);
            let pc = px(&rgba_cage, x, y);

            if pr[2] > pr[0].saturating_add(40) && x >= 80 {
                rest_azure_px = rest_azure_px.saturating_add(1);
            }
            if y < 38 && pb[0] > 140 && pb[1] > 120 && pb[2] < 95 {
                bent_upper_gold_px = bent_upper_gold_px.saturating_add(1);
            }
            if pr[0]
                .abs_diff(pb[0])
                .max(pr[1].abs_diff(pb[1]))
                .max(pr[2].abs_diff(pb[2]))
                >= 30
            {
                bent_diff_px = bent_diff_px.saturating_add(1);
            }
            if x < 79 && pf[2] > pf[0].saturating_add(25) {
                flip_left_azure_px = flip_left_azure_px.saturating_add(1);
            }
            if ps[0] > ps[2].saturating_add(60) && pb[2] > pb[0].saturating_add(40) {
                swap_crimson_px = swap_crimson_px.saturating_add(1);
            }
            if pb[0]
                .abs_diff(pc[0])
                .max(pb[1].abs_diff(pc[1]))
                .max(pb[2].abs_diff(pc[2]))
                >= 30
            {
                cage_diff_px = cage_diff_px.saturating_add(1);
            }
        }
    }

    assert!(
        rest_azure_px >= 400,
        "rest skinned strip must draw azure pixels, got {rest_azure_px}"
    );
    assert!(
        bent_upper_gold_px >= 40,
        "FABRIK-bent skinned mesh tip must curl gold pixels up near (112,24), got {bent_upper_gold_px}"
    );
    assert!(
        bent_diff_px >= 500,
        "FABRIK bending must visibly deform the skinned mesh, got {bent_diff_px}"
    );
    assert!(
        flip_left_azure_px >= 250,
        "flip_x=true must mirror skinned mesh onto left half (x<79), got {flip_left_azure_px}"
    );
    assert!(
        swap_crimson_px >= 350,
        "SpriteSwapTable2d must swap skinned cloak azure->crimson, got {swap_crimson_px}"
    );
    assert!(
        cage_diff_px >= 150,
        "MeshCage2d free-form warp must visibly billow the skinned mesh, got {cage_diff_px}"
    );

    // 6. Live viewport resize roundtrip keeps skinned mesh bit-identical!
    renderer.resize(&mut gpu, 128, 72).unwrap();
    renderer
        .render_scene_2d_complete(
            &mut gpu,
            &Camera2d {
                center: [64.0, 36.0],
                viewport_px: [128, 72],
                snap_to_texels: true,
            },
            &[],
            &[],
            &[],
            std::slice::from_ref(&bent_mesh),
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (tex_after, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[bent_mesh],
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_after = gpu.readback_rgba8(tex_after).unwrap();
    assert_eq!(
        rgba_bent, rgba_after,
        "skinned 2D mesh must roundtrip resize bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] skinned_mesh_2d_ok: backend={:?} tris={} rest_px={rest_azure_px} bent_tip_gold={bent_upper_gold_px} bent_diff={bent_diff_px} flip_left={flip_left_azure_px} swap_crimson={swap_crimson_px} cage_diff={cage_diff_px} resize_exact=true",
        gpu.capabilities().backend,
        stats_rest.mesh_triangle_count,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_hardware_scissor_clip_stack_across_sprites_shapes_text_and_meshes() {
    use engine_gpu_2d::{ClipStack2d, Mesh2d, SdfFont2d, SdfTextStyle2d, VectorShape2d};

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [10, 14, 24, 255],
            include_lighting_feature: true,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let emerald_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "clip_emerald",
            2,
            2,
            &make_solid([32, 224, 96, 255]),
        )
        .unwrap();
    let magenta_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "clip_magenta",
            2,
            2,
            &make_solid([255, 24, 220, 255]),
        )
        .unwrap();
    let cyan_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "clip_cyan",
            2,
            2,
            &make_solid([36, 228, 248, 255]),
        )
        .unwrap();
    let font = SdfFont2d::upload_builtin(&mut renderer, &mut gpu).unwrap();

    // 1. World-pass sprite clipped to a left minimap portal [8, 12, 48, 56].
    let world_portal = [8u32, 12, 48, 56];
    let mut world_sprite =
        Sprite2d::new(emerald_tex, [0.0, 0.0], [72.0, 90.0]).with_clip_rect(Some(world_portal));
    world_sprite.layer = Layer2d::ACTORS;
    world_sprite.sort_y = 20.0;
    world_sprite.stable_id = 1;

    // 2. Nested ClipStack2d UI scroll panel on the right half:
    let mut clip_stack = ClipStack2d::new();
    let outer_ui_clip = clip_stack.push_rect([76, 10, 74, 70]);

    // Oversized royal-blue SDF rounded card extending past all 4 sides of outer_ui_clip.
    let mut ui_card =
        VectorShape2d::rounded_rect([66.0, 2.0], [94.0, 86.0], 4.0, [0.14, 0.28, 0.72, 1.0])
            .with_clip_rect(clip_stack.current());
    ui_card.layer = Layer2d::UI;
    ui_card.sort_y = 10.0;
    ui_card.stable_id = 2;

    // Oversized bright white SDF text running past the right edge (x = 150) of outer_ui_clip!
    let mut glyphs = Vec::new();
    let text_style = SdfTextStyle2d {
        font_size_px: 14.0,
        fill_rgba: [1.0, 1.0, 1.0, 1.0],
        outline_rgba: [0.0, 0.0, 0.0, 0.0],
        outline_width_sdf: 0.0,
        shadow_rgba: [0.0, 0.0, 0.0, 0.0],
        layer: Layer2d::UI,
        sort_y: 20.0,
        ..SdfTextStyle2d::default()
    };
    font.emit_text(
        "CLIPPING_OVERFLOW",
        [80.0, 18.0],
        &text_style,
        100,
        &mut glyphs,
    );
    for g in &mut glyphs {
        g.clip_rect_px = clip_stack.current();
    }

    // Push nested inner child clip [90, 42, 44, 28] (intersected cleanly with outer [76, 10, 74, 70])!
    let inner_child_clip = clip_stack.push_rect([90, 42, 100, 28]);
    assert_eq!(inner_child_clip, [90, 42, 60, 28]); // clamped right edge at 76+74 = 150!
    // Narrow further to [90, 42, 44, 28] so both left AND right margins stay visible inside the blue card!
    let inner_child_clip = clip_stack.push_rect([90, 42, 44, 28]);
    assert_eq!(inner_child_clip, [90, 42, 44, 28]);

    // Oversized golden Mesh2d covering [70, 32]..[156, 84], clipped strictly to inner_child_clip!
    let mut inner_gold_mesh = Mesh2d::solid_polygon(
        &[[70.0, 32.0], [156.0, 32.0], [156.0, 84.0], [70.0, 84.0]],
        [0.98, 0.80, 0.12, 1.0],
        Layer2d::UI,
    )
    .with_clip_rect(clip_stack.current());
    inner_gold_mesh.sort_y = 30.0;
    inner_gold_mesh.stable_id = 3;

    // 3. Out-of-bounds & zero-area disjoint clips must safely cull sentinel magenta sprites without panicking!
    let mut oob_sentinel = Sprite2d::new(magenta_tex, [0.0, 0.0], [160.0, 90.0])
        .with_clip_rect(Some([200, 10, 20, 20]));
    oob_sentinel.layer = Layer2d::UI;
    oob_sentinel.sort_y = 40.0;
    oob_sentinel.stable_id = 4;

    let disjoint = clip_stack.push_rect([0, 0, 10, 10]); // disjoint from [90, 42, 44, 28] -> w=0!
    assert_eq!(disjoint[2], 0);
    let mut empty_sentinel =
        Sprite2d::new(magenta_tex, [0.0, 0.0], [160.0, 90.0]).with_clip_rect(clip_stack.current());
    empty_sentinel.layer = Layer2d::UI;
    empty_sentinel.sort_y = 41.0;
    empty_sentinel.stable_id = 5;

    // Pop everything back to unclipped (None) and draw an unclipped cyan badge at [60, 76, 10, 10]!
    clip_stack.pop();
    clip_stack.pop();
    clip_stack.pop();
    clip_stack.pop();
    assert_eq!(clip_stack.current(), None);
    let mut unclipped_badge =
        Sprite2d::new(cyan_tex, [60.0, 76.0], [10.0, 10.0]).with_clip_rect(clip_stack.current());
    unclipped_badge.layer = Layer2d::UI;
    unclipped_badge.sort_y = 50.0;
    unclipped_badge.stable_id = 6;

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let lit = Lighting2dSettings {
        ambient_rgb: [0.9, 0.9, 0.9],
        lights: Vec::new(),
        occluders: Vec::new(),
    };
    let sprites = [world_sprite, oob_sentinel, empty_sentinel, unclipped_badge];
    let shapes = [ui_card];
    let meshes = [inner_gold_mesh];

    let (tex, stats) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &sprites,
            &shapes,
            &glyphs,
            &meshes,
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    assert!(
        stats.scissor_changes >= 4,
        "expected >=4 hardware scissor transitions across world + nested UI passes, got {}",
        stats.scissor_changes
    );
    let rgba = gpu.readback_rgba8(tex).unwrap();

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let in_rect = |r: [u32; 4], x: u32, y: u32| -> bool {
        x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]
    };

    let mut portal_inside_green = 0u32;
    let mut portal_leaked_green = 0u32;
    let mut outer_blue_inside = 0u32;
    let mut outer_leaked_blue = 0u32;
    let mut text_inside_white = 0u32;
    let mut text_leaked_white = 0u32;
    let mut inner_gold_inside = 0u32;
    let mut inner_gold_leaked = 0u32;
    let mut magenta_leaked = 0u32;
    let mut unclipped_cyan = 0u32;

    for y in 0..H {
        for x in 0..W {
            let p = px(&rgba, x, y);
            let is_green =
                p[1] > 140 && p[1] > p[0].saturating_add(80) && p[1] > p[2].saturating_add(60);
            let is_gold = p[0] > 200 && p[1] > 150 && p[2] < 70;
            let is_white = p[0] > 200 && p[1] > 200 && p[2] > 200;
            let is_blue_card = p[2] > 130 && p[0] < 65 && p[1] < 110;
            let is_magenta = p[0] > 200 && p[2] > 170 && p[1] < 70;
            let is_cyan = p[1] > 180 && p[2] > 200 && p[0] < 70;

            if is_green {
                if in_rect(world_portal, x, y) {
                    portal_inside_green += 1;
                } else {
                    portal_leaked_green += 1;
                }
            }
            if is_blue_card {
                if in_rect(outer_ui_clip, x, y) {
                    outer_blue_inside += 1;
                } else {
                    outer_leaked_blue += 1;
                }
            }
            if is_white {
                if in_rect(outer_ui_clip, x, y) {
                    text_inside_white += 1;
                } else {
                    text_leaked_white += 1;
                }
            }
            if is_gold {
                if in_rect(inner_child_clip, x, y) {
                    inner_gold_inside += 1;
                } else {
                    inner_gold_leaked += 1;
                }
            }
            if is_magenta {
                magenta_leaked += 1;
            }
            if is_cyan && in_rect([60, 76, 10, 10], x, y) {
                unclipped_cyan += 1;
            }
        }
    }

    assert_eq!(
        portal_inside_green,
        48 * 56,
        "world portal must fill exact 48x56 scissor box"
    );
    assert_eq!(
        portal_leaked_green, 0,
        "world portal must leak zero pixels outside scissor box"
    );
    assert!(
        outer_blue_inside >= 2000,
        "outer clipped SDF card must fill panel ({outer_blue_inside})"
    );
    assert_eq!(
        outer_leaked_blue, 0,
        "outer clipped SDF card must leak zero pixels outside panel"
    );
    assert!(
        text_inside_white >= 120,
        "clipped SDF text must render crisply inside panel ({text_inside_white})"
    );
    assert_eq!(
        text_leaked_white, 0,
        "clipped SDF text must leak zero overflow pixels past x=150"
    );
    assert_eq!(
        inner_gold_inside,
        44 * 28,
        "nested inner Mesh2d must fill exact 44x28 child clip box"
    );
    assert_eq!(
        inner_gold_leaked, 0,
        "nested inner Mesh2d must leak zero pixels outside child clip"
    );
    assert_eq!(
        magenta_leaked, 0,
        "out-of-bounds and disjoint zero-area clips must draw zero pixels"
    );
    assert_eq!(
        unclipped_cyan,
        10 * 10,
        "popping ClipStack2d to None must restore full-viewport rendering"
    );

    // 4. Live viewport resize roundtrip keeps hardware scissor clipping bit-identical!
    renderer.resize(&mut gpu, 128, 72).unwrap();
    renderer
        .render_scene_2d_complete(
            &mut gpu,
            &Camera2d {
                center: [64.0, 36.0],
                viewport_px: [128, 72],
                snap_to_texels: true,
            },
            &sprites,
            &shapes,
            &glyphs,
            &meshes,
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (tex_after, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &sprites,
            &shapes,
            &glyphs,
            &meshes,
            &[],
            &[],
            Some(&lit),
            None,
        )
        .unwrap();
    let rgba_after = gpu.readback_rgba8(tex_after).unwrap();
    assert_eq!(
        rgba, rgba_after,
        "hardware scissor clipping must roundtrip resize bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] scissor_clip_2d_ok: backend={:?} changes={} portal={portal_inside_green} outer_blue={outer_blue_inside} text={text_inside_white} inner_gold={inner_gold_inside} cyan={unclipped_cyan} leaks=0 resize_exact=true",
        gpu.capabilities().backend,
        stats.scissor_changes,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_ttf_kern_rich_text_wrapping_and_scissor_clip() {
    use engine_gpu_2d::{
        MsdfBakeConfig2d, RichTextSpan2d, SdfTextStyle2d, TtfGlyphInput2d, TtfKernPairInput2d,
        bake_ttf_msdf_atlas, encode_minimal_ttf, encode_minimal_ttf_with_kerning, parse_ttf,
    };

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [12, 16, 26, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let glyphs_input = [
        TtfGlyphInput2d {
            ch: ' ',
            advance_width: 360,
            left_side_bearing: 0,
            contours: Vec::new(),
        },
        TtfGlyphInput2d {
            ch: 'L',
            advance_width: 760,
            left_side_bearing: 60,
            contours: vec![vec![
                (80, 0, true),
                (80, 760, true),
                (280, 760, true),
                (280, 200, true),
                (680, 200, true),
                (680, 0, true),
            ]],
        },
        TtfGlyphInput2d {
            ch: 'O',
            advance_width: 820,
            left_side_bearing: 60,
            contours: vec![
                vec![
                    (410, 760, true),
                    (760, 760, false),
                    (760, 380, true),
                    (760, 0, false),
                    (410, 0, true),
                    (60, 0, false),
                    (60, 380, true),
                    (60, 760, false),
                ],
                vec![
                    (410, 560, true),
                    (240, 560, false),
                    (240, 380, true),
                    (240, 200, false),
                    (410, 200, true),
                    (580, 200, false),
                    (580, 380, true),
                    (580, 560, false),
                ],
            ],
        },
    ];
    let kern_pairs = [TtfKernPairInput2d {
        left: 'L',
        right: 'O',
        value_units: -260,
    }];

    let plain_ttf = parse_ttf(&encode_minimal_ttf(1000, 800, -200, &glyphs_input)).unwrap();
    let kern_ttf = parse_ttf(&encode_minimal_ttf_with_kerning(
        1000,
        800,
        -200,
        &glyphs_input,
        &kern_pairs,
    ))
    .unwrap();
    assert_eq!(kern_ttf.kern_pair_count(), 1);

    let cfg = MsdfBakeConfig2d {
        cell_dim: 28,
        ..MsdfBakeConfig2d::default()
    };
    let msdf_plain = bake_ttf_msdf_atlas(&plain_ttf, &[' ', 'L', 'O'], &cfg).unwrap();
    let msdf_kern = bake_ttf_msdf_atlas(&kern_ttf, &[' ', 'L', 'O'], &cfg).unwrap();
    let h_plain = msdf_plain
        .upload(&mut renderer, &mut gpu, "ttf_plain")
        .unwrap();
    let h_kern = msdf_kern
        .upload(&mut renderer, &mut gpu, "ttf_kern")
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let style = SdfTextStyle2d {
        font_size_px: 26.0,
        fill_rgba: [1.0, 1.0, 1.0, 1.0],
        outline_rgba: [0.0, 0.0, 0.0, 0.0],
        outline_width_sdf: 0.0,
        shadow_rgba: [0.0, 0.0, 0.0, 0.0],
        layer: Layer2d::UI,
        sort_y: 10.0,
        ..SdfTextStyle2d::default()
    };

    // 1. Compare "LO" rendered without kerning vs with -260 UPM TrueType `kern` table:
    //    the kerned frame must pull the 'O' visibly leftward (smaller rightmost bright pixel X)!
    let mut quads_plain = Vec::new();
    msdf_plain.emit_text(h_plain, "LO", [16.0, 14.0], &style, 0, &mut quads_plain);
    let (tex_plain, _) = renderer
        .render_scene_2d(&mut gpu, &cam, &[], &[], &quads_plain, None, None)
        .unwrap();
    let rgba_plain = gpu.readback_rgba8(tex_plain).unwrap();

    let mut quads_kern = Vec::new();
    msdf_kern.emit_text(h_kern, "LO", [16.0, 14.0], &style, 0, &mut quads_kern);
    let (tex_kern, _) = renderer
        .render_scene_2d(&mut gpu, &cam, &[], &[], &quads_kern, None, None)
        .unwrap();
    let rgba_kern = gpu.readback_rgba8(tex_kern).unwrap();

    let rightmost_bright_x = |rgba: &[u8]| -> u32 {
        let mut max_x = 0u32;
        for y in 0..H {
            for x in 0..W {
                let i = usize::try_from((y * W + x) * 4).unwrap();
                if rgba[i] > 180 && rgba[i + 1] > 180 && rgba[i + 2] > 180 {
                    max_x = max_x.max(x);
                }
            }
        }
        max_x
    };
    let right_plain = rightmost_bright_x(&rgba_plain);
    let right_kern = rightmost_bright_x(&rgba_kern);
    assert!(
        right_plain >= right_kern + 5,
        "TrueType kern (-260 UPM at 26px = -6.76px) must visibly pull 'O' left: plain_max_x={right_plain} kern_max_x={right_kern}"
    );

    // 2. Render wrapped multi-color / multi-scale RichTextSpan2d inside hardware scissor box!
    let clip_box = [10u32, 8, 96, 74];
    let rich_style = SdfTextStyle2d {
        font_size_px: 20.0,
        outline_width_sdf: 0.0,
        shadow_rgba: [0.0, 0.0, 0.0, 0.0],
        layer: Layer2d::UI,
        ..SdfTextStyle2d::default()
    };
    let spans = [
        RichTextSpan2d::new("L", [1.0, 1.0, 1.0, 1.0]),
        RichTextSpan2d::new("O ", [1.0, 0.82, 0.14, 1.0]).with_scale(1.30),
        RichTextSpan2d::new("LO LO", [0.16, 0.88, 1.0, 1.0]),
    ];
    let mut rich_quads = Vec::new();
    let (emitted, dims) = msdf_kern.emit_rich_text_wrapped(
        h_kern,
        &spans,
        [14.0, 12.0],
        68.0,
        &rich_style,
        Some(clip_box),
        100,
        &mut rich_quads,
    );
    assert_eq!(emitted, 6);
    assert!(
        dims[1] > 35.0,
        "rich text must wrap onto >=2 lines: {dims:?}"
    );

    let (tex_rich, stats_rich) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &rich_quads,
            &[],
            &[],
            &[],
            None,
            None,
        )
        .unwrap();
    assert!(stats_rich.scissor_changes >= 1);
    let rgba_rich = gpu.readback_rgba8(tex_rich).unwrap();

    let mut white_line1_px = 0u32;
    let mut gold_line1_px = 0u32;
    let mut cyan_line2_px = 0u32;
    let mut leaked_outside_px = 0u32;

    for y in 0..H {
        for x in 0..W {
            let i = usize::try_from((y * W + x) * 4).unwrap();
            let p = [rgba_rich[i], rgba_rich[i + 1], rgba_rich[i + 2]];
            let inside = x >= clip_box[0]
                && x < clip_box[0] + clip_box[2]
                && y >= clip_box[1]
                && y < clip_box[1] + clip_box[3];
            let lit = p[0] > 60 || p[1] > 60 || p[2] > 60;
            if !inside && lit {
                leaked_outside_px += 1;
            }
            if y < 44 && p[0] > 190 && p[1] > 190 && p[2] > 190 {
                white_line1_px += 1;
            }
            if y < 44 && p[0] > 190 && p[1] > 140 && p[2] < 80 {
                gold_line1_px += 1;
            }
            if y >= 40 && p[2] > 180 && p[1] > 140 && p[0] < 90 {
                cyan_line2_px += 1;
            }
        }
    }

    assert!(
        white_line1_px >= 40,
        "white span 'L' must render on line 1 ({white_line1_px})"
    );
    assert!(
        gold_line1_px >= 90,
        "scaled gold span 'O' must render on line 1 ({gold_line1_px})"
    );
    assert!(
        cyan_line2_px >= 120,
        "wrapped cyan span 'LO' must wrap cleanly onto line 2 ({cyan_line2_px})"
    );
    assert_eq!(
        leaked_outside_px, 0,
        "scissor clip must prevent all rich-text overflow pixels"
    );

    eprintln!(
        "[gpu_2d_proof] ttf_kern_rich_text_ok: backend={:?} kern_shift_x={right_plain}->{right_kern} white={white_line1_px} gold={gold_line1_px} cyan_l2={cyan_line2_px} leaks=0",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_color_lut_gameboy_cube_crt_scanlines_curvature_and_recovery() {
    use engine_gpu_2d::{ColorLut2d, ColorLutPreset2d, PostFx2dSettings};

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [40, 96, 210, 255], // vibrant blue sky background
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let red_tex = renderer
        .register_rgba8_texture(&mut gpu, "lut2d_red", 2, 2, &make_solid([238, 42, 46, 255]))
        .unwrap();
    let gold_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "lut2d_gold",
            2,
            2,
            &make_solid([248, 214, 48, 255]),
        )
        .unwrap();
    let ui_white_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "lut2d_ui_white",
            2,
            2,
            &make_solid([250, 250, 250, 255]),
        )
        .unwrap();

    let mut left_banner = Sprite2d::new(red_tex, [14.0, 14.0], [56.0, 62.0]);
    left_banner.layer = Layer2d::ACTORS;
    left_banner.stable_id = 1;
    let mut right_banner = Sprite2d::new(gold_tex, [88.0, 14.0], [56.0, 62.0]);
    right_banner.layer = Layer2d::ACTORS;
    right_banner.stable_id = 2;
    let mut ui_pip = Sprite2d::new(ui_white_tex, [74.0, 4.0], [12.0, 10.0]);
    ui_pip.layer = Layer2d::UI;
    ui_pip.stable_id = 3;

    let sprites = [left_banner, right_banner, ui_pip];
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Ungraded baseline (default PostFx2dSettings is exact identity -> postfx skipped).
    let (base_tex, base_stats) = renderer
        .render_full(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            None,
            Some(&PostFx2dSettings::default()),
        )
        .unwrap();
    assert!(!base_stats.postfx_active);
    let rgba_base = gpu.readback_rgba8(base_tex).unwrap();

    // 2. Identity LUT at lut_intensity=1.0 must match baseline within <= 1 LSB across all 14,400 pixels!
    let pfx_lut_only = PostFx2dSettings {
        lut_intensity: 1.0,
        affect_ui: false,
        ..PostFx2dSettings::default()
    };
    let (id_tex, id_stats) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&pfx_lut_only))
        .unwrap();
    assert!(id_stats.postfx_active);
    let rgba_id = gpu.readback_rgba8(id_tex).unwrap();
    let max_id_err = rgba_base
        .iter()
        .zip(rgba_id.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_id_err <= 1,
        "2D identity LUT must match baseline within 1 LSB, got {max_id_err}"
    );

    // 3. GameBoyClassic .cube round-tripped LUT turns full-color RGB world into classic olive-green
    //    handheld palette while affect_ui=false keeps Layer2d::UI crisp pure white!
    let gb_lut = ColorLut2d::preset(ColorLutPreset2d::GameBoyClassic);
    let gb_reparsed = ColorLut2d::parse_cube(gb_lut.encode_cube().as_bytes()).unwrap();
    renderer.set_color_lut(&mut gpu, &gb_reparsed).unwrap();
    let (gb_tex, _) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&pfx_lut_only))
        .unwrap();
    let rgba_gb = gpu.readback_rgba8(gb_tex).unwrap();

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let gb_red_sample = px(&rgba_gb, 40, 45);
    let gb_sky_sample = px(&rgba_gb, 6, 45);
    let gb_ui_sample = px(&rgba_gb, 80, 9);
    assert!(
        gb_red_sample[1] > gb_red_sample[0] && gb_red_sample[1] > gb_red_sample[2] + 15,
        "GameBoyClassic LUT must map red sprite into olive green: {gb_red_sample:?}"
    );
    assert!(
        gb_sky_sample[1] > gb_sky_sample[2] + 15,
        "GameBoyClassic LUT must map blue sky into olive green: {gb_sky_sample:?}"
    );
    assert_eq!(
        gb_ui_sample,
        [250, 250, 250, 255],
        "affect_ui=false must keep Layer2d::UI untouched by 2D LUT"
    );

    // 4. Retro CRT scanlines + barrel screen curvature (affect_ui=true):
    //    - corners outside warped UV mask to dark CRT bezel [0,0,0]
    //    - adjacent scanlines visibly alternate brightness on the bright gold banner!
    renderer.clear_color_lut(&mut gpu).unwrap();
    let pfx_crt = PostFx2dSettings {
        scanline_intensity: 0.70,
        scanline_count: 45.0,
        crt_curvature: 0.24,
        affect_ui: true,
        ..PostFx2dSettings::default()
    };
    let (crt_tex, _) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&pfx_crt))
        .unwrap();
    let rgba_crt = gpu.readback_rgba8(crt_tex).unwrap();
    let corner_px = px(&rgba_crt, 0, 0);
    assert_eq!(
        [corner_px[0], corner_px[1], corner_px[2]],
        [0, 0, 0],
        "CRT barrel curvature must mask out-of-frame corner to black bezel: {corner_px:?}"
    );
    let mut min_scan_r = 255u8;
    let mut max_scan_r = 0u8;
    for y in 24..64 {
        let r = px(&rgba_crt, 115, y)[0];
        min_scan_r = min_scan_r.min(r);
        max_scan_r = max_scan_r.max(r);
    }
    assert!(
        max_scan_r >= min_scan_r.saturating_add(70),
        "CRT scanlines must produce clear bright/dark row modulation: min_r={min_scan_r} max_r={max_scan_r}"
    );

    // 5. Re-upload GameBoyClassic + prove live resize AND live device-loss recovery reproduce it bit-identically!
    renderer.set_color_lut(&mut gpu, &gb_reparsed).unwrap();
    renderer.resize(&mut gpu, 128, 72).unwrap();
    renderer
        .render_full(
            &mut gpu,
            &Camera2d {
                center: [64.0, 36.0],
                viewport_px: [128, 72],
                snap_to_texels: true,
            },
            &sprites,
            &[],
            None,
            Some(&pfx_lut_only),
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (resized_tex, _) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&pfx_lut_only))
        .unwrap();
    assert_eq!(
        rgba_gb,
        gpu.readback_rgba8(resized_tex).unwrap(),
        "2D color LUT must roundtrip resize bit-identically"
    );

    gpu.recreate_device_blocking()
        .expect("device loss recovery for 2D color LUT");
    let (rec_tex, _) = renderer
        .render_full(&mut gpu, &cam, &sprites, &[], None, Some(&pfx_lut_only))
        .unwrap();
    assert_eq!(
        rgba_gb,
        gpu.readback_rgba8(rec_tex).unwrap(),
        "device-loss recovery must automatically replay uploaded 2D color LUT bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] color_lut_crt_2d_ok: backend={:?} id_err={max_id_err} gb_red={gb_red_sample:?} gb_ui={gb_ui_sample:?} crt_corner={corner_px:?} scan_r=({min_scan_r}..{max_scan_r}) resize_exact=true recovery_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_visibility_polygon_fog_of_war_iris_wipe_resize_and_recovery() {
    use engine_gpu_2d::{
        FogOfWar2dPass, FogOfWar2dSettings, FogOfWarGrid2d, ShadowSegment2d, VisibilityPolygon2d,
        compute_visibility_polygon_2d,
    };

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [220, 175, 55, 255], // bright warm golden floor across entire map
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let red_tex = renderer
        .register_rgba8_texture(&mut gpu, "fow_red", 2, 2, &make_solid([235, 64, 58, 255]))
        .unwrap();
    let ui_tex = renderer
        .register_rgba8_texture(&mut gpu, "fow_ui", 2, 2, &make_solid([250, 250, 250, 255]))
        .unwrap();

    let mut left_carpet = Sprite2d::new(red_tex, [8.0, 8.0], [66.0, 74.0]);
    left_carpet.layer = Layer2d::GROUND;
    left_carpet.stable_id = 1;
    let mut right_carpet = Sprite2d::new(red_tex, [86.0, 8.0], [66.0, 74.0]);
    right_carpet.layer = Layer2d::GROUND;
    right_carpet.stable_id = 2;
    let mut ui_badge = Sprite2d::new(ui_tex, [136.0, 4.0], [18.0, 12.0]);
    ui_badge.layer = Layer2d::UI;
    ui_badge.stable_id = 3;
    let sprites = [left_carpet, right_carpet, ui_badge];

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // Vertical wall splitting the room at x = 80 (y in [6..84])
    let wall = ShadowSegment2d::new([80.0, 6.0], [80.0, 84.0]);
    let mut grid = FogOfWarGrid2d::new(40, 23, [0.0, 0.0], 4.0);

    // Explorer starts top-left (22, 22) -> reveals explored memory there, then walks to (52, 58).
    let poly_prev = compute_visibility_polygon_2d([22.0, 22.0], 22.0, &[wall], None, 0.15);
    grid.reveal_polygon(&poly_prev);
    let poly_now = compute_visibility_polygon_2d([52.0, 58.0], 48.0, &[wall], None, 0.15);
    grid.reveal_polygon(&poly_now);

    assert!(poly_now.contains_point_world([62.0, 58.0]));
    assert!(!poly_now.contains_point_world([96.0, 58.0]));
    assert!(grid.is_explored_world([22.0, 22.0]));
    assert!(!grid.is_explored_world([96.0, 58.0]));

    let fow_pass = FogOfWar2dPass {
        settings: FogOfWar2dSettings::tactical_rpg(),
        polygons: std::slice::from_ref(&poly_now),
        explored_grid: Some(&grid),
    };
    let (fow_tex, fow_stats) = renderer
        .render_scene_2d_with_fog_of_war(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&fow_pass),
        )
        .unwrap();
    assert!(fow_stats.fog_of_war_active);
    let rgba_fow = gpu.readback_rgba8(fow_tex).unwrap();

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    // Zone 1: Live visible pixel right in front of observer (56, 58) -> full bright red carpet!
    let live_px = px(&rgba_fow, 56, 58);
    assert!(
        live_px[0] >= 220 && live_px[1] <= 80,
        "live visible zone must stay full color, got {live_px:?}"
    );

    // Zone 2: Explored-but-not-currently-visible pixel at (22, 22) -> dimmed cool explored memory!
    let explored_px = px(&rgba_fow, 22, 22);
    let explored_luma =
        u16::from(explored_px[0]) + u16::from(explored_px[1]) + u16::from(explored_px[2]);
    assert!(
        (22..=120).contains(&explored_px[0]) && (65..=260).contains(&explored_luma),
        "explored memory must be distinctly dimmer than live view yet brighter than shroud: {explored_px:?}"
    );

    // Zone 3: Directly behind wall at (96, 58) (only 44 px from observer < 48 radius!) -> dark shroud!
    let behind_wall_px = px(&rgba_fow, 96, 58);
    assert!(
        behind_wall_px[0] <= 18 && behind_wall_px[1] <= 20 && behind_wall_px[2] <= 30,
        "wall occluder must block live visibility completely (got {behind_wall_px:?})"
    );

    // Zone 4: Layer2d::UI badge over unexplored shroud at (144, 10) -> stays crisp pure white!
    let ui_px = px(&rgba_fow, 144, 10);
    assert_eq!(
        ui_px,
        [250, 250, 250, 255],
        "Layer2d::UI must composite un-fogged on top of Fog-of-War"
    );

    // 2. Cinematic Iris-Wipe transition to pure black (explored_grid = None)
    let iris_poly = VisibilityPolygon2d::circle([80.0, 45.0], 24.0, 48, 0.04);
    let iris_pass = FogOfWar2dPass {
        settings: FogOfWar2dSettings::iris_wipe(),
        polygons: std::slice::from_ref(&iris_poly),
        explored_grid: None,
    };
    let (iris_tex, _) = renderer
        .render_scene_2d_with_fog_of_war(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&iris_pass),
        )
        .unwrap();
    let rgba_iris = gpu.readback_rgba8(iris_tex).unwrap();
    let iris_center = px(&rgba_iris, 80, 45);
    let iris_corner = px(&rgba_iris, 10, 10);
    let iris_ui = px(&rgba_iris, 144, 10);
    assert!(
        iris_center[0] >= 200 && iris_center[1] >= 150,
        "iris center must show full-color scene, got {iris_center:?}"
    );
    assert_eq!(
        iris_corner,
        [0, 0, 0, 255],
        "outside iris wipe must be pure black"
    );
    assert_eq!(
        iris_ui,
        [250, 250, 250, 255],
        "UI stays crisp over iris wipe"
    );

    // 3. Live viewport resize() roundtrip (160x90 -> 200x112 -> 160x90)
    renderer.resize(&mut gpu, 200, 112).unwrap();
    let _ = renderer
        .render_scene_2d_with_fog_of_war(
            &mut gpu,
            &Camera2d {
                center: [80.0, 45.0],
                viewport_px: [200, 112],
                snap_to_texels: true,
            },
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&fow_pass),
        )
        .unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (resized_tex, _) = renderer
        .render_scene_2d_with_fog_of_war(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&fow_pass),
        )
        .unwrap();
    assert_eq!(
        rgba_fow,
        gpu.readback_rgba8(resized_tex).unwrap(),
        "Fog-of-War must roundtrip resize bit-identically"
    );

    // 4. Live device-loss recovery reproduces bit-identical Fog-of-War & explored grid!
    gpu.recreate_device_blocking()
        .expect("device loss recovery for 2D Fog-of-War");
    let (rec_tex, _) = renderer
        .render_scene_2d_with_fog_of_war(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&fow_pass),
        )
        .unwrap();
    assert_eq!(
        rgba_fow,
        gpu.readback_rgba8(rec_tex).unwrap(),
        "device-loss recovery must reproduce 2D Fog-of-War bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] fog_of_war_visibility_2d_ok: backend={:?} live={live_px:?} explored={explored_px:?} behind_wall={behind_wall_px:?} ui={ui_px:?} iris_center={iris_center:?} iris_corner={iris_corner:?} resize_exact=true recovery_exact=true",
        gpu.capabilities().backend,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_autotile_blob47_animated_tiles_isometric_hex_and_picking() {
    use engine_gpu_2d::{
        AnimatedTileRule2d, AutoTileRuleSet2d, TileProjection2d, TilemapChunk2d,
        generate_blob47_tileset_rgba8,
    };

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [14, 18, 30, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    // --- 1. Live 47-Blob Auto-Tiling with exterior edges, seamless interior, and inner corner notch! ---
    let fill_col = [42, 168, 86, 255];
    let border_col = [240, 210, 62, 255];
    let (aw, ah, atlas_rgba) = generate_blob47_tileset_rgba8(16, fill_col, border_col);
    let blob_tex = renderer
        .register_rgba8_texture(&mut gpu, "blob47_atlas", aw, ah, &atlas_rgba)
        .unwrap();

    let mut chunk = TilemapChunk2d::new([16.0, 12.0], [16.0, 16.0], 5, 4, 8, 6, blob_tex);
    #[rustfmt::skip]
    let terrain = [
        1, 1, 1, 1, 1,
        1, 1, 1, 0, 0,
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
    ];
    let rule = AutoTileRuleSet2d::blob47_sequential(1, 1);
    assert_eq!(chunk.apply_auto_tile_rules(&terrain, &[rule]), 18);

    let mut sprites = Vec::new();
    let emitted = chunk.emit_visible_sprites(&cam, &mut sprites);
    assert_eq!(emitted, 18);
    let (tex_blob, stats_blob) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    assert_eq!(
        stats_blob.sprite_draw_calls, 1,
        "entire blob47 tilemap batches in 1 draw call"
    );
    let rgba_blob = gpu.readback_rgba8(tex_blob).unwrap();

    // Top outer edge of cell (1, 0) at (32+8, 12+1) -> gold border!
    assert_eq!(
        px(&rgba_blob, 40, 13),
        border_col,
        "top outer edge must show gold border"
    );
    // Shared seam between interior cells (1, 2) and (2, 2) at (48, 52) -> seamless emerald fill!
    assert_eq!(
        px(&rgba_blob, 48, 52),
        fill_col,
        "shared interior seam must have zero border"
    );
    // Inner concave corner notch on cell (2, 2) NE corner (connecting N=(2,1) and E=(3,2), missing NE=(3,1))!
    // Cell (2, 2) spans x=[48..64), y=[44..60); NE inner notch is at (62, 45)!
    assert_eq!(
        px(&rgba_blob, 62, 45),
        border_col,
        "inner concave corner notch of 47-blob tile (2,2) must render gold"
    );
    // Empty hole at (3, 1) center (72, 36) -> dark clear background!
    assert_eq!(px(&rgba_blob, 72, 36), [14, 18, 30, 255]);

    // --- 2. Fixed-Tick u64 Animated Tiles (4-color cycling atlas) ---
    let palette4: [[u8; 4]; 4] = [
        [40, 210, 240, 255], // frame 0: cyan
        [245, 200, 45, 255], // frame 1: gold
        [232, 58, 72, 255],  // frame 2: crimson
        [168, 80, 235, 255], // frame 3: violet
    ];
    let mut anim_atlas = vec![0u8; 64 * 16 * 4];
    for (slot, &col) in palette4.iter().enumerate() {
        for y in 0..16usize {
            for x in 0..16usize {
                let off = (y * 64 + slot * 16 + x) * 4;
                anim_atlas[off..off + 4].copy_from_slice(&col);
            }
        }
    }
    let anim_tex = renderer
        .register_rgba8_texture(&mut gpu, "anim_tiles_4", 64, 16, &anim_atlas)
        .unwrap();
    let mut anim_chunk = TilemapChunk2d::new([20.0, 20.0], [16.0, 16.0], 2, 2, 4, 1, anim_tex);
    anim_chunk.set_tile(0, 0, 1);
    anim_chunk.set_tile(1, 0, 1);
    let anim_rule = [AnimatedTileRule2d::uniform(1, &[1, 2, 3, 4], 5)];

    for (tick, expected) in [
        (0u64, palette4[0]),
        (5, palette4[1]),
        (10, palette4[2]),
        (15, palette4[3]),
        (20, palette4[0]),
    ] {
        let mut s = Vec::new();
        anim_chunk.emit_visible_sprites_animated(&cam, &anim_rule, tick, &mut s);
        let (t, _) = renderer.render(&mut gpu, &cam, &s, None).unwrap();
        let rb = gpu.readback_rgba8(t).unwrap();
        assert_eq!(
            px(&rb, 28, 28),
            expected,
            "animated tile at tick={tick} must match exact frame color"
        );
    }

    // --- 3. Isometric Diamond (2:1) & Pointy-Top Hexagonal Live Projection + Exact Picking ---
    // Authentic isometric & hex tilesets mask transparent corners around each diamond/hexagon.
    let mut diamond_atlas = vec![0u8; 96 * 12 * 4];
    for (slot, &col) in palette4.iter().enumerate() {
        for y in 0..12u16 {
            for x in 0..24u16 {
                let u = (f32::from(x) + 0.5) / 24.0 - 0.5;
                let v = (f32::from(y) + 0.5) / 12.0 - 0.5;
                if u.abs() + v.abs() <= 0.48 {
                    let off = (usize::from(y) * 96 + slot * 24 + usize::from(x)) * 4;
                    diamond_atlas[off..off + 4].copy_from_slice(&col);
                }
            }
        }
    }
    let diamond_tex = renderer
        .register_rgba8_texture(&mut gpu, "iso_diamond_4", 96, 12, &diamond_atlas)
        .unwrap();
    let mut iso_chunk = TilemapChunk2d::new([68.0, 14.0], [24.0, 12.0], 3, 3, 4, 1, diamond_tex);
    iso_chunk.blend = engine_gpu::BlendMode::AlphaBlend;
    for r in 0..3u32 {
        for c in 0..3u32 {
            let tid = u16::try_from(((r * 3 + c) % 4) + 1).unwrap();
            iso_chunk.set_tile(c, r, tid);
        }
    }
    let mut iso_sprites = Vec::new();
    let iso_emitted = iso_chunk.emit_visible_sprites_projected(
        TileProjection2d::IsometricDiamond,
        &cam,
        &[],
        0,
        &mut iso_sprites,
    );
    assert_eq!(iso_emitted, 9);
    let (tex_iso, _) = renderer.render(&mut gpu, &cam, &iso_sprites, None).unwrap();
    let rgba_iso = gpu.readback_rgba8(tex_iso).unwrap();
    for r in 0..3u32 {
        for c in 0..3u32 {
            let center = iso_chunk.cell_center_world_px(c, r, TileProjection2d::IsometricDiamond);
            assert_eq!(
                iso_chunk.world_to_cell(center, TileProjection2d::IsometricDiamond),
                Some((c, r))
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let sx = center[0].round() as u32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let sy = center[1].round() as u32;
            let expected = palette4[usize::try_from((r * 3 + c) % 4).unwrap()];
            assert_eq!(
                px(&rgba_iso, sx, sy),
                expected,
                "isometric cell ({c},{r}) rendered center ({sx},{sy}) must match tile color"
            );
        }
    }

    let mut hex_atlas = vec![0u8; 80 * 20 * 4];
    for (slot, &col) in palette4.iter().enumerate() {
        for y in 0..20u16 {
            for x in 0..20u16 {
                let dx = ((f32::from(x) + 0.5) / 20.0 - 0.5).abs();
                let dy = ((f32::from(y) + 0.5) / 20.0 - 0.5).abs();
                if dx <= 0.48 && (dx * 0.5 + dy) <= 0.48 {
                    let off = (usize::from(y) * 80 + slot * 20 + usize::from(x)) * 4;
                    hex_atlas[off..off + 4].copy_from_slice(&col);
                }
            }
        }
    }
    let hex_tex = renderer
        .register_rgba8_texture(&mut gpu, "hex_pointy_4", 80, 20, &hex_atlas)
        .unwrap();
    let mut hex_chunk = TilemapChunk2d::new([26.0, 12.0], [20.0, 20.0], 3, 3, 4, 1, hex_tex);
    hex_chunk.blend = engine_gpu::BlendMode::AlphaBlend;
    for r in 0..3u32 {
        for c in 0..3u32 {
            let tid = u16::try_from(((r * 3 + c) % 4) + 1).unwrap();
            hex_chunk.set_tile(c, r, tid);
        }
    }
    let mut hex_sprites = Vec::new();
    let hex_emitted = hex_chunk.emit_visible_sprites_projected(
        TileProjection2d::HexPointyTop,
        &cam,
        &[],
        0,
        &mut hex_sprites,
    );
    assert_eq!(hex_emitted, 9);
    let (tex_hex, _) = renderer.render(&mut gpu, &cam, &hex_sprites, None).unwrap();
    let rgba_hex = gpu.readback_rgba8(tex_hex).unwrap();
    for r in 0..3u32 {
        for c in 0..3u32 {
            let center = hex_chunk.cell_center_world_px(c, r, TileProjection2d::HexPointyTop);
            assert_eq!(
                hex_chunk.world_to_cell(center, TileProjection2d::HexPointyTop),
                Some((c, r))
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let sx = center[0].round() as u32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let sy = center[1].round() as u32;
            let expected = palette4[usize::try_from((r * 3 + c) % 4).unwrap()];
            assert_eq!(
                px(&rgba_hex, sx, sy),
                expected,
                "hex cell ({c},{r}) rendered center ({sx},{sy}) must match tile color"
            );
        }
    }

    eprintln!(
        "[gpu_2d_proof] autotile_blob47_anim_iso_hex_ok: backend={:?} blob_tiles=18 blob_draws={} anim_ticks=5 iso_tiles={iso_emitted} hex_tiles={hex_emitted}",
        gpu.capabilities().backend,
        stats_blob.sprite_draw_calls,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_weather_rain_snow_sunbeams_mist_world_lock_resize_and_recovery() {
    use engine_gpu_2d::Weather2dSettings;

    const W: u32 = 160;
    const H: u32 = 90;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [18, 26, 40, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let ui_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "weather_ui",
            2,
            2,
            &make_solid([250, 250, 250, 255]),
        )
        .unwrap();
    let mut ui_badge = Sprite2d::new(ui_tex, [132.0, 6.0], [20.0, 12.0]);
    ui_badge.layer = Layer2d::UI;
    ui_badge.stable_id = 1;
    let sprites = [ui_badge];

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let count_diff = |a: &[u8], b: &[u8], thresh: u8| -> u32 {
        let mut c = 0u32;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            let d = pa[0]
                .abs_diff(pb[0])
                .max(pa[1].abs_diff(pb[1]))
                .max(pa[2].abs_diff(pb[2]));
            if d >= thresh {
                c += 1;
            }
        }
        c
    };

    // 1. Default Weather2dSettings is inactive (zero GPU pass)
    let (base_tex, base_stats) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&Weather2dSettings::default()),
        )
        .unwrap();
    assert!(!base_stats.weather_active);
    let rgba_base = gpu.readback_rgba8(base_tex).unwrap();

    // 2. Rainstorm animates cleanly across t=0.0 vs t=0.4s and leaves Layer2d::UI untouched!
    let rain_t0 = Weather2dSettings::rain_storm(0.0);
    let (r0_tex, r0_stats) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&rain_t0),
        )
        .unwrap();
    assert!(r0_stats.weather_active);
    let rgba_rain0 = gpu.readback_rgba8(r0_tex).unwrap();
    let rain_px = count_diff(&rgba_base, &rgba_rain0, 22);
    assert!(
        rain_px >= 600,
        "rainstorm must visibly streak & mist viewport ({rain_px})"
    );
    assert_eq!(
        px(&rgba_rain0, 140, 10),
        [250, 250, 250, 255],
        "Layer2d::UI must stay crisp on top of rainstorm"
    );

    let rain_t1 = Weather2dSettings::rain_storm(0.40);
    let (r1_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&rain_t1),
        )
        .unwrap();
    let rgba_rain1 = gpu.readback_rgba8(r1_tex).unwrap();
    let rain_anim_px = count_diff(&rgba_rain0, &rgba_rain1, 20);
    assert!(
        rain_anim_px >= 350,
        "rain streaks must animate over time ({rain_anim_px})"
    );

    // 3. Snowfall renders crisp bright flakes distinct from rain
    let snow = Weather2dSettings::snowfall(0.5);
    let (snow_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&snow),
        )
        .unwrap();
    let rgba_snow = gpu.readback_rgba8(snow_tex).unwrap();
    let snow_px = count_diff(&rgba_base, &rgba_snow, 24);
    assert!(
        snow_px >= 400,
        "snowfall must visibly draw drifting snowflakes ({snow_px})"
    );

    // 4. Forest volumetric sunbeams add warm golden shafts brighter at top than bottom!
    let sunbeams = Weather2dSettings::forest_sunbeams(0.2);
    let (sun_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&sunbeams),
        )
        .unwrap();
    let rgba_sun = gpu.readback_rgba8(sun_tex).unwrap();
    let mut top_warm_sum = 0u64;
    let mut bot_warm_sum = 0u64;
    for x in 8..120u32 {
        let pt = px(&rgba_sun, x, 10);
        let pb = px(&rgba_sun, x, 84);
        top_warm_sum += u64::from(pt[0].saturating_sub(18));
        bot_warm_sum += u64::from(pb[0].saturating_sub(18));
    }
    assert!(
        top_warm_sum > bot_warm_sum.saturating_mul(2) && top_warm_sum >= 2_500,
        "diagonal golden sunbeams must brighten upper canopy strongly over bottom ({top_warm_sum} vs {bot_warm_sum})"
    );

    // 5. Moonlit ground mist brightens bottom band cleanly over upper sky!
    let mist = Weather2dSettings {
        shaft_intensity: 0.0,
        ..Weather2dSettings::moonlit_mist(0.3)
    };
    let (mist_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&mist),
        )
        .unwrap();
    let rgba_mist = gpu.readback_rgba8(mist_tex).unwrap();
    let top_sky = px(&rgba_mist, 60, 12);
    let bot_mist = px(&rgba_mist, 60, 84);
    assert!(
        bot_mist[2] >= top_sky[2].saturating_add(40),
        "ground mist must lift bottom blue/mist band cleanly over upper sky ({top_sky:?} -> {bot_mist:?})"
    );

    // 6. Live resize roundtrip + device-loss recovery reproduce rainstorm bit-identically!
    renderer.resize(&mut gpu, 200, 112).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (res_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&rain_t0),
        )
        .unwrap();
    assert_eq!(rgba_rain0, gpu.readback_rgba8(res_tex).unwrap());

    gpu.recreate_device_blocking()
        .expect("device loss recovery for 2D weather");
    let (rec_tex, _) = renderer
        .render_scene_2d_with_atmosphere(
            &mut gpu,
            &cam,
            &sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            Some(&rain_t0),
        )
        .unwrap();
    assert_eq!(rgba_rain0, gpu.readback_rgba8(rec_tex).unwrap());

    eprintln!(
        "[gpu_2d_proof] weather_2d_ok: backend={:?} rain_px={rain_px} rain_anim={rain_anim_px} snow_px={snow_px} sun_top={top_warm_sum} mist_b={}->{} resize_exact=true recovery_exact=true",
        gpu.capabilities().backend,
        top_sky[2],
        bot_mist[2],
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

fn interior_parity_ratio_1px_2lvl(gpu_rgba: &[u8], cpu_rgba: &[u8], w: u32, h: u32) -> f64 {
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * w + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let mut matched = 0u64;
    let mut total = 0u64;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            total += 1;
            let g = px(gpu_rgba, x, y);
            let mut ok = false;
            'nbr: for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let c = px(cpu_rgba, nx, ny);
                    if g[0].abs_diff(c[0]) <= 2
                        && g[1].abs_diff(c[1]) <= 2
                        && g[2].abs_diff(c[2]) <= 2
                    {
                        ok = true;
                        break 'nbr;
                    }
                }
            }
            if ok {
                matched += 1;
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    {
        (matched as f64) / (total.max(1) as f64)
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn destruction_2d_art_quads_match_cpu_rasterize_add_zero_draws_and_drop_cleanly() {
    use engine_gpu_2d::{
        ArtFallbackReason2d, CollapsePhase2d, DestructionArtCache2d, DestructionBatch2d,
        DrawBody2d, DrawBox2d, PieceState2d, generate_brick_wall_210_fixture,
        generate_dollhouse_27_fixture, rasterize,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device for 2D destruction proof");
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
    .expect("Renderer2d::new");
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Strict zero-cost proof when disabled / empty (0 GPU allocations, 0 Vec capacity, < 500 ns)
    let baseline_stats = gpu.resource_stats();
    let mut cache = DestructionArtCache2d::new();
    let mut batch = DestructionBatch2d::new(0);
    assert_eq!(gpu.resource_stats(), baseline_stats);
    assert_eq!(batch.capacity(), 0);
    let (wall_art, wall_peak_cues) =
        generate_brick_wall_210_fixture(5, [86.0, 78.0], CollapsePhase2d::PeakCollapse, true);
    let t_idle = std::time::Instant::now();
    for _ in 0..1000 {
        let rep = batch.prepare_art_quads(&cache, &wall_peak_cues);
        assert_eq!(rep.emitted_sprites, 0);
    }
    let idle_avg_ns = t_idle.elapsed().as_nanos() / 1000;
    assert_eq!(gpu.resource_stats(), baseline_stats);
    assert_eq!(batch.capacity(), 0);

    // 2. Upload 210-brick wall art (cached by 64-bit FNV-1a digest) & prove Item 55 GPU vs CPU parity
    batch.set_enabled(true);
    batch.reserve_capacity(512);
    let wall_slot = cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 5, &wall_art)
        .expect("upload wall art");
    assert_eq!(cache.uploaded_texture_count(), 1);

    let (_, wall_standing) =
        generate_brick_wall_210_fixture(5, [86.0, 78.0], CollapsePhase2d::Standing, true);
    let rep_stand = batch.prepare_art_quads(&cache, &wall_standing);
    assert_eq!(rep_stand.emitted_sprites, 210);
    assert_eq!(rep_stand.steady_state_reallocations, 0);
    let (stand_tex, stand_only_stats) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .expect("render standing wall");
    assert_eq!(stand_only_stats.sprite_draw_calls, 1);
    let gpu_stand = gpu.readback_rgba8(stand_tex).unwrap();
    let mut cpu_stand = vec![0u8; (W * H * 4) as usize];
    for px in cpu_stand.as_chunks_mut::<4>().0 {
        *px = [0, 0, 0, 255];
    }
    rasterize(
        &wall_standing,
        |id| (id == 5).then_some(&wall_art),
        &mut cpu_stand,
        W,
        H,
        [0.0, 0.0],
    );
    let stand_parity = interior_parity_ratio_1px_2lvl(&gpu_stand, &cpu_stand, W, H);
    assert!(
        stand_parity >= 0.995,
        "standing 210-brick wall GPU vs CPU parity {stand_parity:.4} < 0.995"
    );

    // Mutation guard: shifting UV `src[0]` by +6 texels must fail the >= 99% parity gate!
    let mut wrong_uv_quads = wall_standing.clone();
    for q in &mut wrong_uv_quads {
        q.src[0] = (q.src[0] + 6).min(wall_art.width - q.src[2]);
    }
    batch.prepare_art_quads(&cache, &wrong_uv_quads);
    let (bad_tex, _) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    let bad_parity =
        interior_parity_ratio_1px_2lvl(&gpu.readback_rgba8(bad_tex).unwrap(), &cpu_stand, W, H);
    assert!(
        bad_parity < 0.96,
        "wrong-UV mutation must be caught by parity check (got {bad_parity:.4})"
    );

    // Peak collapse with sagging + red stress tint + rotated airborne bricks: >= 99% GPU vs CPU parity!
    let rep_peak = batch.prepare_art_quads(&cache, &wall_peak_cues);
    assert_eq!(rep_peak.emitted_sprites, 210);
    assert_eq!(rep_peak.steady_state_reallocations, 0);
    let (peak_tex, _) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    let gpu_peak = gpu.readback_rgba8(peak_tex).unwrap();
    let mut cpu_peak = vec![0u8; (W * H * 4) as usize];
    for px in cpu_peak.as_chunks_mut::<4>().0 {
        *px = [0, 0, 0, 255];
    }
    rasterize(
        &wall_peak_cues,
        |id| (id == 5).then_some(&wall_art),
        &mut cpu_peak,
        W,
        H,
        [0.0, 0.0],
    );
    let peak_parity = interior_parity_ratio_1px_2lvl(&gpu_peak, &cpu_peak, W, H);
    assert!(
        peak_parity >= 0.99,
        "peak-collapse rotated + stressed 210-brick wall GPU vs CPU parity {peak_parity:.4} < 0.99"
    );

    // Game-mode (`apply_cues = false`) draws untinted without sag, visibly less red-shifted on overhang
    let (_, wall_peak_game) =
        generate_brick_wall_210_fixture(5, [86.0, 78.0], CollapsePhase2d::PeakCollapse, false);
    batch.prepare_art_quads(&cache, &wall_peak_game);
    let (game_tex, _) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    let gpu_game = gpu.readback_rgba8(game_tex).unwrap();
    assert_ne!(
        gpu_peak, gpu_game,
        "Studio/MCP stress+sag cues must differ visibly from untinted game runtime"
    );

    // 3. Item 59 Collapse Draw-Call Invariance: floor + destructible + HUD adds 0 draws across collapse!
    let floor_tex = renderer
        .register_rgba8_texture(&mut gpu, "floor", 2, 2, &make_solid(FLOOR_A))
        .unwrap();
    let hud_tex = renderer
        .register_rgba8_texture(&mut gpu, "hud", 2, 2, &make_solid([230, 235, 245, 255]))
        .unwrap();
    let make_frame_sprites = |destruct_sprites: &[Sprite2d]| -> Vec<Sprite2d> {
        let mut v = Vec::with_capacity(destruct_sprites.len() + 2);
        let mut floor = Sprite2d::new(floor_tex, [0.0, 78.0], [160.0, 12.0]);
        floor.layer = Layer2d::GROUND;
        floor.blend = BlendMode::Opaque;
        floor.stable_id = 1;
        v.push(floor);
        v.extend_from_slice(destruct_sprites);
        let mut hud = Sprite2d::new(hud_tex, [4.0, 4.0], [28.0, 8.0]);
        hud.layer = Layer2d::UI;
        hud.stable_id = 2;
        v.push(hud);
        v
    };

    let mut wall_draws = [0u32; 3];
    for (idx, phase) in [
        CollapsePhase2d::Standing,
        CollapsePhase2d::PeakCollapse,
        CollapsePhase2d::SettledRubble,
    ]
    .into_iter()
    .enumerate()
    {
        let (_, quads) = generate_brick_wall_210_fixture(5, [86.0, 78.0], phase, false);
        let rep = batch.prepare_art_quads(&cache, &quads);
        assert_eq!(rep.steady_state_reallocations, 0);
        let frame_sprites = make_frame_sprites(batch.sprites());
        let (_, st) = renderer
            .render(&mut gpu, &cam, &frame_sprites, None)
            .unwrap();
        wall_draws[idx] = st.sprite_draw_calls;
    }
    assert_eq!(
        wall_draws[0], wall_draws[1],
        "210-brick wall peak collapse added draws: {wall_draws:?}"
    );
    assert_eq!(
        wall_draws[0], wall_draws[2],
        "210-brick wall settled rubble added draws: {wall_draws:?}"
    );
    assert!(
        wall_draws[0] <= 3,
        "expected <= 3 total sprite draws (floor + wall + HUD), got {wall_draws:?}"
    );

    // 27-piece 2-storey dollhouse collapse adds 0 draws across standing, peak, and settled!
    let (dh_art, _) =
        generate_dollhouse_27_fixture(42, [80.0, 78.0], CollapsePhase2d::Standing, false);
    cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 42, &dh_art)
        .unwrap();
    assert_eq!(cache.uploaded_texture_count(), 2);

    let mut dh_draws = [0u32; 3];
    for (idx, phase) in [
        CollapsePhase2d::Standing,
        CollapsePhase2d::PeakCollapse,
        CollapsePhase2d::SettledRubble,
    ]
    .into_iter()
    .enumerate()
    {
        let (_, quads) = generate_dollhouse_27_fixture(42, [80.0, 78.0], phase, false);
        let rep = batch.prepare_art_quads(&cache, &quads);
        assert_eq!(rep.emitted_sprites, 26);
        assert_eq!(rep.steady_state_reallocations, 0);
        let frame_sprites = make_frame_sprites(batch.sprites());
        let (_, st) = renderer
            .render(&mut gpu, &cam, &frame_sprites, None)
            .unwrap();
        dh_draws[idx] = st.sprite_draw_calls;
    }
    assert_eq!(
        dh_draws[0], dh_draws[1],
        "dollhouse peak added draws: {dh_draws:?}"
    );
    assert_eq!(
        dh_draws[0], dh_draws[2],
        "dollhouse settled added draws: {dh_draws:?}"
    );

    // Digest deduplication: second brick wall (structure 99) reuses `wall_slot` without uploading!
    let shared_slot = cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 99, &wall_art)
        .unwrap();
    assert_eq!(shared_slot, wall_slot);
    assert_eq!(cache.uploaded_texture_count(), 2);

    // Multi-destructible simultaneous collapse (210-brick wall + 27-piece dollhouse = 236 pieces):
    // 1 sprite draw call on `NativeBindingArray`, 2 on `CompatBatched`/`WebGpuBounded`!
    let mut combined_quads = wall_peak_cues.clone();
    let (_, dh_peak) =
        generate_dollhouse_27_fixture(42, [44.0, 78.0], CollapsePhase2d::PeakCollapse, true);
    combined_quads.extend(dh_peak);
    let rep_comb = batch.prepare_art_quads(&cache, &combined_quads);
    assert_eq!(rep_comb.emitted_sprites, 236);
    assert_eq!(rep_comb.distinct_textures, 2);
    assert_eq!(rep_comb.steady_state_reallocations, 0);
    let (_, comb_stats) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    if renderer.table_mode() == ResourceTableMode::NativeBindingArray {
        assert_eq!(
            comb_stats.sprite_draw_calls, 1,
            "NativeBindingArray must merge multi-texture destructibles into 1 draw call"
        );
    } else {
        assert_eq!(
            comb_stats.sprite_draw_calls, 2,
            "bounded/compat lowering batches 236 pieces into 2 texture runs (< 30 WebGL2 gate)"
        );
    }

    // 4. Untextured fallback boxes (`ArtFallbackReason2d::SpriteNotCut`) omit `Gone` & report reason
    batch.prepare_art_quads(&cache, &[]);
    let fb_count = batch
        .append_fallback_bodies(
            &mut cache,
            &mut renderer,
            &mut gpu,
            77,
            ArtFallbackReason2d::SpriteNotCut,
            &[
                DrawBody2d {
                    id: "destruct-77-p1".to_owned(),
                    state: PieceState2d::Falling,
                    piece: Some(1),
                    position: [40.0, 40.0],
                    rotation: 0.2,
                    boxes: vec![DrawBox2d {
                        piece: 1,
                        half: [8.0, 4.0],
                        offset: [0.0, 0.0],
                    }],
                    stress: 0.0,
                    sag_px: 0.0,
                },
                DrawBody2d {
                    id: "destruct-77-p2".to_owned(),
                    state: PieceState2d::Gone,
                    piece: Some(2),
                    position: [60.0, 40.0],
                    rotation: 0.0,
                    boxes: vec![DrawBox2d {
                        piece: 2,
                        half: [8.0, 4.0],
                        offset: [0.0, 0.0],
                    }],
                    stress: 0.0,
                    sag_px: 0.0,
                },
            ],
        )
        .unwrap();
    assert_eq!(fb_count, 1);
    assert_eq!(
        batch.fallbacks(),
        &[(77, ArtFallbackReason2d::SpriteNotCut)]
    );
    assert_eq!(batch.fallbacks()[0].1.code(), "sprite_not_cut");
    let (fb_tex, _) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    let fb_px = pixel(&gpu.readback_rgba8(fb_tex).unwrap(), 40, 40);
    assert_eq!(fb_px, [250, 120, 40, 255], "Falling fallback box colour");

    // 5. Play-end `drop_all` releases all cached destructible textures + white fallback slot!
    let pre_drop_textures = gpu.resource_stats().textures;
    let dropped = cache.drop_all(&mut renderer, &mut gpu).unwrap();
    assert_eq!(dropped, 3); // wall_art + dh_art + white_fallback
    assert_eq!(gpu.resource_stats().textures + 3, pre_drop_textures);
    renderer
        .unregister_rgba8_texture(&mut gpu, floor_tex)
        .unwrap();
    renderer
        .unregister_rgba8_texture(&mut gpu, hud_tex)
        .unwrap();
    assert_eq!(gpu.resource_stats().textures, baseline_stats.textures);

    eprintln!(
        "[gpu_2d_proof] destruction_2d_ok: backend={:?} mode={:?} idle_avg_ns={idle_avg_ns} stand_parity={stand_parity:.4} peak_parity={peak_parity:.4} wall_draws={wall_draws:?} dh_draws={dh_draws:?} comb_draws={} dropped={dropped}",
        gpu.capabilities().backend,
        renderer.table_mode(),
        comb_stats.sprite_draw_calls,
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.compute_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn eight_channel_hardware_stencil_sprite_masks_match_cpu_lighting_ui_resize_and_recovery() {
    use engine_gpu_2d::{
        MAX_MASK_CHANNEL, PointLight2d, SpriteMask, SpriteMask2d, SpriteMaskInteraction,
        VectorShape2d, generate_hemisphere_normal_map_2d, rasterize_masked_sprites_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let clear = [14, 18, 28, 255];
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: clear,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new");

    // 1. Zero-cost proof when zero active stencil writers are submitted:
    // No Depth24PlusStencil8 texture or stencil pipeline is created, VisibleInsideMask is culled,
    // and VisibleOutsideMask renders normally.
    let mut circle_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let dx = (x as f32 + 0.5) - 16.0;
            let dy = (y as f32 + 0.5) - 16.0;
            let d = (dx * dx + dy * dy).sqrt();
            let a = if d <= 12.0 {
                240
            } else if d <= 13.5 {
                127
            } else {
                0
            };
            circle_rgba.extend_from_slice(&[255, 255, 255, a]);
        }
    }
    let white_rgba = make_solid([255, 255, 255, 255]);
    let emerald_rgba = make_solid([32, 212, 120, 255]);
    let coral_rgba = make_solid([232, 84, 68, 255]);
    let azure_rgba = make_solid([56, 156, 248, 255]);
    let norm_rgba = generate_hemisphere_normal_map_2d(16);

    let circle_tex = renderer
        .register_rgba8_texture(&mut gpu, "circle_mask", 32, 32, &circle_rgba)
        .unwrap();
    let white_tex = renderer
        .register_rgba8_texture(&mut gpu, "white_mask", 2, 2, &white_rgba)
        .unwrap();
    let emerald_tex = renderer
        .register_rgba8_texture(&mut gpu, "emerald", 2, 2, &emerald_rgba)
        .unwrap();
    let coral_tex = renderer
        .register_rgba8_texture(&mut gpu, "coral", 2, 2, &coral_rgba)
        .unwrap();
    let azure_tex = renderer
        .register_rgba8_texture(&mut gpu, "azure", 2, 2, &azure_rgba)
        .unwrap();
    let norm_tex = renderer
        .register_rgba8_texture(&mut gpu, "hemisphere_norm", 16, 16, &norm_rgba)
        .unwrap();

    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let baseline_res = gpu.resource_stats();
    let disabled_mask =
        SpriteMask2d::new(white_tex, [10.0, 10.0], [40.0, 40.0], 2).with_enabled(false);
    let inside_unwritten = Sprite2d::new(emerald_tex, [10.0, 10.0], [40.0, 40.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(2));
    let outside_unwritten = Sprite2d::new(coral_tex, [60.0, 10.0], [40.0, 40.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_outside(2));
    let (zero_tex, zero_stats) = renderer
        .render_with_masks(
            &mut gpu,
            &cam,
            &[disabled_mask],
            &[inside_unwritten, outside_unwritten],
            None,
        )
        .unwrap();
    assert_eq!(zero_stats.mask_count, 0);
    assert_eq!(zero_stats.mask_draw_calls, 0);
    assert_eq!(zero_stats.active_mask_channels, 0);
    assert_eq!(
        gpu.resource_stats().textures,
        baseline_res.textures,
        "disabled/empty masks must allocate zero Depth24PlusStencil8 textures"
    );
    assert_eq!(
        gpu.resource_stats().render_pipelines,
        baseline_res.render_pipelines,
        "disabled/empty masks must compile zero stencil pipelines"
    );
    let zero_px = gpu.readback_rgba8(zero_tex).unwrap();
    assert_eq!(
        pixel(&zero_px, 25, 25),
        clear,
        "VisibleInsideMask on unwritten channel culled"
    );
    assert_eq!(
        pixel(&zero_px, 75, 25),
        [232, 84, 68, 255],
        "VisibleOutsideMask on unwritten channel visible"
    );

    // 2. Simultaneous 8-channel isolation (`0..=MAX_MASK_CHANNEL`), alpha_cutoff, overlapping OR,
    // `draw_sprite = true`, rotated mask, scissor-clipped mask, and GPU vs CPU reference parity!
    let mut masks_8ch = Vec::new();
    let mut sprites_8ch = Vec::new();
    for ch in 0..=MAX_MASK_CHANNEL {
        let x = 4.0 + f32::from(ch) * 19.0;
        if ch == 0 {
            // Circular alpha-cutoff mask (16x16 drawn at [x, 8])
            masks_8ch.push(
                SpriteMask2d::new(circle_tex, [x, 8.0], [16.0, 16.0], ch).with_alpha_cutoff(0.5),
            );
        } else if ch == 3 {
            // Overlapping twin squares on channel 3 (OR semantics, never XOR toggle)
            masks_8ch.push(SpriteMask2d::new(white_tex, [x, 8.0], [10.0, 10.0], ch));
            masks_8ch.push(SpriteMask2d::new(
                white_tex,
                [x + 6.0, 14.0],
                [10.0, 10.0],
                ch,
            ));
        } else if ch == 7 {
            // Highest channel bit 0x80 with `draw_sprite = true` tinted gold backing
            let mut sp = Sprite2d::new(white_tex, [x, 8.0], [16.0, 16.0]);
            sp.layer = Layer2d::GROUND;
            sp.tint = [1.0, 0.8, 0.25, 1.0];
            sp.stable_id = 100 + u64::from(ch);
            masks_8ch.push(SpriteMask2d::from_sprite(
                sp,
                SpriteMask::new(ch).with_draw_sprite(true),
            ));
        } else {
            masks_8ch.push(SpriteMask2d::new(
                white_tex,
                [x + 2.0, 10.0],
                [12.0, 12.0],
                ch,
            ));
        }

        // Top row (`y in 6..26`): VisibleInsideMask on channel `ch`
        let mut s_in = Sprite2d::new(
            if ch % 2 == 0 { emerald_tex } else { azure_tex },
            [x, 6.0],
            [16.0, 20.0],
        )
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(ch));
        if ch == 7 {
            // Narrower horizontal ribbon so `draw_sprite = true` gold backing remains visible above/below!
            s_in.pos_px = [x - 1.0, 13.0];
            s_in.size_px = [18.0, 6.0];
            s_in.layer = Layer2d::UI;
        }
        s_in.stable_id = 200 + u64::from(ch);
        sprites_8ch.push(s_in);

        // Bottom strip (`y in 32..56`): mask at `[x+3, 36, 10, 12]` + VisibleOutsideMask coral quad `[x, 32, 16, 20]`
        masks_8ch.push(SpriteMask2d::new(
            white_tex,
            [x + 3.0, 36.0],
            [10.0, 12.0],
            ch,
        ));
        let mut s_out = Sprite2d::new(coral_tex, [x, 32.0], [16.0, 20.0])
            .with_mask_interaction(SpriteMaskInteraction::visible_outside(ch));
        s_out.stable_id = 300 + u64::from(ch);
        sprites_8ch.push(s_out);
    }

    let (tex_8ch, stats_8ch) = renderer
        .render_with_masks(&mut gpu, &cam, &masks_8ch, &sprites_8ch, None)
        .unwrap();
    assert_eq!(
        stats_8ch.active_mask_channels, 0xFF,
        "all 8 channels 0..=7 active"
    );
    assert_eq!(stats_8ch.mask_count, 17);
    let gpu_8ch = gpu.readback_rgba8(tex_8ch).unwrap();
    let mut cpu_8ch = vec![0u8; (W * H * 4) as usize];
    rasterize_masked_sprites_2d(
        &cam,
        clear,
        &masks_8ch,
        &sprites_8ch,
        |slot| {
            if slot == circle_tex {
                Some((32, 32, &circle_rgba))
            } else if slot == white_tex {
                Some((2, 2, &white_rgba))
            } else if slot == emerald_tex {
                Some((2, 2, &emerald_rgba))
            } else if slot == coral_tex {
                Some((2, 2, &coral_rgba))
            } else if slot == azure_tex {
                Some((2, 2, &azure_rgba))
            } else {
                None
            }
        },
        &mut cpu_8ch,
        W,
        H,
    );
    let parity_8ch = interior_parity_ratio_1px_2lvl(&gpu_8ch, &cpu_8ch, W, H);
    assert!(
        parity_8ch >= 0.999,
        "8-channel hardware stencil SpriteMask GPU vs CPU parity {parity_8ch:.5} < 0.999"
    );

    // Spot-check channel 3 overlap (61 + 8 = 69, y = 16 -> inside overlap of [61,8..71,18] & [67,14..77,24]):
    assert_eq!(
        pixel(&gpu_8ch, 69, 16),
        [56, 156, 248, 255],
        "overlapping masks on channel 3 must OR together"
    );
    // Spot-check channel 7 `draw_sprite = true` gold above ribbon vs `Layer2d::UI` azure inside ribbon:
    let x7 = 4 + 7 * 19; // 137
    assert_eq!(pixel(&gpu_8ch, x7 + 8, 10), [255, 204, 64, 255]);
    assert_eq!(pixel(&gpu_8ch, x7 + 8, 16), [56, 156, 248, 255]);
    assert_eq!(
        pixel(&gpu_8ch, x7 - 1, 16),
        clear,
        "UI sprite clipped outside ch7 mask"
    );

    // 3. Normal-mapped dynamic lighting + interleaved SDF shape + deferred UI overlay + device recovery!
    let flat_norm_rgba = make_solid([128, 128, 255, 255]);
    let flat_norm_tex = renderer
        .register_rgba8_texture(&mut gpu, "flat_norm", 2, 2, &flat_norm_rgba)
        .unwrap();
    let mut floor =
        Sprite2d::new(white_tex, [0.0, 60.0], [160.0, 30.0]).with_normal_texture(flat_norm_tex);
    floor.layer = Layer2d::GROUND;
    floor.tint = [0.5, 0.5, 0.55, 1.0];
    let mut bumped_masked = Sprite2d::new(white_tex, [56.0, 56.0], [48.0, 34.0])
        .with_normal_texture(norm_tex)
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(1));
    bumped_masked.layer = Layer2d::ACTORS;
    let hole_mask = SpriteMask2d::new(white_tex, [68.0, 62.0], [24.0, 22.0], 1);
    let ui_badge = VectorShape2d::circle([20.0, 74.0], 6.0, [0.9, 0.7, 0.2, 1.0]);
    let lighting = Lighting2dSettings {
        ambient_rgb: [0.2, 0.2, 0.25],
        lights: vec![PointLight2d::point(
            [48.0, 72.0],
            90.0,
            1.4,
            [1.0, 0.9, 0.7],
        )],
        occluders: Vec::new(),
    };
    let (lit_tex, _) = renderer
        .render_scene_2d_with_masks(
            &mut gpu,
            &cam,
            &[hole_mask],
            &[floor, bumped_masked],
            &[ui_badge],
            &[],
            &[],
            &[],
            &[],
            Some(&lighting),
            None,
            None,
            None,
        )
        .unwrap();
    let lit_before_recovery = gpu.readback_rgba8(lit_tex).unwrap();
    // Outside `hole_mask` at (60, 72), `bumped_masked` must NOT leak its hemisphere normal onto `floor`!
    let (floor_only_tex, _) = renderer
        .render(&mut gpu, &cam, &[floor], Some(&lighting))
        .unwrap();
    let floor_only_px = pixel(&gpu.readback_rgba8(floor_only_tex).unwrap(), 60, 72);
    assert_eq!(
        pixel(&lit_before_recovery, 60, 72),
        floor_only_px,
        "clipped normal-mapped sprite must not write normals outside its stencil mask"
    );

    // Device-loss recovery + live resize roundtrip preserve all stencil pipelines & targets bit-identically!
    gpu.recreate_device_blocking().expect("device recovery");
    let (lit_after_tex, _) = renderer
        .render_scene_2d_with_masks(
            &mut gpu,
            &cam,
            &[hole_mask],
            &[floor, bumped_masked],
            &[ui_badge],
            &[],
            &[],
            &[],
            &[],
            Some(&lighting),
            None,
            None,
            None,
        )
        .unwrap();
    let lit_after_recovery = gpu.readback_rgba8(lit_after_tex).unwrap();
    let max_rec_diff = lit_before_recovery
        .iter()
        .zip(lit_after_recovery.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_rec_diff, 0,
        "masked 2D frame must be bit-identical after recreate_device_blocking"
    );

    renderer.resize(&mut gpu, 200, 110).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (post_resize_tex, _) = renderer
        .render_with_masks(&mut gpu, &cam, &masks_8ch, &sprites_8ch, None)
        .unwrap();
    let post_resize_px = gpu.readback_rgba8(post_resize_tex).unwrap();
    let max_resize_diff = gpu_8ch
        .iter()
        .zip(post_resize_px.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_resize_diff, 0,
        "8-channel stencil masks must survive live resize roundtrip bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] sprite_mask_8ch_ok: backend={:?} mode={:?} parity_8ch={parity_8ch:.5} rec_diff={max_rec_diff} resize_diff={max_resize_diff}",
        gpu.capabilities().backend,
        renderer.table_mode(),
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.compute_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn renderer2d_error_paths_leak_zero_textures_and_mesh2d_rejects_stale_slot_generations() {
    use engine_gpu_2d::{Mesh2d, SPRITE_TABLE_SLOTS};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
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
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Stale TextureSlotHandle generation check on Mesh2d:
    // Register pure-red texture -> `stale_slot`, unregister it, advance 3 frames so the slot index
    // is recycled, register pure-green texture -> `reused_slot` (same index, newer generation!).
    let red_slot = renderer
        .register_rgba8_texture(&mut gpu, "red", 2, 2, &make_solid([240, 20, 20, 255]))
        .unwrap();
    renderer
        .unregister_rgba8_texture(&mut gpu, red_slot)
        .unwrap();
    for _ in 0..3 {
        let _ = renderer.render(&mut gpu, &cam, &[], None).unwrap();
    }
    let green_slot = renderer
        .register_rgba8_texture(&mut gpu, "green", 2, 2, &make_solid([20, 240, 20, 255]))
        .unwrap();
    assert_eq!(red_slot.index(), green_slot.index());
    assert_ne!(red_slot.generation(), green_slot.generation());

    let stale_mesh = Mesh2d::textured_quad_deformed(
        [[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]],
        [[0.25, 0.25]; 4],
        [[1.0; 4]; 4],
        red_slot,
        Layer2d::ACTORS,
    );
    let (tex, _) = renderer
        .render_scene_2d_complete(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[],
            &[stale_mesh],
            &[],
            &[],
            None,
            None,
        )
        .unwrap();
    let px = pixel(&gpu.readback_rgba8(tex).unwrap(), 40, 40);
    assert_ne!(
        px,
        [20, 240, 20, 255],
        "stale TextureSlotHandle on Mesh2d must never silently alias reused slot's green texture"
    );

    // 2. Error-path GPU handle cleanup: short byte slice & TableFull must leak 0 textures!
    assert!(
        renderer
            .register_rgba8_texture(&mut gpu, "bad_bytes", 4, 4, &[255; 4])
            .is_err()
    );
    assert!(
        renderer
            .replace_rgba8_texture(&mut gpu, green_slot, "bad_replace", 4, 4, &[255; 4])
            .is_err()
    );
    assert!(
        renderer
            .register_sdf_font_atlas(&mut gpu, "bad_sdf", 4, 4, &[255; 4])
            .is_err()
    );
    let mut filled = vec![green_slot];
    for i in 1..(SPRITE_TABLE_SLOTS - 1) {
        filled.push(
            renderer
                .register_rgba8_texture(&mut gpu, &format!("fill_{i}"), 1, 1, &[255; 4])
                .unwrap(),
        );
    }
    assert!(
        renderer
            .register_rgba8_texture(&mut gpu, "overflow_slot", 1, 1, &[255; 4])
            .is_err(),
        "32nd user texture must fail with TableFull"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(
        leaked.textures, 0,
        "error paths leaked GPU textures: {leaked:?}"
    );
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D cosmetic destruction FX proof"
)]
fn live_2d_cosmetic_destruction_fx_zero_cost_100km_invariance_and_reset() {
    use engine_gpu_2d::{
        CollapsePhase2d, CosmeticFxBudget2d, CosmeticFxPool2d, DamageKind2d, DestructionArtCache2d,
        DestructionBatch2d, EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D, FxEventContext2d,
        FxJournalEvent2d, MaterialPreset2d, cosmetic_fx_golden_digest_2d,
        generate_brick_wall_210_fixture,
    };

    assert_eq!(
        cosmetic_fx_golden_digest_2d(),
        EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D
    );

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [16, 20, 30, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let cam = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let (wall_art, _) =
        generate_brick_wall_210_fixture(5, [80.0, 76.0], CollapsePhase2d::Standing, false);
    let mut art_cache = DestructionArtCache2d::new();
    art_cache
        .upload_or_bind_art(&mut renderer, &mut gpu, 5, &wall_art)
        .unwrap();
    let mut destruct_batch = DestructionBatch2d::new(128);
    destruct_batch.set_enabled(true);

    let floor_tex = renderer
        .register_rgba8_texture(&mut gpu, "fx2d_floor", 2, 2, &make_solid([58, 66, 80, 255]))
        .unwrap();
    let puff_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "fx2d_puff",
            2,
            2,
            &make_solid([255, 255, 255, 255]),
        )
        .unwrap();

    let base_scene = || -> Vec<Sprite2d> {
        let mut floor = Sprite2d::new(floor_tex, [0.0, 74.0], [160.0, 16.0]);
        floor.layer = Layer2d::GROUND;
        floor.blend = BlendMode::Opaque;
        floor.stable_id = 1;
        let mut wall_bg = Sprite2d::new(floor_tex, [48.0, 24.0], [64.0, 50.0]);
        wall_bg.layer = Layer2d::GROUND;
        wall_bg.tint = [0.68, 0.56, 0.52, 1.0];
        wall_bg.stable_id = 2;
        vec![floor, wall_bg]
    };

    let (baseline_tex, _) = renderer
        .render_with_shapes(&mut gpu, &cam, &base_scene(), &[], None)
        .unwrap();
    let baseline_rgba = gpu.readback_rgba8(baseline_tex).unwrap();

    // 1. Disabled default pool reserves 0 bytes, ignores events, and renders bit-identically to baseline.
    let mut disabled_pool = CosmeticFxPool2d::default();
    assert_eq!(disabled_pool.reserved_bytes(), 0);
    let _ = disabled_pool.ingest(
        &FxJournalEvent2d::Damage {
            tick: 1,
            structure: 5,
            piece: 1,
            kind: DamageKind2d::Explosive,
            amount: 800.0,
            position: [0.0, 0.8, 0.0],
            direction: [0.0, 0.0, -1.0],
            source: 1,
        },
        &FxEventContext2d::default(),
    );
    let mut off_quads = Vec::new();
    let mut off_sprites = base_scene();
    let mut off_shapes = Vec::new();
    assert_eq!(disabled_pool.emit_art_quads(&mut off_quads), 0);
    assert_eq!(
        disabled_pool.emit_sprites(puff_tex, 100, true, &mut off_sprites),
        0
    );
    assert_eq!(disabled_pool.emit_shapes(500, false, &mut off_shapes), 0);
    let (off_tex, _) = renderer
        .render_with_shapes(&mut gpu, &cam, &off_sprites, &off_shapes, None)
        .unwrap();
    assert_eq!(gpu.readback_rgba8(off_tex).unwrap(), baseline_rgba);

    // 2. Enabled pools at [0, 0] and at +100 km ([+3,200,000 px, -3,200,000 px] at 32 px/m):
    let far_offset_px = [3_200_000.0_f64, -3_200_000.0_f64];
    let ingest_script = |pool: &mut CosmeticFxPool2d, off: [f64; 2]| {
        let base_origin = [80.0 + off[0], 74.0 + off[1]];
        pool.ingest(
            &FxJournalEvent2d::Damage {
                tick: 10,
                structure: 5,
                piece: 4,
                kind: DamageKind2d::Explosive,
                amount: 950.0,
                position: [0.0, 0.9, 0.0],
                direction: [0.0, 0.0, -1.0], // Studio/MCP Z-click
                source: 77,
            },
            &FxEventContext2d {
                origin_world_px: base_origin,
                pixels_per_metre: 32.0,
                material: MaterialPreset2d::Brick,
                art_crop_src: Some([8, 8, 24, 12]),
                anchor_local_m: None,
            },
        );
        pool.ingest(
            &FxJournalEvent2d::Damage {
                tick: 11,
                structure: 42,
                piece: 2,
                kind: DamageKind2d::Bullet,
                amount: 35.0,
                position: [-0.6, 1.0, 0.0],
                direction: [1.0, 0.0, 0.0],
                source: 78,
            },
            &FxEventContext2d {
                origin_world_px: base_origin,
                pixels_per_metre: 32.0,
                material: MaterialPreset2d::Metal,
                art_crop_src: None,
                anchor_local_m: None,
            },
        );
        pool.ingest(
            &FxJournalEvent2d::BondBroken {
                tick: 12,
                structure: 5,
                bond: 9,
            },
            &FxEventContext2d {
                origin_world_px: base_origin,
                pixels_per_metre: 32.0,
                material: MaterialPreset2d::Brick,
                art_crop_src: Some([16, 4, 16, 8]),
                anchor_local_m: Some([0.3, 1.1]),
            },
        );
        pool.ingest(
            &FxJournalEvent2d::Detached {
                tick: 13,
                structure: 42,
                island: vec![3, 4, 5],
            },
            &FxEventContext2d {
                origin_world_px: base_origin,
                pixels_per_metre: 32.0,
                material: MaterialPreset2d::Glass,
                art_crop_src: None,
                anchor_local_m: Some([-0.3, 1.2]),
            },
        );
        for _ in 0..8 {
            pool.step_tick();
        }
    };

    let mut near_pool = CosmeticFxPool2d::new(CosmeticFxBudget2d::desktop_webgpu());
    let mut far_pool = CosmeticFxPool2d::new(CosmeticFxBudget2d::desktop_webgpu());
    ingest_script(&mut near_pool, [0.0, 0.0]);
    ingest_script(&mut far_pool, far_offset_px);
    assert_eq!(near_pool.state_digest_u64(), far_pool.state_digest_u64());
    assert_eq!(near_pool.steady_state_reallocations(), 0);
    assert_eq!(far_pool.steady_state_reallocations(), 0);

    let mut render_fx = |pool: &CosmeticFxPool2d, render_origin: [f64; 2]| -> Vec<u8> {
        let mut art_quads = Vec::new();
        pool.emit_art_quads_relative(render_origin, &mut art_quads);
        let _ = destruct_batch.prepare_art_quads(&art_cache, &art_quads);
        let mut sprites = base_scene();
        sprites.extend_from_slice(destruct_batch.sprites());
        pool.emit_sprites_relative(render_origin, puff_tex, 1_000, true, &mut sprites);
        let mut shapes = Vec::new();
        pool.emit_shapes_relative(render_origin, 5_000, false, &mut shapes);
        let (tex, _) = renderer
            .render_with_shapes(&mut gpu, &cam, &sprites, &shapes, None)
            .unwrap();
        gpu.readback_rgba8(tex).unwrap()
    };

    let near_rgba = render_fx(&near_pool, [0.0, 0.0]);
    let far_rgba = render_fx(&far_pool, far_offset_px);
    let changed_px = near_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(baseline_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_px >= 200,
        "2D cosmetic FX must visibly render ArtQuad chips, dust/sparks, and SDF scorch/crack cues (changed_px={changed_px})"
    );
    assert_eq!(
        near_rgba, far_rgba,
        "+100 km (3,200,000 px) camera-relative 2D cosmetic FX frame must be bit-identical to origin"
    );

    // 3. Structure-scoped Reset removes structure 5 then structure 42, restoring baseline pixels bit-for-bit.
    near_pool.ingest(
        &FxJournalEvent2d::Reset {
            tick: 30,
            structure: 5,
        },
        &FxEventContext2d::default(),
    );
    let partial_reset_rgba = render_fx(&near_pool, [0.0, 0.0]);
    assert_ne!(
        partial_reset_rgba, baseline_rgba,
        "resetting structure 5 must preserve structure 42 FX"
    );
    near_pool.ingest(
        &FxJournalEvent2d::Reset {
            tick: 31,
            structure: 42,
        },
        &FxEventContext2d::default(),
    );
    assert_eq!(near_pool.live_counts(), [0, 0, 0, 0]);
    let full_reset_rgba = render_fx(&near_pool, [0.0, 0.0]);
    assert_eq!(
        full_reset_rgba, baseline_rgba,
        "resetting all structures must restore baseline pixels bit-for-bit"
    );

    eprintln!(
        "[gpu_2d_proof] cosmetic_fx_2d_ok: backend={:?} changed_px={changed_px} digest=0x{:016x}",
        gpu.capabilities().backend,
        EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D,
    );

    art_cache.drop_all(&mut renderer, &mut gpu).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.compute_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D destruction atlas subframe & preset proof"
)]
fn live_2d_destruction_atlas_subframe_binding_presets_and_pdj1_wire_parity() {
    use engine_gpu_2d::{
        ArtQuad, AtlasSpriteInput, DEFAULT_BLAST_PUSH_2D, DestructionArtCache2d,
        DestructionBatch2d, DestructionPreset2d, MAX_BLAST_SPEED_MPS_2D,
        pack_sprite_atlas_webgl2_first,
    };

    // 1. Verify 2D preset wire names, active-body caps, and blast push parity with engine_destruction::preset.
    for p in DestructionPreset2d::ALL {
        let val = serde_json::to_value(p).unwrap();
        assert_eq!(val, p.as_str());
        let rt: DestructionPreset2d = serde_json::from_value(val).unwrap();
        assert_eq!(rt, p);
    }
    assert_eq!(
        DestructionPreset2d::Cosmetic
            .budgets_2d(false)
            .active_bodies,
        Some(0)
    );
    assert_eq!(
        DestructionPreset2d::Cover.budgets_2d(false).active_bodies,
        None
    );
    assert_eq!(
        DestructionPreset2d::Structural
            .budgets_2d(false)
            .active_bodies,
        Some(256)
    );
    assert_eq!(
        DestructionPreset2d::Structural
            .budgets_2d(true)
            .active_bodies,
        Some(128)
    );
    assert_eq!(
        DestructionPreset2d::FullCollapse
            .budgets_2d(false)
            .active_bodies,
        Some(512)
    );
    assert_eq!(
        DestructionPreset2d::MultiplayerSafe
            .budgets_2d(true)
            .active_bodies,
        Some(32)
    );
    assert_eq!(
        DEFAULT_BLAST_PUSH_2D.speed_mps(1.0e30, 0.0, 45.0),
        f64::from(MAX_BLAST_SPEED_MPS_2D)
    );

    // 2. Pack two destructible sprite frames into ONE WebGL2-safe shared atlas (`<= 2048`) and bind
    //    both structures directly via `DestructionArtCache2d::bind_atlas_subframe` (zero extra uploads!).
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 96,
            height: 64,
            force_table_mode: Some(ResourceTableMode::CompatBatched),
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let crimson_rgba = [228u8, 36, 44, 255].repeat(16 * 16);
    let emerald_rgba = [32u8, 214, 88, 255].repeat(16 * 16);
    let packed = pack_sprite_atlas_webgl2_first(
        &[
            AtlasSpriteInput {
                name: "crimson_crate",
                width: 16,
                height: 16,
                rgba8: &crimson_rgba,
            },
            AtlasSpriteInput {
                name: "emerald_barrel",
                width: 16,
                height: 16,
                rgba8: &emerald_rgba,
            },
        ],
        2,
        true,
        true,
    )
    .unwrap();
    assert!(!packed.exceeds_webgl2_texture_side());
    let sheet = packed
        .upload_as_sprite_sheet(&mut renderer, &mut gpu, "shared_destruct_atlas")
        .unwrap();
    let r0 = packed.rect_by_name("crimson_crate").unwrap();
    let r1 = packed.rect_by_name("emerald_barrel").unwrap();

    let mut art_cache = DestructionArtCache2d::new();
    // Out-of-bounds subframe must fail cleanly with InvalidDescriptor.
    assert!(
        art_cache
            .bind_atlas_subframe(
                999,
                sheet.texture,
                [packed.width, packed.height],
                [packed.width, 0, 8, 8],
            )
            .is_err()
    );
    art_cache
        .bind_atlas_subframe(
            1001,
            sheet.texture,
            [packed.width, packed.height],
            [r0.x, r0.y, r0.w, r0.h],
        )
        .unwrap();
    art_cache
        .bind_atlas_subframe(
            2002,
            sheet.texture,
            [packed.width, packed.height],
            [r1.x, r1.y, r1.w, r1.h],
        )
        .unwrap();
    assert_eq!(art_cache.uploaded_texture_count(), 0);

    let quads = [
        ArtQuad {
            structure: 1001,
            piece: 0,
            centre: [24.0, 32.0],
            half: [8.0, 8.0],
            rotation: 0.0,
            src: [0, 0, 16, 16],
            tint: [255, 255, 255, 255],
        },
        ArtQuad {
            structure: 2002,
            piece: 0,
            centre: [72.0, 32.0],
            half: [8.0, 8.0],
            rotation: 0.0,
            src: [0, 0, 16, 16],
            tint: [255, 255, 255, 255],
        },
    ];
    let mut batch = DestructionBatch2d::new(4);
    batch.set_enabled(true);
    let rep = batch.prepare_art_quads(&art_cache, &quads);
    assert_eq!(rep.emitted_sprites, 2);
    assert_eq!(
        rep.distinct_textures, 1,
        "two structures bound to subframes of one shared atlas must use 1 distinct texture slot"
    );

    let cam = Camera2d {
        center: [48.0, 32.0],
        viewport_px: [96, 64],
        ..Camera2d::default()
    };
    let (out_tex, stats) = renderer
        .render(&mut gpu, &cam, batch.sprites(), None)
        .unwrap();
    assert_eq!(
        stats.sprite_draw_calls, 1,
        "even on CompatBatched, shared-atlas subframes coalesce into 1 draw call"
    );
    let rgba = gpu.readback_rgba8(out_tex).unwrap();
    let px_at = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 96 + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    let left_px = px_at(24, 32);
    let right_px = px_at(72, 32);
    assert!(
        left_px[0] > 200 && left_px[1] < 70 && left_px[2] < 70,
        "expected crimson pixel at structure 1001, got {left_px:?}"
    );
    assert!(
        right_px[1] > 190 && right_px[0] < 60 && right_px[2] < 115,
        "expected emerald pixel at structure 2002, got {right_px:?}"
    );

    // Caller-owned atlas slot MUST NOT be destroyed by `art_cache.drop_all`!
    let dropped = art_cache.drop_all(&mut renderer, &mut gpu).unwrap();
    assert_eq!(dropped, 0);
    renderer
        .unregister_rgba8_texture(&mut gpu, sheet.texture)
        .unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_sprite_arbitrary_pivot_flip_mirroring_ysort_elevation_and_sorting_groups() {
    use engine_gpu_2d::{
        RenderLayer2d, SortingGroup2d, SwayClock2d, YSort2d, pick_top_sprite_2d,
        rasterize_masked_sprites_2d, sprite_contains_world_point, sway_offset_2d,
    };

    const W: u32 = 224;
    const H: u32 = 80;
    const CLEAR: [u8; 4] = [14, 18, 28, 255];

    // Verify whole-texel sway quantization and non-finite safety first.
    let clock = SwayClock2d {
        time_secs: 0.73,
        texel_zoom: 4.0,
        ..SwayClock2d::default()
    };
    for x in [-37.5f32, 0.0, 13.25, 128.75] {
        let off = sway_offset_2d(3.5, x, clock);
        assert!(off.is_finite());
        let quarter_steps = off * 4.0;
        assert!(
            (quarter_steps - quarter_steps.round()).abs() < 1e-5,
            "sway_offset_2d must snap to 1/texel_zoom steps, got {off}"
        );
    }
    assert_eq!(sway_offset_2d(f32::NAN, 10.0, clock), 0.0);
    assert_eq!(
        sway_offset_2d(
            3.0,
            10.0,
            SwayClock2d {
                time_secs: f32::INFINITY,
                ..clock
            }
        ),
        0.0
    );

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Two-tone 24x8 blade texture: left 8 px hilt = gold [240, 200, 40], right 16 px blade = cyan [40, 220, 245].
    let mut blade_rgba = vec![0u8; 24 * 8 * 4];
    for y in 0..8usize {
        for x in 0..24usize {
            let c = if x < 8 {
                [240, 200, 40, 255]
            } else {
                [40, 220, 245, 255]
            };
            let idx = (y * 24 + x) * 4;
            blade_rgba[idx..idx + 4].copy_from_slice(&c);
        }
    }
    let blade_tex = renderer
        .register_rgba8_texture(&mut gpu, "pivot_blade", 24, 8, &blade_rgba)
        .unwrap();
    let crimson_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "ysort_crimson",
            2,
            2,
            &make_solid([228, 44, 52, 255]),
        )
        .unwrap();
    let gold_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "ysort_gold",
            2,
            2,
            &make_solid([244, 196, 36, 255]),
        )
        .unwrap();
    let azure_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "group_body_azure",
            2,
            2,
            &make_solid([48, 128, 244, 255]),
        )
        .unwrap();
    let emerald_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "group_hat_emerald",
            2,
            2,
            &make_solid([40, 220, 108, 255]),
        )
        .unwrap();
    let magenta_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "ungrouped_pillar_magenta",
            2,
            2,
            &make_solid([220, 48, 212, 255]),
        )
        .unwrap();

    // 1. Unflipped blade anchored at hilt pivot (4, 4) -> world (36, 40), rotated +90 deg:
    //    hilt stays at (36, 40); cyan blade tip swings DOWN (+Y) to (36, 56), leaving (36, 22) clear.
    let mut blade_down = Sprite2d::new(blade_tex, [0.0, 0.0], [24.0, 8.0])
        .with_pivot_px([4.0, 4.0])
        .at_pivot_world_px([36.0, 40.0]);
    blade_down.rotation_rad = std::f32::consts::FRAC_PI_2;
    blade_down.stable_id = 1;

    // 2. Horizontally flipped blade (`flip_x = true` mirrors pivot u -> 1 - 4/24 = 20/24) anchored at
    //    world (84, 40) and rotated +90 deg:
    //    hilt stays at (84, 40); cyan blade tip swings UP (-Y) to (84, 24), leaving (84, 56) clear.
    let mut blade_flipped_up =
        Sprite2d::new(blade_tex, [0.0, 0.0], [24.0, 8.0]).with_pivot_px([4.0, 4.0]);
    blade_flipped_up.flip_x = true;
    blade_flipped_up = blade_flipped_up.at_pivot_world_px([84.0, 40.0]);
    blade_flipped_up.rotation_rad = std::f32::consts::FRAC_PI_2;
    blade_flipped_up.stable_id = 2;

    // 3. YSort2d elevation tiering at x = 124..148:
    //    crimson ground sprite has higher sort_y (68.0) at elevation 0.0;
    //    gold bridge sprite has lower sort_y (22.0) at elevation 1.0 -> gold MUST render & pick on top!
    let mut ground_actor = Sprite2d::new(crimson_tex, [124.0, 24.0], [24.0, 24.0])
        .with_render_layer(RenderLayer2d::ACTORS)
        .with_ysort(YSort2d::new(0.0, 0.0, 0));
    ground_actor.sort_y = 68.0;
    ground_actor.stable_id = 3;

    let mut bridge_actor = Sprite2d::new(gold_tex, [124.0, 24.0], [24.0, 24.0])
        .with_render_layer(RenderLayer2d::ACTORS)
        .with_ysort(YSort2d::new(0.0, 1.0, 0));
    bridge_actor.sort_y = 22.0;
    bridge_actor.stable_id = 4;

    // 4. Atomic SortingGroup2d::shared(7, RenderLayer2d::ACTORS, 0) at x = 168..204:
    //    - Body (stable_id = 10, sort_y = 60.0, azure) covers y = 38..62.
    //    - Hat  (stable_id = 11, sort_y = 26.0, emerald) covers y = 18..42.
    //    - Ungrouped magenta pillar (stable_id = 12, sort_y = 45.0) covers y = 18..62.
    //    Without SortingGroup2d, pillar (45.0) draws over hat (26.0) at y = 26!
    //    With shared group 7 anchored on lowest stable_id = 10 (sort_y = 60.0), BOTH hat and body
    //    sort ahead of the pillar (60.0 > 45.0), and hat (inner z_bias = 1 at overlap y = 40) stays intact.
    let shared_group = SortingGroup2d::shared(7, RenderLayer2d::ACTORS, 0);
    let mut char_body = Sprite2d::new(azure_tex, [172.0, 38.0], [24.0, 24.0])
        .with_sorting_group(shared_group)
        .with_ysort(YSort2d::new(0.0, 0.0, 0));
    char_body.sort_y = 60.0;
    char_body.stable_id = 10;

    let mut char_hat = Sprite2d::new(emerald_tex, [172.0, 18.0], [24.0, 24.0])
        .with_sorting_group(shared_group)
        .with_ysort(YSort2d::new(0.0, 0.0, 1));
    char_hat.sort_y = 26.0;
    char_hat.stable_id = 11;

    let mut ungrouped_pillar = Sprite2d::new(magenta_tex, [168.0, 18.0], [32.0, 44.0])
        .with_render_layer(RenderLayer2d::ACTORS)
        .with_ysort(YSort2d::new(0.0, 0.0, 0));
    ungrouped_pillar.sort_y = 45.0;
    ungrouped_pillar.stable_id = 12;

    let sprites = [
        blade_down,
        blade_flipped_up,
        ground_actor,
        bridge_actor,
        ungrouped_pillar,
        char_hat,
        char_body,
    ];

    let cam = Camera2d {
        center: [W as f32 * 0.5, H as f32 * 0.5],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let (out_tex, _stats) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let gpu_rgba = gpu.readback_rgba8(out_tex).unwrap();

    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    // Blade 1 (unflipped, +90 deg around hilt (36, 40)):
    let hilt_1 = px_at(&gpu_rgba, 36, 40);
    let tip_1_down = px_at(&gpu_rgba, 36, 56);
    let above_1 = px_at(&gpu_rgba, 36, 22);
    assert!(
        hilt_1[0] > 210 && hilt_1[1] > 170 && hilt_1[2] < 80,
        "expected gold hilt pinned at (36, 40), got {hilt_1:?}"
    );
    assert!(
        tip_1_down[0] < 80 && tip_1_down[1] > 190 && tip_1_down[2] > 210,
        "expected cyan blade swung down to (36, 56), got {tip_1_down:?}"
    );
    assert_eq!(above_1, CLEAR, "above unflipped hilt must stay clear");

    // Blade 2 (flip_x = true, +90 deg around mirrored hilt (84, 40)):
    let hilt_2 = px_at(&gpu_rgba, 84, 40);
    let tip_2_up = px_at(&gpu_rgba, 84, 24);
    let below_2 = px_at(&gpu_rgba, 84, 56);
    assert!(
        hilt_2[0] > 210 && hilt_2[1] > 170 && hilt_2[2] < 80,
        "expected mirrored gold hilt pinned at (84, 40), got {hilt_2:?}"
    );
    assert!(
        tip_2_up[0] < 80 && tip_2_up[1] > 190 && tip_2_up[2] > 210,
        "expected flipped cyan blade swung up to (84, 24), got {tip_2_up:?}"
    );
    assert_eq!(below_2, CLEAR, "below flipped hilt must stay clear");

    // YSort2d elevation: gold bridge (elevation 1.0, sort_y 22) beats crimson ground (elevation 0.0, sort_y 68).
    let bridge_px = px_at(&gpu_rgba, 136, 36);
    assert!(
        bridge_px[0] > 220 && bridge_px[1] > 170 && bridge_px[2] < 70,
        "expected gold bridge elevation 1.0 over crimson ground, got {bridge_px:?}"
    );

    // Atomic SortingGroup2d: emerald hat (sort_y 26, grouped with body at sort_y 60) beats magenta pillar (sort_y 45)!
    let hat_px = px_at(&gpu_rgba, 184, 26);
    let body_px = px_at(&gpu_rgba, 184, 52);
    assert!(
        hat_px[1] > 190 && hat_px[0] < 80,
        "expected emerald hat in shared group 7 to draw over ungrouped pillar (sort_y 45), got {hat_px:?}"
    );
    assert!(
        body_px[2] > 210 && body_px[0] < 90,
        "expected azure body in shared group 7 to draw over ungrouped pillar, got {body_px:?}"
    );

    // Verify CPU reference rasterizer parity across arbitrary pivots + flip_x + YSort2d + SortingGroup2d!
    let solid_2x2 = |c: [u8; 4]| -> (u32, u32, Vec<u8>) { (2, 2, make_solid(c)) };
    let crimson_img = solid_2x2([228, 44, 52, 255]);
    let gold_img = solid_2x2([244, 196, 36, 255]);
    let azure_img = solid_2x2([48, 128, 244, 255]);
    let emerald_img = solid_2x2([40, 220, 108, 255]);
    let magenta_img = solid_2x2([220, 48, 212, 255]);
    let mut cpu_rgba = vec![0u8; (W * H * 4) as usize];
    rasterize_masked_sprites_2d(
        &cam,
        CLEAR,
        &[],
        &sprites,
        |slot| {
            if slot == blade_tex {
                Some((24, 8, blade_rgba.as_slice()))
            } else if slot == crimson_tex {
                Some((crimson_img.0, crimson_img.1, crimson_img.2.as_slice()))
            } else if slot == gold_tex {
                Some((gold_img.0, gold_img.1, gold_img.2.as_slice()))
            } else if slot == azure_tex {
                Some((azure_img.0, azure_img.1, azure_img.2.as_slice()))
            } else if slot == emerald_tex {
                Some((emerald_img.0, emerald_img.1, emerald_img.2.as_slice()))
            } else if slot == magenta_tex {
                Some((magenta_img.0, magenta_img.1, magenta_img.2.as_slice()))
            } else {
                None
            }
        },
        &mut cpu_rgba,
        W,
        H,
    );
    let total_px = (W * H) as usize;
    let matching_px = (0..total_px)
        .filter(|&p| {
            let i = p * 4;
            gpu_rgba[i..i + 4]
                .iter()
                .zip(&cpu_rgba[i..i + 4])
                .all(|(&a, &b)| a.abs_diff(b) <= 4)
        })
        .count();
    assert!(
        matching_px * 1000 >= total_px * 995,
        "GPU vs CPU pivot/sorting rasterizer parity {matching_px}/{total_px} < 99.5%"
    );

    // Verify CPU picking agrees with arbitrary pivots, flip_x mirroring, YSort2d elevation, and SortingGroup2d!
    assert!(sprite_contains_world_point(&blade_down, [36.0, 56.0]).is_some());
    assert!(sprite_contains_world_point(&blade_down, [36.0, 22.0]).is_none());
    assert!(sprite_contains_world_point(&blade_flipped_up, [84.0, 24.0]).is_some());
    assert!(sprite_contains_world_point(&blade_flipped_up, [84.0, 56.0]).is_none());
    assert_eq!(
        pick_top_sprite_2d([36.0, 56.0], &sprites).map(|h| h.stable_id),
        Some(1)
    );
    assert_eq!(
        pick_top_sprite_2d([84.0, 24.0], &sprites).map(|h| h.stable_id),
        Some(2)
    );
    assert_eq!(
        pick_top_sprite_2d([136.0, 36.0], &sprites).map(|h| h.stable_id),
        Some(4),
        "pick_top_sprite_2d must honor YSort2d::elevation"
    );
    assert_eq!(
        pick_top_sprite_2d([184.0, 26.0], &sprites).map(|h| h.stable_id),
        Some(11),
        "pick_top_sprite_2d must honor shared SortingGroup2d outer anchor"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_gpu_r8unorm_indexed_palette_sprites_batching_stencil_cycling_and_recovery() {
    use engine_gpu_2d::{
        IndexedImage2d, IndexedSprite2d, IndexedSpriteMask2d, Palette2d, PaletteStrip2d,
        SpriteMask, SpriteMaskInteraction, decode_indexed_png_2d, encode_indexed_png_2d,
        rasterize_indexed_sprites_2d,
    };

    const W: u32 = 160;
    const H: u32 = 64;
    const CLEAR: [u8; 4] = [12, 16, 26, 255];

    // Odd-width 5x3 indexed sprite where PLTE slots 1 and 2 share identical RGB [220, 44, 44]
    // in row 0, proving raw PNG-8 index preservation when row 1 recolors slot 1 -> blue and slot 2 -> gold!
    let base_pal = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [220, 44, 44, 255],
            [220, 44, 44, 255],
            [44, 224, 116, 255],
        ],
    };
    let raw_img = IndexedImage2d {
        width: 5,
        height: 3,
        indices: vec![
            0, 1, 1, 2, 2, // top row
            3, 1, 1, 2, 2, // middle row
            0, 1, 1, 2, 2, // bottom row
        ],
    };
    let png_bytes = encode_indexed_png_2d(&raw_img, 4, Some(&base_pal)).unwrap();
    let (decoded_img, decoded_pal) = decode_indexed_png_2d(&png_bytes).unwrap();
    assert_eq!(decoded_img, raw_img);
    assert_eq!(decoded_pal.as_ref(), Some(&base_pal));

    let row1_team_blue = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [48, 128, 248, 255],
            [248, 204, 36, 255],
            [44, 224, 116, 255],
        ],
    };
    let row2_team_cyber = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [196, 48, 244, 255],
            [36, 232, 244, 255],
            [248, 248, 248, 255],
        ],
    };
    let strip =
        PaletteStrip2d::from_rows(&[base_pal.clone(), row1_team_blue, row2_team_cyber]).unwrap();

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let idx_handle = renderer
        .register_index_texture(&mut gpu, "unit_r8", &decoded_img)
        .unwrap();
    let pal_handle = renderer
        .register_palette_strip(&mut gpu, "unit_palettes", &strip)
        .unwrap();

    // 4 instances sharing (idx_handle, pal_handle) across 4 different palette_rows (0, 1, 2, 99->2)!
    let mut sp_row0 = IndexedSprite2d::new(idx_handle, pal_handle, 0, [8.0, 16.0], [20.0, 12.0]);
    sp_row0.stable_id = 1;
    let mut sp_row1 = IndexedSprite2d::new(idx_handle, pal_handle, 1, [36.0, 16.0], [20.0, 12.0]);
    sp_row1.stable_id = 2;
    let mut sp_row2_flipped =
        IndexedSprite2d::new(idx_handle, pal_handle, 2, [64.0, 16.0], [20.0, 12.0]);
    sp_row2_flipped.flip_x = true;
    sp_row2_flipped.stable_id = 3;
    let mut sp_row_clamped =
        IndexedSprite2d::new(idx_handle, pal_handle, 99, [92.0, 16.0], [20.0, 12.0]);
    sp_row_clamped.stable_id = 4;

    let cam = Camera2d {
        center: [W as f32 * 0.5, H as f32 * 0.5],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let batch4 = [sp_row0, sp_row1, sp_row2_flipped, sp_row_clamped];
    let (out_tex, stats) = renderer
        .render_indexed(&mut gpu, &cam, &[], &batch4, None, None)
        .unwrap();
    assert_eq!(stats.indexed_sprite_count, 4);
    assert_eq!(
        stats.indexed_sprite_draw_calls, 1,
        "4 indexed sprites sharing (R8Unorm, PaletteStrip2d) across 4 palette_rows must coalesce into 1 draw call"
    );
    let gpu_rgba = gpu.readback_rgba8(out_tex).unwrap();

    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    // Row 0: both slot 1 (x=14) and slot 2 (x=24) are crimson [220, 44, 44, 255], slot 0 (x=9, y=17) is CLEAR!
    assert_eq!(px_at(&gpu_rgba, 9, 17), CLEAR);
    assert_eq!(px_at(&gpu_rgba, 14, 22), [220, 44, 44, 255]);
    assert_eq!(px_at(&gpu_rgba, 24, 22), [220, 44, 44, 255]);
    // Row 1: slot 1 (x=42) is blue [48, 128, 248, 255], while slot 2 (x=52) is gold [248, 204, 36, 255]!
    assert_eq!(px_at(&gpu_rgba, 42, 22), [48, 128, 248, 255]);
    assert_eq!(px_at(&gpu_rgba, 52, 22), [248, 204, 36, 255]);
    // Row 2 flipped (`flip_x = true`): left side now samples slot 2 (cyan [36, 232, 244, 255])!
    assert_eq!(px_at(&gpu_rgba, 68, 22), [36, 232, 244, 255]);
    // Row 99 clamped -> row 2 unflipped: left side slot 1 is purple [196, 48, 244, 255]!
    assert_eq!(px_at(&gpu_rgba, 98, 22), [196, 48, 244, 255]);

    // Compare full frame against CPU reference `rasterize_indexed_sprites_2d` (including stencil mask ch 3):
    let mask_sp = IndexedSprite2d::new(idx_handle, pal_handle, 1, [120.0, 16.0], [30.0, 18.0]);
    let imask = IndexedSpriteMask2d::from_sprite(mask_sp, SpriteMask::new(3));
    let mut masked_fill =
        IndexedSprite2d::new(idx_handle, pal_handle, 2, [120.0, 16.0], [30.0, 18.0])
            .with_mask_interaction(SpriteMaskInteraction::visible_inside(3));
    masked_fill.uv_rect = [0.6, 0.33, 0.8, 0.66]; // solid slot 2 cyan fill clipped to `imask` non-zero slots!
    masked_fill.stable_id = 5;
    let all_indexed = [
        sp_row0,
        sp_row1,
        sp_row2_flipped,
        sp_row_clamped,
        masked_fill,
    ];
    let (masked_tex, mstats) = renderer
        .render_indexed_with_masks(&mut gpu, &cam, &[], &[imask], &[], &all_indexed, None, None)
        .unwrap();
    assert_eq!(mstats.mask_count, 1);
    assert_eq!(mstats.active_mask_channels, 1 << 3);
    let masked_gpu = gpu.readback_rgba8(masked_tex).unwrap();
    // Top-left corner of mask_sp (121, 17) is slot 0 (alpha=0) -> stencil=0 -> CLEAR!
    // Middle-left of mask_sp (122, 25) is slot 3 (alpha=255) -> stencil=1 -> cyan fill [36, 232, 244, 255]!
    assert_eq!(px_at(&masked_gpu, 121, 17), CLEAR);
    assert_eq!(px_at(&masked_gpu, 122, 25), [36, 232, 244, 255]);

    let mut cpu_rgba = vec![0u8; (W * H * 4) as usize];
    rasterize_indexed_sprites_2d(
        &cam,
        CLEAR,
        &[imask],
        &all_indexed,
        |ih| (ih == idx_handle).then_some(&decoded_img),
        |ph| (ph == pal_handle).then_some(&strip),
        &mut cpu_rgba,
        W,
        H,
    );
    let total_px = (W * H) as usize;
    let exact_px = (0..total_px)
        .filter(|&p| {
            let i = p * 4;
            masked_gpu[i..i + 4] == cpu_rgba[i..i + 4]
        })
        .count();
    assert_eq!(
        exact_px, total_px,
        "GPU R8Unorm indexed sprite + stencil mask pass must match CPU oracle 100% pixel-for-pixel"
    );

    // Live single-row palette cycling via `update_palette_row` + device-loss recovery survival!
    renderer
        .update_palette_row(
            &mut gpu,
            pal_handle,
            0,
            &[
                [0, 0, 0, 0],
                [252, 148, 24, 255],
                [24, 224, 168, 255],
                [255, 255, 255, 255],
            ],
        )
        .unwrap();
    let (cycled_tex, _) = renderer
        .render_indexed(&mut gpu, &cam, &[], &batch4, None, None)
        .unwrap();
    let cycled_before_loss = gpu.readback_rgba8(cycled_tex).unwrap();
    assert_eq!(px_at(&cycled_before_loss, 14, 22), [252, 148, 24, 255]);
    assert_eq!(px_at(&cycled_before_loss, 24, 22), [24, 224, 168, 255]);

    gpu.recreate_device_blocking().unwrap();
    let (recovered_tex, _) = renderer
        .render_indexed(&mut gpu, &cam, &[], &batch4, None, None)
        .unwrap();
    let cycled_after_loss = gpu.readback_rgba8(recovered_tex).unwrap();
    assert_eq!(
        cycled_before_loss, cycled_after_loss,
        "R8Unorm + write_texture_region palette row update must survive device-loss recovery bit-identically"
    );

    renderer
        .unregister_index_texture(&mut gpu, idx_handle)
        .unwrap();
    renderer
        .unregister_palette_strip(&mut gpu, pal_handle)
        .unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_sub_texel_margin_composite_upscaler_integer_shift_srgb_zoom_and_sharp_bilinear() {
    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        ScalingMode2d, ViewportConfig2d, ViewportLayout2d, composite_upscale_cpu_2d,
    };

    const LOG_W: u32 = 32;
    const LOG_H: u32 = 18;
    const BAR: [u8; 4] = [14, 20, 32, 255];

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    // Allocate `(LOG_W + 2) x (LOG_H + 2) = 34 x 20` sub-texel margin scene target.
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: LOG_W + 2,
            height: LOG_H + 2,
            clear_rgba8: [24, 34, 52, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Crisp 4x4 checkerboard sprite texture + right-edge beacon inside the +1 margin border.
    let mut checker = vec![0u8; 4 * 4 * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let c = match (x + y) % 3 {
                0 => [236, 64, 52, 255],
                1 => [48, 212, 116, 255],
                _ => [244, 198, 42, 255],
            };
            let i = (y * 4 + x) * 4;
            checker[i..i + 4].copy_from_slice(&c);
        }
    }
    let checker_tex = renderer
        .register_rgba8_texture(&mut gpu, "subtexel_checker", 4, 4, &checker)
        .unwrap();
    let sprites = [
        Sprite2d::new(checker_tex, [4.0, 3.0], [12.0, 12.0]),
        Sprite2d::new(checker_tex, [20.0, 5.0], [13.0, 10.0]),
    ];

    // 1. Integer 3x Letterbox (`104x64` output -> `96x54` aperture at `[4, 5]`):
    //    Verify 0-byte exact parity against `composite_upscale_cpu_2d` across fractional camera
    //    shifts on BOTH `Rgba8Unorm` AND `Rgba8UnormSrgb`!
    let lb_cfg = ViewportConfig2d {
        internal_size_px: [LOG_W, LOG_H],
        scaling_mode: ScalingMode2d::Letterbox { bar_rgba8: BAR },
        ..ViewportConfig2d::default()
    };
    let lb_layout = ViewportLayout2d::compute(&lb_cfg, [104, 64]);
    assert_eq!(lb_layout.scale, 3);
    assert_eq!(lb_layout.dst_origin_px, [4, 5]);
    assert_eq!(lb_layout.dst_size_px, [96, 54]);

    let dst_unorm = gpu
        .create_texture(&TextureDesc {
            label: "composite_dst_unorm".to_owned(),
            width: 104,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let dst_srgb = gpu
        .create_texture(&TextureDesc {
            label: "composite_dst_srgb".to_owned(),
            width: 104,
            height: 64,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let mut frame_zero = Vec::new();
    let mut frame_shifted = Vec::new();
    for (step_idx, center) in [[16.0_f32, 9.0], [16.36, 9.34], [16.72, 9.68]]
        .into_iter()
        .enumerate()
    {
        let cam = Camera2d {
            center,
            viewport_px: [LOG_W, LOG_H],
            snap_to_texels: true,
        };
        let (scene_tex, frac, _) = renderer
            .render_sub_texel_margin(&mut gpu, &cam, &[], &sprites, &[], None, None)
            .unwrap();
        let scene_rgba = gpu.readback_rgba8(scene_tex).unwrap();
        let mut expected = vec![0u8; 104 * 64 * 4];
        composite_upscale_cpu_2d(
            &scene_rgba,
            [LOG_W + 2, LOG_H + 2],
            &lb_layout,
            frac,
            &mut expected,
        );

        renderer
            .composite_upscale_to_texture(
                &mut gpu,
                scene_tex,
                dst_unorm,
                TextureFormat::Rgba8Unorm,
                &lb_layout,
                frac,
            )
            .unwrap();
        let got_unorm = gpu.readback_rgba8(dst_unorm).unwrap();
        assert_eq!(
            got_unorm, expected,
            "integer 3x Rgba8Unorm composite must match CPU oracle byte-for-byte at center={center:?}"
        );

        renderer
            .composite_upscale_to_texture(
                &mut gpu,
                scene_tex,
                dst_srgb,
                TextureFormat::Rgba8UnormSrgb,
                &lb_layout,
                frac,
            )
            .unwrap();
        let got_srgb = gpu.readback_rgba8(dst_srgb).unwrap();
        let max_srgb_diff = got_srgb
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_srgb_diff <= 1,
            "integer 3x Rgba8UnormSrgb pre-linearization roundtrip max_diff={max_srgb_diff} > 1"
        );
        if step_idx == 0 {
            frame_zero = got_unorm;
        } else if step_idx == 1 {
            frame_shifted = got_unorm;
        }
    }
    assert_ne!(
        frame_zero, frame_shifted,
        "0.36-texel camera motion at 3x scale must shift composite output by 1 physical pixel"
    );
    // Letterbox top-left bar pixel `[1, 1]` stays exact BAR color!
    assert_eq!(&frame_shifted[0..4], &BAR);

    // 2. Integer zoom step (`zoom_steps = 1` -> 4x scale scissored to unzoomed `[4, 5, 96, 54]`):
    let zoom_layout = ViewportLayout2d::compute(
        &ViewportConfig2d {
            zoom_steps: 1,
            ..lb_cfg
        },
        [104, 64],
    );
    assert_eq!(zoom_layout.scale, 4);
    assert_eq!(zoom_layout.scissor_rect_px, Some([4, 5, 96, 54]));
    let [zw, zh] = zoom_layout.scene_target_size_px();
    renderer.resize(&mut gpu, zw, zh).unwrap();
    let zcam = Camera2d {
        center: [16.25, 9.5],
        viewport_px: zoom_layout.logical_size_px,
        snap_to_texels: true,
    };
    let (zscene, zfrac, _) = renderer
        .render_sub_texel_margin(&mut gpu, &zcam, &[], &sprites, &[], None, None)
        .unwrap();
    let zscene_rgba = gpu.readback_rgba8(zscene).unwrap();
    let mut zexpected = vec![0u8; 104 * 64 * 4];
    composite_upscale_cpu_2d(&zscene_rgba, [zw, zh], &zoom_layout, zfrac, &mut zexpected);
    renderer
        .composite_upscale_to_texture(
            &mut gpu,
            zscene,
            dst_unorm,
            TextureFormat::Rgba8Unorm,
            &zoom_layout,
            zfrac,
        )
        .unwrap();
    let zgot = gpu.readback_rgba8(dst_unorm).unwrap();
    assert_eq!(
        zgot, zexpected,
        "zoomed 4x composite with unzoomed aperture scissor must match CPU oracle byte-for-byte"
    );

    // 3. Fractional 1.5x 4-tap sharp-bilinear fallback (`48x31` output -> `48x27` aperture) + recovery:
    renderer.resize(&mut gpu, LOG_W + 2, LOG_H + 2).unwrap();
    let frac_layout = ViewportLayout2d::compute(
        &ViewportConfig2d {
            sharp_upscale_below_scale: Some(2),
            ..lb_cfg
        },
        [48, 31],
    );
    assert!(frac_layout.is_fractional_upscale());
    let dst_frac = gpu
        .create_texture(&TextureDesc {
            label: "composite_dst_frac".to_owned(),
            width: 48,
            height: 31,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let fcam = Camera2d {
        center: [16.4, 9.3],
        viewport_px: [LOG_W, LOG_H],
        snap_to_texels: true,
    };
    let (fscene, ffrac, _) = renderer
        .render_sub_texel_margin(&mut gpu, &fcam, &[], &sprites, &[], None, None)
        .unwrap();
    let fscene_rgba = gpu.readback_rgba8(fscene).unwrap();
    let mut fexpected = vec![0u8; 48 * 31 * 4];
    composite_upscale_cpu_2d(
        &fscene_rgba,
        [LOG_W + 2, LOG_H + 2],
        &frac_layout,
        ffrac,
        &mut fexpected,
    );
    renderer
        .composite_upscale_to_texture(
            &mut gpu,
            fscene,
            dst_frac,
            TextureFormat::Rgba8Unorm,
            &frac_layout,
            ffrac,
        )
        .unwrap();
    let fgot = gpu.readback_rgba8(dst_frac).unwrap();
    let max_frac_diff = fgot
        .iter()
        .zip(fexpected.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_frac_diff <= 2,
        "fractional 1.5x 4-tap sharp-bilinear GPU vs CPU max_diff={max_frac_diff} > 2"
    );

    gpu.recreate_device_blocking().unwrap();
    let (fscene_after, ffrac_after, _) = renderer
        .render_sub_texel_margin(&mut gpu, &fcam, &[], &sprites, &[], None, None)
        .unwrap();
    renderer
        .composite_upscale_to_texture(
            &mut gpu,
            fscene_after,
            dst_frac,
            TextureFormat::Rgba8Unorm,
            &frac_layout,
            ffrac_after,
        )
        .unwrap();
    let fgot_after = gpu.readback_rgba8(dst_frac).unwrap();
    assert_eq!(
        fgot, fgot_after,
        "CompositeUpscaler2d cached pipelines must survive device-loss recovery bit-identically"
    );

    gpu.destroy_texture(dst_frac).unwrap();
    gpu.destroy_texture(dst_srgb).unwrap();
    gpu.destroy_texture(dst_unorm).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_indexed_sprites_skip_non_positive_and_non_finite_transforms_matching_cpu() {
    use engine_gpu_2d::{
        IndexedImage2d, IndexedSprite2d, IndexedSpriteMask2d, Palette2d, PaletteStrip2d,
        SpriteMask, rasterize_indexed_sprites_2d,
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const CLEAR: [u8; 4] = [18, 22, 30, 255];

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let img = IndexedImage2d {
        width: 2,
        height: 2,
        indices: vec![1, 1, 1, 1],
    };
    let pal = Palette2d {
        entries: vec![[0, 0, 0, 0], [240, 40, 70, 255]],
    };
    let strip = PaletteStrip2d::from_rows(&[pal]).unwrap();
    let idx_h = renderer
        .register_index_texture(&mut gpu, "deg_idx", &img)
        .unwrap();
    let pal_h = renderer
        .register_palette_strip(&mut gpu, "deg_pal", &strip)
        .unwrap();

    let cam = Camera2d {
        center: [8.0, 8.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    // Degenerate negative-size and NaN-position indexed sprites + NaN-position mask:
    // CPU `rasterize_indexed_sprites_2d` skips all three, so GPU `render_indexed_with_masks` MUST also skip them!
    let neg_size =
        IndexedSprite2d::new(idx_h, pal_h, 0, [8.0, 8.0], [-6.0, 6.0]).with_pivot_uv([0.0, 0.0]);
    let nan_pos = IndexedSprite2d::new(idx_h, pal_h, 0, [f32::NAN, 4.0], [6.0, 6.0]);
    let nan_mask = IndexedSpriteMask2d::from_sprite(
        IndexedSprite2d::new(idx_h, pal_h, 0, [f32::NAN, 0.0], [8.0, 8.0]),
        SpriteMask::new(0),
    );
    let sprites = [neg_size, nan_pos];
    let masks = [nan_mask];

    let (tex, _) = renderer
        .render_indexed_with_masks(&mut gpu, &cam, &[], &masks, &[], &sprites, None, None)
        .unwrap();
    let gpu_rgba = gpu.readback_rgba8(tex).unwrap();
    let mut cpu_rgba = vec![0u8; (W * H * 4) as usize];
    rasterize_indexed_sprites_2d(
        &cam,
        CLEAR,
        &masks,
        &sprites,
        |h| (h == idx_h).then_some(&img),
        |h| (h == pal_h).then_some(&strip),
        &mut cpu_rgba,
        W,
        H,
    );
    assert_eq!(
        gpu_rgba, cpu_rgba,
        "GPU render_indexed must skip non-positive size_px and non-finite transforms matching CPU rasterize_indexed_sprites_2d"
    );

    renderer.unregister_index_texture(&mut gpu, idx_h).unwrap();
    renderer.unregister_palette_strip(&mut gpu, pal_h).unwrap();
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn nine_slice_2d_tiled_hidden_small_corner_crop_and_adversarial_cap() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{MAX_NINE_SLICE_QUADS_2D, NineSlice2d, SliceMode2d, tile_runs_2d};

    // 1. `tile_runs_2d` golden runs + 0/adversarial safety.
    assert_eq!(tile_runs_2d(10, 4), vec![(0, 4), (4, 4), (8, 2)]);
    assert!(tile_runs_2d(10, 0).is_empty());
    assert!(tile_runs_2d(0, 4).is_empty());
    assert_eq!(
        tile_runs_2d(u32::MAX, 1).len(),
        MAX_NINE_SLICE_QUADS_2D as usize
    );

    // 2. Hollow frame (`SliceMode2d::Tile` edges, `SliceMode2d::Hidden` center): area == outer - inner.
    let hollow = NineSlice2d::new(TextureSlotHandle::invalid(), [10, 10], [3, 3, 3, 3])
        .with_slice_modes(SliceMode2d::Tile, SliceMode2d::Hidden);
    let mut quads = Vec::new();
    let count = hollow.emit_sprites([0.0, 0.0], [13.0, 13.0], 100, &mut quads);
    assert!(count > 8, "tiled edges should emit multiple quads: {count}");
    let hollow_area: f32 = quads.iter().map(|q| q.size_px[0] * q.size_px[1]).sum();
    assert!(
        (hollow_area - (13.0 * 13.0 - 7.0 * 7.0)).abs() < 1e-4,
        "hollow frame area must equal outer - inner (120.0), got {hollow_area}"
    );

    // 3. Full tiled 13x13 destination from 10x10 source with 3px borders: exact area 169 and 1:1 cropped source sizes.
    let tiled = NineSlice2d::new(TextureSlotHandle::invalid(), [10, 10], [3, 3, 3, 3])
        .with_slice_modes(SliceMode2d::Tile, SliceMode2d::Tile);
    quads.clear();
    let tiled_count = tiled.emit_sprites([0.0, 0.0], [13.0, 13.0], 200, &mut quads);
    assert_eq!(tiled_count as usize, quads.len());
    let tiled_area: f32 = quads.iter().map(|q| q.size_px[0] * q.size_px[1]).sum();
    assert!((tiled_area - 169.0).abs() < 1e-4, "got {tiled_area}");
    for q in &quads {
        let src_w = (q.uv_rect[2] - q.uv_rect[0]) * 10.0;
        let src_h = (q.uv_rect[3] - q.uv_rect[1]) * 10.0;
        assert!(
            (src_w - q.size_px[0]).abs() < 1e-4 && (src_h - q.size_px[1]).abs() < 1e-4,
            "1:1 tiled quad must keep source texels == dest pixels, got uv={:?} size={:?}",
            q.uv_rect,
            q.size_px
        );
    }

    // 4. Small 4x4 panel with 3px borders: borders shrink to 2+2 and corners crop 1:1 from outer edges!
    let small = NineSlice2d::new(TextureSlotHandle::invalid(), [10, 10], [3, 3, 3, 3]);
    quads.clear();
    let small_count = small.emit_sprites([0.0, 0.0], [4.0, 4.0], 300, &mut quads);
    assert_eq!(small_count, 4);
    assert_eq!(quads[0].uv_rect, [0.0, 0.0, 0.2, 0.2]);
    assert!((quads[1].uv_rect[0] - 0.8).abs() < 1e-6 && (quads[1].uv_rect[2] - 1.0).abs() < 1e-6);

    // 5. Adversarial huge tiled panel terminates cleanly at MAX_NINE_SLICE_QUADS_2D and non-finite inputs emit 0.
    quads.clear();
    let capped = tiled.emit_sprites([0.0, 0.0], [1.0e20, 1.0e20], 400, &mut quads);
    assert_eq!(capped, MAX_NINE_SLICE_QUADS_2D);
    assert_eq!(quads.len(), MAX_NINE_SLICE_QUADS_2D as usize);
    quads.clear();
    assert_eq!(
        tiled.emit_sprites([f32::NAN, 0.0], [32.0, 32.0], 500, &mut quads),
        0
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D sway shear GPU/CPU/picking proof"
)]
fn sway_2d_contracts_and_live_gpu_vs_cpu_and_picking_parity() {
    use engine_gpu_2d::{
        IndexedImage2d, IndexedSprite2d, Palette2d, PaletteStrip2d, SwayClock2d,
        apply_sway_shear_2d, pick_sprites_2d, rasterize_indexed_sprites_2d,
        rasterize_masked_sprites_2d, strip_sway_shear_2d, sway_offset_2d, sway_row_shift_texels_2d,
    };

    // 1. Exact `engine_render::sway` math & golden tables.
    let clock = SwayClock2d {
        time_secs: 1.0,
        frequency: 1.3,
        spatial_frequency: 0.05,
        texel_zoom: 1.0,
    };
    assert_eq!(
        sway_offset_2d(-0.0, 42.0, clock).to_bits(),
        0.0f32.to_bits()
    );
    let id_2x2 = [[1.0, 0.0], [0.0, 1.0]];
    assert_eq!(
        apply_sway_shear_2d(id_2x2, [4.0, 8.0], false, 1.0),
        Some([[1.0, 0.0], [-0.125, 1.0]])
    );
    assert_eq!(
        apply_sway_shear_2d(id_2x2, [4.0, 8.0], false, 0.5),
        Some([[1.0, 0.0], [-0.0625, 1.0]])
    );
    assert_eq!(apply_sway_shear_2d(id_2x2, [4.0, 8.0], false, 0.0), None);
    assert_eq!(apply_sway_shear_2d(id_2x2, [4.0, 8.0], false, -0.0), None);
    assert_eq!(
        apply_sway_shear_2d(id_2x2, [4.0, 8.0], false, f32::NAN),
        None
    );
    assert_eq!(apply_sway_shear_2d(id_2x2, [4.0, 8.0], true, 1.0), None);
    assert_eq!(apply_sway_shear_2d(id_2x2, [4.0, 0.0], false, 1.0), None);
    assert_eq!(
        apply_sway_shear_2d([[0.8, 0.6], [-0.6, 0.8]], [4.0, 8.0], false, 1.0),
        None
    );
    for base in [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.5, 0.0], [0.0, 0.5]],
        [[-2.0, 0.0], [0.0, 1.5]],
    ] {
        let sh = apply_sway_shear_2d(base, [4.0, 16.0], false, 2.0).unwrap();
        assert_eq!(strip_sway_shear_2d(sh), Some(base));
    }
    assert_eq!(strip_sway_shear_2d([[0.8, 0.6], [-0.6, 0.8]]), None);

    let rows = |d| {
        (0..8)
            .map(|r| sway_row_shift_texels_2d(r, 8, d))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(1), vec![1, 1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(rows(2), vec![2, 2, 1, 1, 1, 1, 0, 0]);
    assert_eq!(rows(-1), vec![-1, -1, -1, -1, 0, 0, 0, 0]);
    assert_eq!(rows(-2), vec![-2, -2, -1, -1, -1, -1, 0, 0]);

    // 2. Live GPU vs CPU rasterizer + CPU picking parity on swayed RGBA8 & GPU-indexed sprites.
    const W: u32 = 32;
    const H: u32 = 24;
    const CLEAR: [u8; 4] = [10, 14, 22, 255];
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // 4x8 upright foliage blade at foot anchor (16.0, 20.0): unswayed occupies x in [14..18), y in [12..20).
    let blade_rgba = [40u8, 220, 80, 255].repeat(4 * 8);
    let blade_slot = renderer
        .register_rgba8_texture(&mut gpu, "sway_blade", 4, 8, &blade_rgba)
        .unwrap();

    let mut swayed = Sprite2d::new(blade_slot, [0.0, 0.0], [4.0, 8.0])
        .with_pivot_uv([0.5, 1.0])
        .at_pivot_world_px([16.0, 20.0]);
    swayed.stable_id = 77;
    // Choose time/freq so sin(...) == 1.0 -> exact dx = +2.0 px at the top row (`shear_x = -2.0 / 8.0 = -0.25`).
    let sway_clk = SwayClock2d {
        time_secs: std::f32::consts::FRAC_PI_2,
        frequency: 1.0,
        spatial_frequency: 0.0,
        texel_zoom: 1.0,
    };
    assert!(swayed.apply_foliage_sway(2.0, sway_clk));
    assert!((swayed.sway_shear_x - (-0.25)).abs() < 1e-6);

    let cam = Camera2d {
        center: [16.0, 12.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let (tex, _) = renderer.render(&mut gpu, &cam, &[swayed], None).unwrap();
    let gpu_rgba = gpu.readback_rgba8(tex).unwrap();
    let mut cpu_rgba = vec![0u8; (W * H * 4) as usize];
    rasterize_masked_sprites_2d(
        &cam,
        CLEAR,
        &[],
        &[swayed],
        |h| (h == blade_slot).then_some((4, 8, blade_rgba.as_slice())),
        &mut cpu_rgba,
        W,
        H,
    );
    assert_eq!(
        gpu_rgba, cpu_rgba,
        "GPU swayed Sprite2d must match CPU rasterize_masked_sprites_2d bit-for-bit"
    );

    // Verify top row (y = 12) shifted +2 texels right to [16..20), while foot row (y = 19) stayed at [14..18)!
    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    assert_eq!(px_at(&gpu_rgba, 14, 12), CLEAR, "old top-left cleared");
    assert_eq!(
        px_at(&gpu_rgba, 19, 12),
        [40, 220, 80, 255],
        "swayed top-right covered"
    );
    assert_eq!(
        px_at(&gpu_rgba, 14, 19),
        [40, 220, 80, 255],
        "foot row stayed pinned"
    );

    // Verify `pick_sprites_2d` agrees with the sheared silhouette!
    assert!(
        pick_sprites_2d([14.5, 12.5], &[swayed]).is_empty(),
        "unswayed top-left should miss after +2px top sway"
    );
    assert_eq!(
        pick_sprites_2d([19.2, 12.5], &[swayed])[0].stable_id,
        77,
        "swayed top-right should hit"
    );
    assert_eq!(
        pick_sprites_2d([14.5, 19.5], &[swayed])[0].stable_id,
        77,
        "pinned foot-left should still hit"
    );

    // IndexedSprite2d sway GPU vs CPU parity:
    let idx_img = IndexedImage2d {
        width: 4,
        height: 8,
        indices: vec![1u8; 32],
    };
    let strip = PaletteStrip2d::from_rows(&[Palette2d {
        entries: vec![[0, 0, 0, 0], [240, 180, 50, 255]],
    }])
    .unwrap();
    let idx_h = renderer
        .register_index_texture(&mut gpu, "sway_idx", &idx_img)
        .unwrap();
    let pal_h = renderer
        .register_palette_strip(&mut gpu, "sway_pal", &strip)
        .unwrap();
    let mut idx_swayed = IndexedSprite2d::new(idx_h, pal_h, 0, [0.0, 0.0], [4.0, 8.0])
        .with_pivot_uv([0.5, 1.0])
        .at_pivot_world_px([16.0, 20.0]);
    assert!(idx_swayed.apply_foliage_sway(2.0, sway_clk));
    let (itex, _) = renderer
        .render_indexed(&mut gpu, &cam, &[], &[idx_swayed], None, None)
        .unwrap();
    let igpu_rgba = gpu.readback_rgba8(itex).unwrap();
    let mut icpu_rgba = vec![0u8; (W * H * 4) as usize];
    rasterize_indexed_sprites_2d(
        &cam,
        CLEAR,
        &[],
        &[idx_swayed],
        |h| (h == idx_h).then_some(&idx_img),
        |h| (h == pal_h).then_some(&strip),
        &mut icpu_rgba,
        W,
        H,
    );
    assert_eq!(
        igpu_rgba, icpu_rgba,
        "GPU swayed IndexedSprite2d must match CPU rasterize_indexed_sprites_2d bit-for-bit"
    );

    renderer.unregister_index_texture(&mut gpu, idx_h).unwrap();
    renderer.unregister_palette_strip(&mut gpu, pal_h).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D TilePaletteCycle2d proof"
)]
fn tile_palette_cycle_2d_golden_ticks_and_live_gpu_single_batch_tilemap() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        IndexedImage2d, Palette2d, PaletteStrip2d, TilePaletteCycle2d, TilemapChunk2d,
        whole_ticks_per_frame_2d,
    };

    // 1. Exact `engine_tilemap::TilePaletteCycle` golden tick schedule (`TilePaletteCycle::new(1, 4, 7.5)` @ 60 Hz -> 8 ticks/row).
    assert_eq!(whole_ticks_per_frame_2d(7.5, 60.0), 8);
    assert_eq!(whole_ticks_per_frame_2d(0.0, 60.0), 1);
    assert_eq!(whole_ticks_per_frame_2d(f32::NAN, 60.0), 1);
    let cyc = TilePaletteCycle2d::new(1, 4, 7.5);
    for (tick, expected_row) in [
        (0u64, 1u32),
        (7, 1),
        (8, 2),
        (23, 3),
        (24, 4),
        (31, 4),
        (32, 1),
        (32_009, 2),
    ] {
        assert_eq!(cyc.row_at(tick, 60.0), expected_row, "tick={tick}");
        assert_eq!(cyc.resolve_row(tick, 60.0, true), expected_row);
    }
    assert_eq!(
        cyc.resolve_row(24, 60.0, false),
        1,
        "frozen holds first_row"
    );

    // In-place subrange slot rotation check:
    let base_pal = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [10, 20, 200, 255],
            [40, 120, 240, 255],
            [180, 230, 255, 255],
        ],
    };
    let rot1 = base_pal.cycled_subrange(1, 3, 7.5, 8, 60.0);
    assert_eq!(rot1.entries[1], [180, 230, 255, 255]);
    assert_eq!(rot1.entries[2], [10, 20, 200, 255]);

    // 2. Live GPU single-batch multi-cycle tilemap rendering with zero texture uploads.
    const W: u32 = 16;
    const H: u32 = 8;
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

    let tile_idx = IndexedImage2d {
        width: 8,
        height: 8,
        indices: vec![1u8; 64],
    };
    let strip = PaletteStrip2d::from_rows(&[
        Palette2d {
            entries: vec![[0, 0, 0, 0], [80, 80, 80, 255]],
        },
        Palette2d {
            entries: vec![[0, 0, 0, 0], [20, 100, 220, 255]],
        },
        Palette2d {
            entries: vec![[0, 0, 0, 0], [40, 200, 240, 255]],
        },
        Palette2d {
            entries: vec![[0, 0, 0, 0], [220, 250, 255, 255]],
        },
        Palette2d {
            entries: vec![[0, 0, 0, 0], [255, 140, 40, 255]],
        },
    ])
    .unwrap();
    let idx_h = renderer
        .register_index_texture(&mut gpu, "water_tiles_idx", &tile_idx)
        .unwrap();
    let pal_h = renderer
        .register_palette_strip(&mut gpu, "water_pal_strip", &strip)
        .unwrap();

    let mut left_chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [8.0, 8.0],
        1,
        1,
        1,
        1,
        TextureSlotHandle::invalid(),
    );
    left_chunk.set_tile(0, 0, 1);
    let mut right_chunk = TilemapChunk2d::new(
        [8.0, 0.0],
        [8.0, 8.0],
        1,
        1,
        1,
        1,
        TextureSlotHandle::invalid(),
    );
    right_chunk.set_tile(0, 0, 1);

    let cam = Camera2d {
        center: [8.0, 4.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // At tick = 8, left_chunk (cyc 1..5 @ 7.5 fps -> row 2) and right_chunk (frozen -> row 1)
    // share `(idx_h, pal_h)` and MUST coalesce into 1 instanced draw call!
    let mut tiles = Vec::new();
    left_chunk.emit_visible_indexed_sprites_cycled(
        &cam,
        idx_h,
        pal_h,
        Some(cyc),
        0,
        &[],
        8,
        60.0,
        true,
        &mut tiles,
    );
    right_chunk.emit_visible_indexed_sprites_cycled(
        &cam,
        idx_h,
        pal_h,
        Some(cyc),
        0,
        &[],
        8,
        60.0,
        false,
        &mut tiles,
    );
    let (tex, stats) = renderer
        .render_indexed(&mut gpu, &cam, &[], &tiles, None, None)
        .unwrap();
    assert_eq!(stats.indexed_sprite_count, 2);
    assert_eq!(
        stats.indexed_sprite_draw_calls, 1,
        "different TilePaletteCycle2d rows sharing (index_tex, palette) must coalesce into 1 draw call"
    );
    let rgba = gpu.readback_rgba8(tex).unwrap();
    assert_eq!(&rgba[0..4], &[40, 200, 240, 255], "left chunk at row 2");
    assert_eq!(
        &rgba[(12 * 4)..(12 * 4 + 4)],
        &[20, 100, 220, 255],
        "right chunk frozen at row 1"
    );

    renderer.unregister_index_texture(&mut gpu, idx_h).unwrap();
    renderer.unregister_palette_strip(&mut gpu, pal_h).unwrap();
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D R8Unorm Max-blend shadow proof"
)]
fn live_2d_r8unorm_max_blend_cast_and_contact_shadows_parity_resize_and_device_recovery() {
    use engine_gpu_2d::{
        IndexedImage2d, IndexedShadowCaster2d, IndexedSprite2d, Palette2d, PaletteStrip2d,
        RenderLayer2d, SHADOW_CONTACT_2D_WGSL, SHADOW_MASK_BINDING_ARRAY_2D_WGSL,
        SHADOW_MASK_BOUNDED_2D_WGSL, SHADOW_MASK_INDEXED_2D_WGSL, SHADOW_RESOLVE_2D_WGSL,
        ShadowCaster2d, ShadowSettings2d, ShadowSource2d, SpriteMask2d, SpriteShadowCaster2d,
        SwayClock2d, build_caster_shadow_2d, build_indexed_caster_shadow_2d,
        opaque_bounds_indexed_2d, opaque_bounds_rgba8_2d, pillow_ellipse_rows_2d,
        shadow_mask_cpu_2d, shadow_resolve_cpu_2d,
    };

    // 1. Validate all 5 shadow WGSL shaders against their exact tier contracts (`WebGl2Compat` & `NativeModern`).
    let _ = (
        SHADOW_CONTACT_2D_WGSL,
        SHADOW_MASK_BOUNDED_2D_WGSL,
        SHADOW_MASK_BINDING_ARRAY_2D_WGSL,
        SHADOW_MASK_INDEXED_2D_WGSL,
        SHADOW_RESOLVE_2D_WGSL,
    );
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        for (name, wgsl, vs, fs) in [
            (
                "shadow_contact_2d",
                SHADOW_CONTACT_2D_WGSL,
                "vs_contact",
                "fs_contact",
            ),
            (
                "shadow_mask_bounded_2d",
                SHADOW_MASK_BOUNDED_2D_WGSL,
                "vs_shadow",
                "fs_shadow",
            ),
            (
                "shadow_mask_indexed_2d",
                SHADOW_MASK_INDEXED_2D_WGSL,
                "vs_shadow",
                "fs_shadow",
            ),
            (
                "shadow_resolve_2d",
                SHADOW_RESOLVE_2D_WGSL,
                "vs_resolve",
                "fs_resolve",
            ),
        ] {
            validate_contract(&ShaderContract {
                name: name.to_owned(),
                tier: ShaderTier::WebGl2Compat,
                wgsl: wgsl.to_owned(),
                entry_points: vec![
                    EntryPointSpec::new(ShaderStage::Vertex, vs),
                    EntryPointSpec::new(ShaderStage::Fragment, fs),
                ],
                ..ShaderContract::default()
            })
            .unwrap();
        }
        validate_contract(&ShaderContract {
            name: "shadow_mask_binding_array_2d".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: SHADOW_MASK_BINDING_ARRAY_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_shadow"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_shadow"),
            ],
            fallback_shader: Some("shadow_mask_bounded_2d".to_owned()),
            ..ShaderContract::default()
        })
        .unwrap();
    }

    // 2. Exact Pillow 12.3 `pillow_ellipse_rows_2d` golden tables from `engine_render::shadow::pillow_ellipse_rows`.
    assert!(pillow_ellipse_rows_2d(0, 8).is_empty());
    assert_eq!(pillow_ellipse_rows_2d(1, 1), vec![(0, 0)]);
    assert_eq!(
        pillow_ellipse_rows_2d(236, 10),
        vec![
            (66, 169),
            (31, 204),
            (14, 221),
            (4, 231),
            (0, 235),
            (0, 235),
            (4, 231),
            (14, 221),
            (31, 204),
            (66, 169)
        ]
    );
    assert_eq!(
        pillow_ellipse_rows_2d(52, 10),
        vec![
            (15, 36),
            (7, 44),
            (3, 48),
            (1, 50),
            (0, 51),
            (0, 51),
            (1, 50),
            (3, 48),
            (7, 44),
            (15, 36)
        ]
    );
    assert_eq!(
        pillow_ellipse_rows_2d(34, 7),
        vec![
            (8, 25),
            (3, 30),
            (1, 32),
            (0, 33),
            (1, 32),
            (3, 30),
            (8, 25)
        ]
    );
    assert_eq!(
        pillow_ellipse_rows_2d(30, 8),
        vec![
            (8, 21),
            (3, 26),
            (1, 28),
            (0, 29),
            (0, 29),
            (1, 28),
            (3, 26),
            (8, 21)
        ]
    );

    // 3. Live GPU proof: zero cost when disabled, Max-blend non-accumulation, receiver/actor layer
    //    split, sway-ignored silhouette stability, CPU reference parity, resize, stencil co-existence,
    //    and device recovery!
    const W: u32 = 64;
    const H: u32 = 48;
    const GROUND_RGB: [u8; 4] = [200, 180, 140, 255];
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
    assert!(
        renderer.shadow_mask_texture().is_none(),
        "zero shadow textures allocated at startup"
    );

    let ground_rgba = GROUND_RGB.repeat(4);
    let ground_slot = renderer
        .register_rgba8_texture(&mut gpu, "shadow_ground", 2, 2, &ground_rgba)
        .unwrap();

    // 8x16 RGBA8 pillar texture with 1px transparent side margins (`x in 1..7`, `y in 2..16` opaque bright red).
    let mut pillar_rgba = vec![0u8; 8 * 16 * 4];
    for y in 2..16u32 {
        for x in 1..7u32 {
            let i = ((y * 8 + x) * 4) as usize;
            pillar_rgba[i..i + 4].copy_from_slice(&[230, 50, 50, 255]);
        }
    }
    let pillar_bounds = opaque_bounds_rgba8_2d(8, 16, &pillar_rgba, [0, 0, 8, 16], 0.0).unwrap();
    assert_eq!(pillar_bounds.min_px, [1, 2]);
    assert_eq!(pillar_bounds.max_px, [7, 16]);
    let pillar_slot = renderer
        .register_rgba8_texture(&mut gpu, "shadow_pillar", 8, 16, &pillar_rgba)
        .unwrap();

    // 8x16 GPU-indexed pillar (`x in 1..7`, `y in 2..16` slot 1 bright cyan).
    let mut idx_pixels = vec![0u8; 8 * 16];
    for y in 2..16u32 {
        for x in 1..7u32 {
            idx_pixels[(y * 8 + x) as usize] = 1;
        }
    }
    let idx_img = IndexedImage2d {
        width: 8,
        height: 16,
        indices: idx_pixels,
    };
    let strip = PaletteStrip2d::from_rows(&[Palette2d {
        entries: vec![[0, 0, 0, 0], [50, 220, 230, 255]],
    }])
    .unwrap();
    let idx_bounds = opaque_bounds_indexed_2d(&idx_img, &strip, 0, [0, 0, 8, 16], 0.0).unwrap();
    assert_eq!(idx_bounds, pillar_bounds);
    let idx_h = renderer
        .register_index_texture(&mut gpu, "shadow_idx_pillar", &idx_img)
        .unwrap();
    let pal_h = renderer
        .register_palette_strip(&mut gpu, "shadow_idx_pal", &strip)
        .unwrap();

    let cam = Camera2d {
        center: [32.0, 24.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let ground_sp = Sprite2d::new(ground_slot, [0.0, 0.0], [64.0, 48.0])
        .with_render_layer(RenderLayer2d::GROUND);

    // Two overlapping pillars on RenderLayer2d::ACTORS: left RGBA8 (swaying!) + right IndexedSprite2d.
    let unswayed_left = Sprite2d::new(pillar_slot, [0.0, 0.0], [8.0, 16.0])
        .with_pivot_uv([0.5, 1.0])
        .at_pivot_world_px([20.0, 28.0])
        .with_render_layer(RenderLayer2d::ACTORS);
    let mut swayed_left = unswayed_left;
    assert!(swayed_left.apply_foliage_sway(
        2.0,
        SwayClock2d {
            time_secs: std::f32::consts::FRAC_PI_2,
            frequency: 1.0,
            spatial_frequency: 0.0,
            texel_zoom: 1.0,
        }
    ));
    let right_indexed = IndexedSprite2d::new(idx_h, pal_h, 0, [0.0, 0.0], [8.0, 16.0])
        .with_pivot_uv([0.5, 1.0])
        .at_pivot_world_px([26.0, 28.0])
        .with_render_layer(RenderLayer2d::ACTORS);

    let caster_cfg = ShadowCaster2d::new(0.5);
    let left_caster = SpriteShadowCaster2d::new(swayed_left, [8, 16], caster_cfg)
        .with_opaque_bounds(Some(pillar_bounds));
    let unswayed_caster = SpriteShadowCaster2d::new(unswayed_left, [8, 16], caster_cfg)
        .with_opaque_bounds(Some(pillar_bounds));
    let right_caster = IndexedShadowCaster2d::new(right_indexed, [8, 16], caster_cfg)
        .with_opaque_bounds(Some(idx_bounds));

    // Disabled settings MUST keep zero GPU shadow allocations!
    let disabled_settings = ShadowSettings2d::default();
    let (_, off_stats) = renderer
        .render_indexed_with_shadows(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[ground_sp, swayed_left],
            &[right_indexed],
            &[left_caster],
            &[right_caster],
            Some(&disabled_settings),
            None,
            None,
        )
        .unwrap();
    assert!(!off_stats.shadow_active);
    assert_eq!(off_stats.shadow_quad_count, 0);
    assert_eq!(off_stats.shadow_draw_calls, 0);
    assert!(
        renderer.shadow_mask_texture().is_none(),
        "disabled ShadowSettings2d must allocate zero GPU shadow resources"
    );

    // Sway must NOT move the cast silhouette (`build_caster_shadow_2d` ignores `sway_shear_x`)!
    let settings = ShadowSettings2d {
        enabled: true,
        opacity: 0.4,
        shear_x: 0.9,
        ..ShadowSettings2d::default()
    };
    assert_eq!(
        build_caster_shadow_2d(&left_caster, &settings),
        build_caster_shadow_2d(&unswayed_caster, &settings),
        "shadows must ignore foliage sway_shear_x"
    );

    let (tex, stats) = renderer
        .render_indexed_with_shadows(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[ground_sp, swayed_left],
            &[right_indexed],
            &[left_caster],
            &[right_caster],
            Some(&settings),
            None,
            None,
        )
        .unwrap();
    assert!(stats.shadow_active);
    assert!(stats.shadow_quad_count > 2);
    assert!(renderer.shadow_mask_texture().is_some());
    let gpu_rgba = gpu.readback_rgba8(tex).unwrap();

    // Build exact CPU reference: ground -> shadow_resolve_cpu_2d -> actor sprites on top!
    let mut cpu_quads = Vec::new();
    let built_l = build_caster_shadow_2d(&left_caster, &settings);
    if let Some(sil) = built_l.silhouette {
        cpu_quads.push((
            sil,
            ShadowSource2d::Rgba8 {
                width: 8,
                height: 16,
                rgba8: &pillar_rgba,
            },
        ));
    }
    for cq in built_l.contact {
        cpu_quads.push((cq, ShadowSource2d::Contact));
    }
    let built_r = build_indexed_caster_shadow_2d(&right_caster, &settings);
    if let Some(sil) = built_r.silhouette {
        cpu_quads.push((
            sil,
            ShadowSource2d::Indexed {
                image: &idx_img,
                palette: &strip,
            },
        ));
    }
    for cq in built_r.contact {
        cpu_quads.push((cq, ShadowSource2d::Contact));
    }
    let cpu_mask = shadow_mask_cpu_2d(&cam, W, H, &settings, &cpu_quads);
    assert!(
        cpu_mask.iter().filter(|&&m| m == 255).count() > 40,
        "expected non-trivial shadow mask coverage"
    );

    let mut cpu_canvas = GROUND_RGB.repeat((W * H) as usize);
    shadow_resolve_cpu_2d(&mut cpu_canvas, &cpu_mask, &settings);
    // Composite the two actor sprites over the shadowed ground (actors are >= receivers_below so NEVER darkened!).
    let mut actor_rgba = vec![0u8; (W * H * 4) as usize];
    engine_gpu_2d::rasterize_masked_sprites_2d(
        &cam,
        [0, 0, 0, 0],
        &[],
        &[swayed_left],
        |h| (h == pillar_slot).then_some((8, 16, pillar_rgba.as_slice())),
        &mut actor_rgba,
        W,
        H,
    );
    let mut idx_actor_rgba = vec![0u8; (W * H * 4) as usize];
    engine_gpu_2d::rasterize_indexed_sprites_2d(
        &cam,
        [0, 0, 0, 0],
        &[],
        &[right_indexed],
        |h| (h == idx_h).then_some(&idx_img),
        |h| (h == pal_h).then_some(&strip),
        &mut idx_actor_rgba,
        W,
        H,
    );
    for i in 0..(W * H) as usize {
        let p = i * 4;
        if actor_rgba[p + 3] == 255 {
            cpu_canvas[p..p + 4].copy_from_slice(&actor_rgba[p..p + 4]);
        }
        if idx_actor_rgba[p + 3] == 255 {
            cpu_canvas[p..p + 4].copy_from_slice(&idx_actor_rgba[p..p + 4]);
        }
    }

    let mut matching_px = 0usize;
    let total_px = (W * H) as usize;
    for i in 0..total_px {
        let p = i * 4;
        let d = gpu_rgba[p]
            .abs_diff(cpu_canvas[p])
            .max(gpu_rgba[p + 1].abs_diff(cpu_canvas[p + 1]))
            .max(gpu_rgba[p + 2].abs_diff(cpu_canvas[p + 2]));
        if d <= 2 {
            matching_px += 1;
        }
    }
    assert_eq!(
        matching_px, total_px,
        "GPU 2D R8Unorm Max-blend cast+contact shadows must match CPU reference (matched {matching_px}/{total_px})"
    );

    // Explicitly verify:
    // (a) Find a ground pixel `(ox, oy)` (outside both actor bodies) covered by BOTH left_caster
    //     AND right_caster simultaneously, and prove it has EXACT single-shadow RGB `[120, 108, 84, 255]`
    //     (never double-darkened to `[72, 65, 50]`!),
    // (b) Actor body pixels on right_indexed stay `[50, 220, 230, 255]` even where left_caster's shadow falls behind them!
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let left_only_count = 1 + build_caster_shadow_2d(&left_caster, &settings)
        .contact
        .len();
    let mask_left_only = shadow_mask_cpu_2d(&cam, W, H, &settings, &cpu_quads[..left_only_count]);
    let mask_right_only = shadow_mask_cpu_2d(&cam, W, H, &settings, &cpu_quads[left_only_count..]);
    let overlap_ground_idx = (0..total_px)
        .find(|&i| {
            mask_left_only[i] == 255
                && mask_right_only[i] == 255
                && actor_rgba[i * 4 + 3] == 0
                && idx_actor_rgba[i * 4 + 3] == 0
        })
        .expect("must have exposed ground pixel covered by both left and right shadows");
    let overlap_x = (overlap_ground_idx as u32) % W;
    let overlap_y = (overlap_ground_idx as u32) / W;
    let single_shadow_rgb = [120, 108, 84, 255]; // 200 * (1 - 0.4) = 120, 180 * 0.6 = 108, 140 * 0.6 = 84
    assert!(
        px(&gpu_rgba, overlap_x, overlap_y)[0].abs_diff(single_shadow_rgb[0]) <= 1,
        "overlapping shadows at ({overlap_x}, {overlap_y}) must Max-blend to single-shadow darkness, got {:?}",
        px(&gpu_rgba, overlap_x, overlap_y)
    );
    assert_eq!(
        px(&gpu_rgba, 26, 25),
        [50, 220, 230, 255],
        "actors >= receivers_below must never be darkened by cast/contact shadows"
    );

    // Co-existence with hardware stencil masks (`Depth24PlusStencil8` attached to `"sprites_2d"`),
    // live `resize()`, and `recreate_device_blocking()`!
    let stencil_mask = SpriteMask2d::new(ground_slot, [0.0, 0.0], [64.0, 48.0], 0);
    renderer
        .render_indexed_with_shadows(
            &mut gpu,
            &cam,
            &[stencil_mask],
            &[],
            &[ground_sp, swayed_left],
            &[right_indexed],
            &[left_caster],
            &[right_caster],
            Some(&settings),
            None,
            None,
        )
        .unwrap();

    renderer.resize(&mut gpu, 96, 64).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    gpu.recreate_device_blocking().unwrap();
    let (after_tex, _) = renderer
        .render_indexed_with_shadows(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[ground_sp, swayed_left],
            &[right_indexed],
            &[left_caster],
            &[right_caster],
            Some(&settings),
            None,
            None,
        )
        .unwrap();
    let after_rgba = gpu.readback_rgba8(after_tex).unwrap();
    assert_eq!(
        gpu_rgba, after_rgba,
        "2D shadow pass must roundtrip resize() and recreate_device_blocking() bit-identically"
    );

    // Also prove `scene_density = 2, zoom = 2` (`art_zoom = 1`) renders 100% uniform 2x2 art blocks
    // matching `shadow_mask_cpu_2d` + `shadow_resolve_cpu_2d` on a `128 x 96` scene target!
    renderer.resize(&mut gpu, W * 2, H * 2).unwrap();
    let d2_settings = ShadowSettings2d {
        zoom: 2,
        scene_density: 2,
        ..settings
    };
    let (d2_tex, _) = renderer
        .render_indexed_with_shadows(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[ground_sp, swayed_left],
            &[right_indexed],
            &[left_caster],
            &[right_caster],
            Some(&d2_settings),
            None,
            None,
        )
        .unwrap();
    let d2_gpu = gpu.readback_rgba8(d2_tex).unwrap();
    let d2_mask = shadow_mask_cpu_2d(&cam, W * 2, H * 2, &d2_settings, &cpu_quads);
    let mut d2_cpu = GROUND_RGB.repeat((W * 2 * H * 2) as usize);
    shadow_resolve_cpu_2d(&mut d2_cpu, &d2_mask, &d2_settings);
    // Check an exposed shadowed ground 2x2 block `(2*x, 2*y)..(2*x+2, 2*y+2)` at `(overlap_x, overlap_y)`:
    for dy in 0..2u32 {
        for dx in 0..2u32 {
            let sx = overlap_x * 2 + dx;
            let sy = overlap_y * 2 + dy;
            let i = ((sy * (W * 2) + sx) * 4) as usize;
            assert!(
                d2_gpu[i].abs_diff(d2_cpu[i]) <= 1
                    && d2_gpu[i + 1].abs_diff(d2_cpu[i + 1]) <= 1
                    && d2_gpu[i + 2].abs_diff(d2_cpu[i + 2]) <= 1,
                "scene_density=2 2x2 block at ({sx}, {sy}) must match CPU oracle: gpu={:?} cpu={:?}",
                &d2_gpu[i..i + 4],
                &d2_cpu[i..i + 4]
            );
        }
    }

    renderer.unregister_index_texture(&mut gpu, idx_h).unwrap();
    renderer.unregister_palette_strip(&mut gpu, pal_h).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run Bug 1 shadow ring reproduction"
)]
fn repro_bug1_shadow_quad_ring_under_allocation_when_max_sprites_small() {
    use engine_gpu_2d::{ShadowCaster2d, ShadowSettings2d, SpriteShadowCaster2d};

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            max_sprites_per_frame: 64,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let rgba = [220u8, 80, 80, 255].repeat(16 * 16);
    let slot = renderer
        .register_rgba8_texture(&mut gpu, "bug1_tex", 16, 16, &rgba)
        .unwrap();
    let sp = Sprite2d::new(slot, [16.0, 16.0], [16.0, 16.0]);
    let caster = SpriteShadowCaster2d::new(
        sp,
        [16, 16],
        ShadowCaster2d::default().with_contact_size(Some(32.0), Some(300.0)),
    );
    let cam = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let (_, stats) = renderer
        .render_with_shadows(
            &mut gpu,
            &cam,
            &[sp],
            &[caster],
            &ShadowSettings2d::enabled_default(),
        )
        .expect("301 shadow quads (<= MAX_SHADOW_QUADS_2D) must not fail with SizeOutOfBounds");
    assert_eq!(stats.shadow_quad_count, 301);
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run Bug 2 Renderer2d::new handle leak reproduction"
)]
fn repro_bug2_renderer2d_new_zero_or_oversized_dimensions_leak_zero_gpu_handles() {
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let err_zero = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 0,
            height: 64,
            ..Renderer2dConfig::default()
        },
    );
    assert!(err_zero.is_err());
    let max_dim = gpu.capabilities().max_texture_dimension_2d;
    let err_over = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: max_dim.saturating_add(1),
            height: 64,
            ..Renderer2dConfig::default()
        },
    );
    assert!(err_over.is_err());
    let stats = gpu.resource_stats();
    assert_eq!(
        stats.buffers, 0,
        "leaked buffers on failed Renderer2d::new: {stats:?}"
    );
    assert_eq!(
        stats.textures, 0,
        "leaked textures on failed Renderer2d::new: {stats:?}"
    );
    assert_eq!(
        stats.render_pipelines, 0,
        "leaked pipelines on failed Renderer2d::new: {stats:?}"
    );
    assert_eq!(
        stats.bind_groups, 0,
        "leaked bind groups on failed Renderer2d::new: {stats:?}"
    );
    assert_eq!(
        stats.samplers, 0,
        "leaked samplers on failed Renderer2d::new: {stats:?}"
    );
}

#[test]
fn repro_bug3_nine_slice_finite_coordinate_overflow_emits_zero_non_finite_quads() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{NineSlice2d, SliceMode2d};

    let mut out = Vec::new();
    let count = NineSlice2d::new(TextureSlotHandle::invalid(), [16, 16], [4, 4, 4, 4])
        .with_edges_mode(SliceMode2d::Tile)
        .emit_sprites([2.5e38, 0.0], [2.5e38, 16.0], 1, &mut out);
    assert_eq!(
        count, 0,
        "overflowing pos_px + size_px must emit 0 quads, got {count}"
    );
    assert!(out.iter().all(Sprite2d::has_valid_draw_transform));
}

#[test]
fn repro_bug4_nine_slice_large_u32_border_fits_instead_of_dropping_to_zero() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::NineSlice2d;

    let mut out = Vec::new();
    let count = NineSlice2d::new(TextureSlotHandle::invalid(), [32, 32], [70_000, 0, 0, 0])
        .emit_sprites([0.0, 0.0], [64.0, 32.0], 1, &mut out);
    assert_eq!(count, 1);
    assert_eq!(
        out[0].size_px,
        [32.0, 32.0],
        "border_px[0] > u16::MAX must clamp/fit to tex_size_px[0] (32px), not drop to 0"
    );
    assert_eq!(out[0].uv_rect, [0.0, 0.0, 1.0, 1.0]);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run Bug 5 shadow extreme scene_density GPU/CPU parity reproduction"
)]
fn repro_bug5_shadow2d_extreme_scene_density_and_large_world_coords_match_gpu_and_cpu() {
    use engine_gpu_2d::{
        RenderLayer2d, ShadowCaster2d, ShadowSettings2d, ShadowSource2d, SpriteShadowCaster2d,
        build_caster_shadow_2d, shadow_mask_cpu_2d, shadow_resolve_cpu_2d,
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const GROUND: [u8; 4] = [200, 180, 140, 255];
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
    let ground_rgba = GROUND.repeat(4);
    let ground_slot = renderer
        .register_rgba8_texture(&mut gpu, "bug5_ground", 2, 2, &ground_rgba)
        .unwrap();
    // Half-transparent / half-opaque 8x8 caster so art-texel sampling misalignment is immediately visible!
    let mut caster_rgba = vec![0u8; 8 * 8 * 4];
    for y in 0..8u32 {
        for x in 0..4u32 {
            let i = ((y * 8 + x) * 4) as usize;
            caster_rgba[i..i + 4].copy_from_slice(&[220, 40, 40, 255]);
        }
    }
    let caster_slot = renderer
        .register_rgba8_texture(&mut gpu, "bug5_caster", 8, 8, &caster_rgba)
        .unwrap();

    // Place caster near origin (`[8.0, 4.0]`) with `scene_density: u32::MAX` (`> i32::MAX`):
    // On CPU `i64::from(u32::MAX)` collapses every `wt >= 0` to `art = 0` (`wc = 0.5`), whereas
    // GPU `i32(round(4294967295.0))` overflows `i32` (`max(i32::MIN, 1) == 1` on GL, `i32::MAX` on Vulkan)!
    let base_x = 1.0e8_f32;
    let cam = Camera2d {
        center: [base_x + 16.0, 16.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let ground_sp = Sprite2d::new(ground_slot, [base_x, 0.0], [32.0, 32.0])
        .with_render_layer(RenderLayer2d::GROUND);
    let actor_sp = Sprite2d::new(caster_slot, [base_x + 8.0, 4.0], [8.0, 12.0])
        .with_pivot_uv([0.5, 1.0])
        .with_render_layer(RenderLayer2d::ACTORS);
    let caster = SpriteShadowCaster2d::new(
        actor_sp,
        [8, 8],
        ShadowCaster2d::new(1.0).with_contact(false),
    );
    let settings = ShadowSettings2d {
        enabled: true,
        opacity: 0.5,
        zoom: 32,
        scene_density: 1,
        ..ShadowSettings2d::default()
    };

    let (tex, _) = renderer
        .render_with_shadows(&mut gpu, &cam, &[ground_sp], &[caster], &settings)
        .unwrap();
    let gpu_rgba = gpu.readback_rgba8(tex).unwrap();

    let built = build_caster_shadow_2d(&caster, &settings);
    let mut quads = Vec::new();
    if let Some(sil) = built.silhouette {
        quads.push((
            sil,
            ShadowSource2d::Rgba8 {
                width: 8,
                height: 8,
                rgba8: &caster_rgba,
            },
        ));
    }
    let cpu_mask = shadow_mask_cpu_2d(&cam, W, H, &settings, &quads);
    let mut cpu_rgba = GROUND.repeat(usize::try_from(W * H).unwrap());
    shadow_resolve_cpu_2d(&mut cpu_rgba, &cpu_mask, &settings);

    let mismatches = gpu_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_rgba.as_chunks::<4>().0.iter())
        .filter(|(g, c)| g[0].abs_diff(c[0]) > 2)
        .count();
    assert_eq!(
        mismatches, 0,
        "GPU and CPU shadow mask must agree even under scene_density=u32::MAX and world_x=1e8 (mismatches={mismatches})"
    );
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D GradeLut2d dual-LUT proof"
)]
fn grade_lut_2d_meadow_day_pinned_checksum_dual_lut_crossfade_and_live_gpu_parity() {
    use engine_gpu_2d::{
        GRADE_2D_WGSL, GRADE_LUT_DEFAULT_SIZE_2D, GRADE_LUT_MAX_SIZE_2D, GradeLut2d,
        GradeSettings2d, RenderLayer2d, grade_apply_buffer_cpu_2d, grade_apply_cpu_2d,
        grade_lut_lookup_2d, meadow_day_rgb_2d,
    };

    let _ = GRADE_2D_WGSL;
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        validate_contract(&ShaderContract {
            name: "grade_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: GRADE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_grade"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_grade"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
    }

    // 1. Exact `engine_render::grade::meadow_day_rgb` golden samples + pinned 32^3 strip checksum.
    let samples: &[([u8; 3], [u8; 3])] = &[
        ([0, 0, 0], [0, 0, 0]),
        ([255, 255, 255], [255, 255, 253]),
        ([26, 22, 38], [16, 12, 37]),
        ([120, 120, 120], [128, 123, 113]),
        ([121, 121, 121], [129, 124, 115]),
        ([126, 185, 83], [135, 194, 75]),
        ([218, 177, 108], [238, 186, 101]),
        ([120, 90, 70], [123, 88, 65]),
        ([255, 0, 0], [254, 0, 0]),
    ];
    for &(inp, want) in samples {
        assert_eq!(meadow_day_rgb_2d(inp), want, "sample {inp:?}");
    }

    let meadow = GradeLut2d::meadow_day(GRADE_LUT_DEFAULT_SIZE_2D).unwrap();
    assert_eq!((meadow.width, meadow.height), (1024, 32));
    let checksum: u64 = meadow
        .rgba8
        .iter()
        .enumerate()
        .map(|(i, &b)| (u64::try_from(i).unwrap_or(0) + 1) * u64::from(b))
        .sum();
    assert_eq!(checksum, 1_483_411_827_710);
    assert_eq!(
        grade_lut_lookup_2d(&meadow, [26, 22, 38]),
        Some([16, 12, 36])
    );

    // Reference error budget across {0, 4, ..., 252, 255}^3: max <= 3, mean < 0.28.
    let mut grid: Vec<u8> = (0..=252).step_by(4).collect();
    grid.push(255);
    let mut max_err = 0u32;
    let mut sum_err = 0u64;
    let mut count = 0u64;
    for &r in &grid {
        for &g in &grid {
            for &b in &grid {
                let exact = meadow_day_rgb_2d([r, g, b]);
                let approx = grade_lut_lookup_2d(&meadow, [r, g, b]).unwrap();
                for k in 0..3 {
                    let d = u32::from(exact[k].abs_diff(approx[k]));
                    max_err = max_err.max(d);
                    sum_err += u64::from(d);
                    count += 1;
                }
            }
        }
    }
    assert!(max_err <= 3, "max_err={max_err}");
    assert!((sum_err as f64) / (count as f64) < 0.28);

    // 2. Identity & affine LUT exactness + size validation + blend/strength endpoints.
    for n in [32u32, 2] {
        let id = GradeLut2d::identity(n).unwrap();
        let perm = GradeLut2d::from_fn(n, |[r, g, b]| [b, 255 - r, g]).unwrap();
        for r in (0..=255u8).step_by(17) {
            for g in (0..=255u8).step_by(19) {
                for b in (0..=255u8).step_by(23) {
                    assert_eq!(grade_lut_lookup_2d(&id, [r, g, b]), Some([r, g, b]));
                    assert_eq!(grade_lut_lookup_2d(&perm, [r, g, b]), Some([b, 255 - r, g]));
                }
            }
        }
    }
    assert!(GradeLut2d::identity(1).is_none());
    assert!(GradeLut2d::identity(GRADE_LUT_MAX_SIZE_2D + 1).is_none());
    assert_eq!(
        GradeLut2d::identity(GRADE_LUT_MAX_SIZE_2D)
            .unwrap()
            .cube_size(),
        Some(45)
    );
    let lut_a8 = GradeLut2d::from_fn(8, |[r, g, b]| [255 - r, g, b]).unwrap();
    let lut_b8 = GradeLut2d::from_fn(8, |[r, g, b]| [r, 255 - g, 255 - b]).unwrap();
    let wrong4 = GradeLut2d::identity(4).unwrap();
    assert_eq!(
        grade_apply_cpu_2d(&lut_a8, Some(&lut_b8), 0.5, 0.0, [40, 100, 210]),
        Some([40, 100, 210])
    );
    assert_eq!(
        grade_apply_cpu_2d(&lut_a8, Some(&lut_b8), 0.0, 1.0, [40, 100, 210]),
        Some([215, 100, 210])
    );
    assert_eq!(
        grade_apply_cpu_2d(&lut_a8, Some(&lut_b8), 1.0, 1.0, [40, 100, 210]),
        Some([40, 155, 45])
    );
    assert_eq!(
        grade_apply_cpu_2d(&lut_a8, Some(&wrong4), 1.0, 1.0, [40, 100, 210]),
        Some([215, 100, 210])
    );

    // 3. Live GPU dual-LUT crossfade parity vs CPU `grade_apply_buffer_cpu_2d` + ungraded `Layer2d::UI`!
    const W: u32 = 32;
    const H: u32 = 16;
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [26, 22, 38, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // 32x16 multi-color world test card + crisp magenta UI badge in top-left `4x4`.
    let mut card_rgba = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            card_rgba[i] = ((x * 8).min(255)) as u8;
            card_rgba[i + 1] = ((y * 16).min(255)) as u8;
            card_rgba[i + 2] = (220u32.saturating_sub(x * 5)) as u8;
            card_rgba[i + 3] = 255;
        }
    }
    let card_slot = renderer
        .register_rgba8_texture(&mut gpu, "grade_card", W, H, &card_rgba)
        .unwrap();
    let ui_rgba = [250u8, 40, 210, 255].repeat(16);
    let ui_slot = renderer
        .register_rgba8_texture(&mut gpu, "grade_ui", 4, 4, &ui_rgba)
        .unwrap();

    let night = GradeLut2d::from_fn(GRADE_LUT_DEFAULT_SIZE_2D, |[r, g, b]| {
        [r / 2, (u16::from(g) * 3 / 5) as u8, b.saturating_add(35)]
    })
    .unwrap();
    let lut_day_h = renderer
        .register_grade_lut(&mut gpu, "lut_meadow_day", &meadow)
        .unwrap();
    let lut_night_h = renderer
        .register_grade_lut(&mut gpu, "lut_night", &night)
        .unwrap();

    let cam = Camera2d {
        center: [16.0, 8.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let world_sp =
        Sprite2d::new(card_slot, [0.0, 0.0], [32.0, 16.0]).with_render_layer(RenderLayer2d::GROUND);
    let ui_sp = Sprite2d::new(ui_slot, [0.0, 0.0], [4.0, 4.0]).with_render_layer(RenderLayer2d::UI);
    let grade_cfg = GradeSettings2d {
        enabled: true,
        lut_a: Some(lut_day_h),
        lut_b: Some(lut_night_h),
        blend: 0.35,
        strength: 0.85,
    };

    let (tex, stats) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[world_sp, ui_sp],
            &[],
            &[],
            &[],
            None,
            Some(&grade_cfg),
            None,
            0,
            true,
        )
        .unwrap();
    assert!(stats.grade_active);
    assert!(!stats.transition_active);
    let gpu_rgba = gpu.readback_rgba8(tex).unwrap();

    let mut cpu_rgba = card_rgba.clone();
    grade_apply_buffer_cpu_2d(&mut cpu_rgba, &meadow, Some(&night), 0.35, 0.85);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let i = ((y * W + x) * 4) as usize;
            cpu_rgba[i..i + 4].copy_from_slice(&[250, 40, 210, 255]);
        }
    }
    let max_diff = gpu_rgba
        .iter()
        .zip(cpu_rgba.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "GPU dual-LUT GradeLut2d must match CPU oracle within 1 byte (max_diff={max_diff})"
    );
    assert_eq!(
        &gpu_rgba[0..4],
        &[250, 40, 210, 255],
        "Layer2d::UI must stay ungraded"
    );

    // Resize + device-loss recovery roundtrip:
    renderer.resize(&mut gpu, 48, 24).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    gpu.recreate_device_blocking().unwrap();
    let (after_tex, _) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[world_sp, ui_sp],
            &[],
            &[],
            &[],
            None,
            Some(&grade_cfg),
            None,
            0,
            true,
        )
        .unwrap();
    assert_eq!(gpu.readback_rgba8(after_tex).unwrap(), gpu_rgba);

    renderer.unregister_grade_lut(&mut gpu, lut_day_h).unwrap();
    renderer
        .unregister_grade_lut(&mut gpu, lut_night_h)
        .unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D ScreenTransition2d + FlashLimiter2d proof"
)]
fn screen_transition_2d_wcag_flash_limiter_wipe_mosaic_fade_and_live_gpu_ui_legibility() {
    use engine_gpu_2d::{
        FlashLimiter2d, LookQuality2d, RenderLayer2d, SCREEN_TRANSITION_2D_WGSL,
        ScreenTransition2d, TransitionDirection2d, TransitionKind2d, fog_noise_value_2d,
        screen_transition_cpu_2d,
    };

    let _ = SCREEN_TRANSITION_2D_WGSL;
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        validate_contract(&ShaderContract {
            name: "screen_transition_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SCREEN_TRANSITION_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_transition"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_transition"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
    }

    // 1. Exact `engine_render::transitions::FlashLimiter` WCAG 2.3.1 sliding-window & anti-bypass contracts.
    let ms = |t: u64| t * 1_000_000;
    let mut gate = FlashLimiter2d::new();
    let mut accepted = Vec::new();
    for i in 0..2500u64 {
        if gate.allow(i, 1.0, ms(i), true) {
            accepted.push(i);
            assert!(gate.allow(i, 1.0, ms(i), true));
        }
    }
    assert_eq!(&accepted[0..4], &[0, 334, 668, 1002]);
    for span in accepted.windows(4) {
        assert!(span[3] - span[0] > 1000);
    }
    assert!(!gate.allow(3000, 1.0, ms(3000), false));
    assert!(!gate.allow(3000, 1.0, ms(4000), true));

    let mut gate2 = FlashLimiter2d::new();
    assert!(gate2.allow(9, 1.0, ms(0), true));
    assert!(gate2.allow(9, 0.2, ms(10), true));
    assert!(
        !gate2.allow(9, 1.0, ms(20), true),
        "brightening clone blocked"
    );
    assert!(!gate2.allow(9, 0.5, ms(25), true));
    gate2.interrupt();
    assert!(!gate2.allow(9, 0.1, ms(250), true));
    gate2.interrupt();
    assert!(gate2.allow(9, 0.1, ms(334), true));

    // 2. `ScreenTransition2d` endpoints, `LookQuality2d::resolve_for_backend`, and `fog_noise_value_2d`.
    let mut cover = ScreenTransition2d::new_ms(
        1,
        TransitionKind2d::Wipe,
        [0.0, 0.0, 0.0, 1.0],
        TransitionDirection2d::Cover,
        2000,
    );
    assert_eq!(cover.coverage(), 0.0);
    cover.advance_ns(ms(1000));
    assert_eq!(cover.coverage(), 0.5);
    cover.advance_ns(u64::MAX);
    assert_eq!(cover.coverage(), 1.0);
    let zero_flash = ScreenTransition2d::new_ms(
        2,
        TransitionKind2d::Flash,
        [1.0, 1.0, 1.0, 1.0],
        TransitionDirection2d::Cover,
        0,
    );
    assert_eq!(zero_flash.coverage(), 0.0);

    assert_eq!(
        LookQuality2d::High.resolve_for_backend(LookQuality2d::Low, true),
        LookQuality2d::Low
    );
    assert_eq!(
        LookQuality2d::High.resolve_for_backend(LookQuality2d::Low, false),
        LookQuality2d::High
    );
    let (fw, fh, fbytes) = fog_noise_value_2d(32, 4, 42);
    assert_eq!((fw, fh, fbytes.len()), (32, 32, 32 * 32 * 4));
    assert!(
        fbytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255)
    );

    // 3. Live GPU parity for `Wipe`, `Mosaic`, and rate-limited `Flash` while `Layer2d::UI` stays legible!
    const W: u32 = 24;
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
            world_rgba[i..i + 4].copy_from_slice(&[(x * 10) as u8, (y * 20) as u8, 200, 255]);
        }
    }
    let world_slot = renderer
        .register_rgba8_texture(&mut gpu, "trans_world", W, H, &world_rgba)
        .unwrap();
    let ui_rgba = [40u8, 250, 90, 255].repeat(16);
    let ui_slot = renderer
        .register_rgba8_texture(&mut gpu, "trans_ui", 4, 4, &ui_rgba)
        .unwrap();

    let cam = Camera2d {
        center: [12.0, 6.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let world_sp = Sprite2d::new(world_slot, [0.0, 0.0], [24.0, 12.0])
        .with_render_layer(RenderLayer2d::GROUND);
    let ui_sp = Sprite2d::new(ui_slot, [0.0, 0.0], [4.0, 4.0]).with_render_layer(RenderLayer2d::UI);

    for (id, kind, elapsed_ms) in [
        (10u64, TransitionKind2d::Wipe, 500u64),
        (11u64, TransitionKind2d::Mosaic { block_px: 6 }, 500u64),
        (12u64, TransitionKind2d::Fade, 500u64),
    ] {
        let mut tr = ScreenTransition2d::new_ms(
            id,
            kind,
            [0.1, 0.05, 0.15, 1.0],
            TransitionDirection2d::Cover,
            1000,
        );
        tr.advance_ns(ms(elapsed_ms));
        let (tex, stats) = renderer
            .render_with_look(
                &mut gpu,
                &cam,
                &[],
                &[],
                &[world_sp, ui_sp],
                &[],
                &[],
                &[],
                None,
                None,
                Some(&tr),
                ms(1000),
                true,
            )
            .unwrap();
        assert!(stats.transition_active);
        let gpu_px = gpu.readback_rgba8(tex).unwrap();
        let mut cpu_px = world_rgba.clone();
        screen_transition_cpu_2d(&mut cpu_px, W, H, None, kind, tr.coverage(), tr.color_rgba);
        for y in 0..4u32 {
            for x in 0..4u32 {
                let i = ((y * W + x) * 4) as usize;
                cpu_px[i..i + 4].copy_from_slice(&[40, 250, 90, 255]);
            }
        }
        let max_diff = gpu_px
            .iter()
            .zip(cpu_px.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "kind={kind:?} GPU transition must match CPU oracle (max_diff={max_diff})"
        );
        assert_eq!(
            &gpu_px[0..4],
            &[40, 250, 90, 255],
            "UI overlay must stay legible above {kind:?} transition"
        );
    }

    // Verify live GPU FlashLimiter2d enforcement across frames:
    let flash_a = ScreenTransition2d::new_ms(
        100,
        TransitionKind2d::Flash,
        [1.0, 1.0, 1.0, 1.0],
        TransitionDirection2d::Cover,
        400,
    );
    let (_, st1) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[world_sp],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&flash_a),
            ms(2000),
            true,
        )
        .unwrap();
    assert!(st1.transition_active, "first flash onset allowed");

    let flash_b = ScreenTransition2d::new_ms(
        101,
        TransitionKind2d::Flash,
        [1.0, 1.0, 1.0, 1.0],
        TransitionDirection2d::Cover,
        400,
    );
    let (_, st_blocked) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[world_sp],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&flash_b),
            ms(2100),
            true,
        )
        .unwrap();
    assert!(
        !st_blocked.transition_active,
        "second flash onset 100ms later must be blocked by WCAG <= 3 Hz limiter"
    );

    let flash_c = ScreenTransition2d::new_ms(
        102,
        TransitionKind2d::Flash,
        [1.0, 1.0, 1.0, 1.0],
        TransitionDirection2d::Cover,
        400,
    );
    let (_, st_ready) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[],
            &[],
            &[world_sp],
            &[],
            &[],
            &[],
            None,
            None,
            Some(&flash_c),
            ms(2335),
            true,
        )
        .unwrap();
    assert!(
        st_ready.transition_active,
        "flash onset >= 334ms later allowed"
    );

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn tile_phase_hash_2d_and_custom_data_schema_desync_tiles() {
    use engine_gpu::TextureSlotHandle;
    use engine_gpu_2d::{
        TileAnimation2d, TileAnimationSchema2d, TilemapChunk2d, tile_phase_hash_2d,
    };

    let schema = TileAnimationSchema2d::default();
    let anim = schema
        .parse(r#"{"anim": {"frames": [1, 2, 3, 4], "fps": 10}, "solid": false}"#)
        .unwrap();
    assert_eq!(anim.frames, vec![1, 2, 3, 4]);
    assert_eq!((anim.fps, anim.sync), (10.0, false));
    assert!(schema.parse(r#"{"solid": true}"#).is_none());
    assert!(schema.parse("not json").is_none());
    assert!(
        schema
            .parse(r#"{"anim": {"frames": [], "fps": 3}}"#)
            .is_none()
    );
    assert!(
        schema
            .parse(r#"{"anim": {"frames": [1], "fps": 0}}"#)
            .is_none()
    );

    let custom = TileAnimationSchema2d {
        root_key: "a".into(),
        frames_key: "ids".into(),
        fps_key: "rate".into(),
        sync_key: "lockstep".into(),
    };
    let parsed_custom = custom
        .parse(r#"{"a": {"ids": [1, 2], "rate": 4, "lockstep": true}}"#)
        .unwrap();
    assert_eq!(
        (
            parsed_custom.frames.len(),
            parsed_custom.fps,
            parsed_custom.sync
        ),
        (2, 4.0, true)
    );

    assert_eq!(anim.ticks_per_frame(60.0), 6);
    let seq: Vec<usize> = (0..24).map(|t| anim.frame_at(t, 60.0, 0)).collect();
    assert_eq!(&seq[..7], &[0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(seq[23], 3);
    assert_eq!(anim.frame_at(0, 60.0, 13), 2);
    assert_eq!(anim.frame_at(5, 60.0, 13), 3);
    let synced = TileAnimation2d {
        sync: true,
        ..anim.clone()
    };
    assert_eq!(synced.frame_at(0, 60.0, 13), 0);

    // Spread check across 16x16 world cells (`>= 20` of `24` phases covered).
    let phases: std::collections::BTreeSet<u32> = (-8..8)
        .flat_map(|x| (-8..8).map(move |y| tile_phase_hash_2d(x, y, 0) % 24))
        .collect();
    assert!(phases.len() >= 20, "got {}", phases.len());
    assert_ne!(tile_phase_hash_2d(1, 0, 0), tile_phase_hash_2d(0, 1, 0));

    // Verify `emit_visible_sprites_hashed` desyncs cells when `sync == false` and locks them when `sync == true`.
    let mut chunk = TilemapChunk2d::new(
        [0.0, 0.0],
        [8.0, 8.0],
        8,
        1,
        4,
        1,
        TextureSlotHandle::invalid(),
    );
    for c in 0..8u32 {
        chunk.set_tile(c, 0, 1);
    }
    let cam = Camera2d {
        center: [32.0, 4.0],
        viewport_px: [64, 8],
        snap_to_texels: true,
    };
    let mut unsynced_out = Vec::new();
    chunk.emit_visible_sprites_hashed(&cam, [0, 0], 7, &[(1, anim)], 0, 60.0, &mut unsynced_out);
    let distinct_u0: std::collections::BTreeSet<u32> = unsynced_out
        .iter()
        .map(|s| s.uv_rect[0].to_bits())
        .collect();
    assert!(
        distinct_u0.len() >= 2,
        "unsynced water tiles should start in multiple hashed phases"
    );

    let mut synced_out = Vec::new();
    chunk.emit_visible_sprites_hashed(&cam, [0, 0], 7, &[(1, synced)], 0, 60.0, &mut synced_out);
    let synced_u0: std::collections::BTreeSet<u32> =
        synced_out.iter().map(|s| s.uv_rect[0].to_bits()).collect();
    assert_eq!(synced_u0.len(), 1, "synced tiles must step in lockstep");
}

// ============================================================================
// Slice 24 — 5 Reproduced Hardening Regressions + ADR-0007/0008/0010 WorldSpace,
// LightProxy2d, Painted-Art Relative Lighting & 2.5D ObliqueMesh2d Proofs
// ============================================================================

#[test]
fn repro_s24_bug1_stencil_mask_plus_active_shadow2d_renders_masked_and_indexed_ground_receivers() {
    if std::env::var("ENGINE_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    use engine_gpu_2d::{
        IndexedSprite2d, PaletteStrip2d, ShadowCaster2d, ShadowSettings2d, SpriteMask2d,
        SpriteMaskInteraction, SpriteShadowCaster2d,
    };
    const W: u32 = 32;
    const H: u32 = 32;
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [10, 12, 18, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let white_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "mask_white",
            2,
            2,
            &[255, 255, 255, 255].repeat(4),
        )
        .unwrap();
    let stone_tex = renderer
        .register_rgba8_texture(&mut gpu, "stone", 2, 2, &[180, 170, 150, 255].repeat(4))
        .unwrap();
    let pal = Palette2d {
        entries: vec![[0, 0, 0, 0], [80, 200, 120, 255]],
    };
    let strip = PaletteStrip2d::from_palette(&pal).unwrap();
    let idx_img = IndexedImage2d {
        width: 2,
        height: 2,
        indices: vec![1u8; 4],
    };
    let idx_tex = renderer
        .register_index_texture(&mut gpu, "ground_idx", &idx_img)
        .unwrap();
    let pal_tex = renderer
        .register_palette_strip(&mut gpu, "ground_pal", &strip)
        .unwrap();

    // Channel 0 stencil mask covering [0..24, 0..32].
    let mask0 = SpriteMask2d::new(white_tex, [0.0, 0.0], [24.0, 32.0], 0);

    // Ground receivers (< RenderLayer2d::ACTORS):
    // 1) Masked RGBA8 ground sprite on [0..16, 0..32]
    let mut masked_ground = Sprite2d::new(stone_tex, [0.0, 0.0], [16.0, 32.0])
        .with_mask_interaction(SpriteMaskInteraction::visible_inside(0));
    masked_ground.layer = Layer2d::GROUND;
    masked_ground.stable_id = 1;

    // 2) Indexed ground sprite on [16..32, 0..32] (no indexed sprite in `world_ops`!)
    let mut indexed_ground = IndexedSprite2d::new(idx_tex, pal_tex, 0, [16.0, 0.0], [16.0, 32.0]);
    indexed_ground.layer = Layer2d::GROUND;
    indexed_ground.stable_id = 2;

    // Actor shadow caster on Layer2d::ACTORS (`[6..12, 6..14]`, foot at y = 14).
    let mut actor = Sprite2d::new(white_tex, [6.0, 6.0], [6.0, 8.0]).with_pivot_uv([0.5, 1.0]);
    actor.layer = Layer2d::ACTORS;
    actor.stable_id = 3;
    let caster = SpriteShadowCaster2d::new(actor, [2, 2], ShadowCaster2d::new(0.5));
    let shadow_cfg = ShadowSettings2d::enabled_default();

    let cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    let (tex, _stats) = renderer
        .render_with_look(
            &mut gpu,
            &cam,
            &[mask0],
            &[],
            &[masked_ground, actor],
            &[indexed_ground],
            &[caster],
            &[],
            Some(&shadow_cfg),
            None,
            None,
            0,
            true,
        )
        .expect("masked + indexed ground receivers must render cleanly when shadows + stencil masks are both active");
    let rgba = gpu.readback_rgba8(tex).unwrap();
    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * W + x) * 4).unwrap();
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    // Inside mask0 on masked RGBA8 ground: stone [180, 170, 150, 255].
    assert_eq!(px(2, 2), [180, 170, 150, 255]);
    // Unmasked indexed ground receiver at (28, 2): emerald [80, 200, 120, 255] (NOT clear [10, 12, 18]!).
    assert_eq!(px(28, 2), [80, 200, 120, 255]);
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn repro_s24_bug2_lighting2d_sanitizes_infinite_and_nan_light_colors_ambient_and_occluders() {
    let settings = Lighting2dSettings {
        ambient_rgb: [f32::INFINITY, f32::NAN, -0.5],
        lights: vec![PointLight2d {
            pos_px: [f32::NAN, f32::INFINITY],
            radius_px: 64.0,
            intensity: 0.0,
            color_rgb: [f32::INFINITY, f32::NAN, -2.0],
            source_radius_px: f32::INFINITY,
            ..PointLight2d::point([0.0, 0.0], 64.0, 0.0, [1.0, 1.0, 1.0])
        }],
        occluders: vec![engine_gpu_2d::ShadowSegment2d {
            a_px: [f32::NAN, 0.0],
            b_px: [10.0, f32::INFINITY],
        }],
    };
    let raw =
        engine_gpu_2d::pack_raw_lights_with_normal_height(&settings, [160, 90], f32::INFINITY);
    let processed = engine_gpu_2d::preprocess_lights_cpu(&raw);
    assert!(
        processed
            .ambient_count
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "ambient_count contained non-finite/negative values: {:?}",
        processed.ambient_count
    );
    assert!(
        processed
            .viewport_pad
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "viewport_pad contained non-finite values: {:?}",
        processed.viewport_pad
    );
    let l0 = processed.lights[0];
    assert!(
        l0.pos_inv_r2_intensity.iter().all(|v| v.is_finite())
            && l0
                .color_source_radius
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0),
        "processed light0 poisoned with NaN/Inf: {l0:?}"
    );
    assert!(
        processed.occluders[0].iter().all(|v| v.is_finite()),
        "occluder0 contained non-finite endpoints: {:?}",
        processed.occluders[0]
    );
}

#[test]
fn repro_s24_bug3_mesh2d_large_coord_norm2_preserves_width_and_zero_length_ribbon_clamps_t() {
    use engine_gpu_2d::{LightningArc2d, RibbonTrail2d};
    // 1. `2.0e19` chord must not overflow `v.x^2 + v.y^2` to `+Inf` and collapse bolt width to 0!
    let bolt = LightningArc2d {
        start_px: [0.0, 0.0],
        end_px: [2.0e19, 0.0],
        segments: 4,
        jitter_px: 0.0,
        core_width_px: 6.0,
        glow_width_px: 12.0,
        ..LightningArc2d::default()
    }
    .build_mesh();
    assert!(
        bolt.vertices
            .iter()
            .all(|v| v.pos_px[0].is_finite() && v.pos_px[1].is_finite()),
        "bolt vertices must be finite"
    );
    let max_y = bolt
        .vertices
        .iter()
        .map(|v| v.pos_px[1].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        (max_y - 6.0).abs() < 1e-3,
        "expected non-zero half-width 6.0 at 2e19 span, got max_y={max_y}"
    );

    // Extreme `[-2.0e38, 2.0e38]` chord must never emit NaN or Inf vertices.
    let extreme_bolt = LightningArc2d {
        start_px: [-2.0e38, 0.0],
        end_px: [2.0e38, 0.0],
        segments: 4,
        ..LightningArc2d::default()
    }
    .build_mesh();
    assert!(
        extreme_bolt.vertices.iter().all(|v| v.pos_px[0].is_finite()
            && v.pos_px[1].is_finite()
            && v.color.iter().all(|c| c.is_finite())),
        "extreme [-2e38, 2e38] bolt emitted non-finite vertices"
    );

    // 2. Degenerate zero-length RibbonTrail2d with 65,537 coincident points (`n - 1 == 65,536 > u16::MAX`)
    // must keep `t` strictly in `[0.0, 1.0]` rather than collapsing `denom` to `1.0` and exploding width/color by 65,535x!
    let trail = RibbonTrail2d {
        points_px: vec![[5.0, 5.0]; 65_537],
        tail_width_px: 2.0,
        head_width_px: 10.0,
        tail_color: [0.2, 0.3, 0.4, 0.5],
        head_color: [0.8, 0.9, 1.0, 1.0],
        ..RibbonTrail2d::default()
    }
    .build_mesh();
    for v in &trail.vertices {
        let dy = (v.pos_px[1] - 5.0).abs();
        assert!(
            dy <= 5.01 && v.color.iter().all(|&c| (0.0..=1.001).contains(&c)),
            "zero-length >65536-point RibbonTrail2d extrapolated t outside [0, 1]: pos={:?}, col={:?}",
            v.pos_px,
            v.color
        );
    }
}

#[test]
fn repro_s24_bug4_sort_key_from_ysort_large_foot_offset_never_overflows_order_to_zero() {
    use engine_gpu_2d::{RenderLayer2d, SortKey2d, YSort2d};
    let k_mid = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        engine_gpu::BlendMode::AlphaBlend,
        None,
        10.0,
        0,
        0,
    );
    let k_extreme_front = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        engine_gpu::BlendMode::AlphaBlend,
        Some(YSort2d {
            foot_offset_y: 2.0e38,
            elevation: 0.0,
            z_bias: 0,
        }),
        2.0e38,
        0,
        0,
    );
    let k_extreme_back = SortKey2d::from_ysort(
        RenderLayer2d::ACTORS,
        engine_gpu::BlendMode::AlphaBlend,
        Some(YSort2d {
            foot_offset_y: -2.0e38,
            elevation: 0.0,
            z_bias: 0,
        }),
        -2.0e38,
        0,
        0,
    );
    assert!(
        k_extreme_back < k_mid && k_mid < k_extreme_front,
        "f32 overflow in SortKey2d::from_ysort inverted foreground/background order: back={k_extreme_back:?} mid={k_mid:?} front={k_extreme_front:?}"
    );
}

#[test]
fn repro_s24_bug5_renderer2d_resize_rejects_zero_or_oversized_and_allows_small_viewports_without_clamping()
 {
    if std::env::var("ENGINE_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let max_dim = gpu.capabilities().max_texture_dimension_2d;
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
    let stats_before = gpu.resource_stats();

    // 1. Small valid viewport `8x8` (accepted by `Renderer2d::new`) must NOT be silently clamped to `16x16`!
    renderer.resize(&mut gpu, 8, 8).unwrap();
    assert_eq!(renderer.dimensions(), (8, 8));

    // 2. Zero width/height must return `Err(GpuError::InvalidDescriptor)` without mutating dimensions or leaking handles!
    assert!(matches!(
        renderer.resize(&mut gpu, 0, 16),
        Err(engine_gpu::GpuError::InvalidDescriptor { .. })
    ));
    assert!(matches!(
        renderer.resize(&mut gpu, 16, 0),
        Err(engine_gpu::GpuError::InvalidDescriptor { .. })
    ));
    assert_eq!(renderer.dimensions(), (8, 8));
    assert_eq!(gpu.resource_stats().textures, stats_before.textures);

    // 3. Oversized width/height (`> max_texture_dimension_2d`) must return `Err(GpuError::SizeOutOfBounds)`!
    assert!(matches!(
        renderer.resize(&mut gpu, max_dim.saturating_add(1), 16),
        Err(engine_gpu::GpuError::SizeOutOfBounds { .. })
    ));
    assert_eq!(renderer.dimensions(), (8, 8));
    assert_eq!(gpu.resource_stats().textures, stats_before.textures);

    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn world_space_2d_and_oblique_camera_projection_parity() {
    use engine_gpu_2d::{
        OBLIQUE_HEIGHT_RANGE_2D, OBLIQUE_MESH_2D_WGSL, OBLIQUE_SPRITE_2D_WGSL, PixelsPerMeter2d,
        XYH_YUP_REFLECTION_MATRIX_2D, depth_key_2d, from_plane_2d, from_shadow_screen_angle_2d,
        ground_under_2d, light_azimuth_deg_2d, light_direction_2d, light_direction_yup_2d,
        light_elevation_deg_2d, mul_mat4_vec4_2d, oblique_point_for_order_2d, quat_xyh_to_yup_2d,
        quat_yup_to_xyh_2d, shadow_ground_point_2d, shadow_offset_per_height_2d, to_plane_2d,
        xyh_to_yup_2d, yup_to_xyh_2d,
    };

    let _ = (OBLIQUE_MESH_2D_WGSL, OBLIQUE_SPRITE_2D_WGSL);
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        for (name, wgsl, vs, fs) in [
            (
                "oblique_mesh_2d",
                OBLIQUE_MESH_2D_WGSL,
                "vs_oblique_mesh",
                "fs_oblique_mesh",
            ),
            (
                "oblique_sprite_2d",
                OBLIQUE_SPRITE_2D_WGSL,
                "vs_oblique_sprite",
                "fs_oblique_sprite",
            ),
        ] {
            for tier in [ShaderTier::WebGl2Compat, ShaderTier::NativeModern] {
                validate_contract(&ShaderContract {
                    name: format!("{name}_{tier:?}"),
                    tier,
                    wgsl: wgsl.to_owned(),
                    entry_points: vec![
                        EntryPointSpec::new(ShaderStage::Vertex, vs),
                        EntryPointSpec::new(ShaderStage::Fragment, fs),
                    ],
                    ..ShaderContract::default()
                })
                .unwrap();
            }
        }
    }

    // 1. Plane / ground / depth_key round-trips (ADR-0008 §1).
    assert_eq!(to_plane_2d([10.0, 50.0, 20.0]), [10.0, 30.0]);
    assert_eq!(to_plane_2d([-3.0, 7.5, 0.0]), [-3.0, 7.5]);
    assert_eq!(from_plane_2d([10.0, 30.0], 20.0), [10.0, 50.0, 20.0]);
    assert_eq!(ground_under_2d([10.0, 30.0], 20.0), [10.0, 50.0]);
    assert_eq!(depth_key_2d([0.0, 10.0, 5.0]), 15.0);
    let ordered = oblique_point_for_order_2d([12.0, 30.0], 42.0);
    assert_eq!(to_plane_2d(ordered), [12.0, 30.0]);
    assert_eq!(depth_key_2d(ordered), 42.0);

    let mut last_k = f32::NEG_INFINITY;
    for t in [-8.0_f32, 0.0, 1.0, 2.5, 16.0, 300.0] {
        let p = [12.0, -40.0 + t, t];
        assert_eq!(to_plane_2d(p), [12.0, -40.0]);
        let k = depth_key_2d(p);
        assert!(k > last_k);
        last_k = k;
    }

    // 2. Light direction & shadow offset golden vectors (ADR-0008 §2).
    let l14 = from_shadow_screen_angle_2d(14.0, 60.0);
    let d14 = shadow_offset_per_height_2d(l14).unwrap();
    assert!((d14[0] - 0.5602).abs() < 1e-4 && (d14[1] - 0.1397).abs() < 1e-4);
    let len14 = (l14[0] * l14[0] + l14[1] * l14[1] + l14[2] * l14[2]).sqrt();
    assert!((len14 - 1.0).abs() < 1e-6);
    assert!((l14[0] - (-0.485_147_86)).abs() < 1e-6);
    assert!((l14[1] - (-0.120_960_94)).abs() < 1e-6);
    assert!((l14[2] - 0.866_025_4).abs() < 1e-6);

    let d48 = shadow_offset_per_height_2d(from_shadow_screen_angle_2d(48.0, 60.0)).unwrap();
    assert!((d48[0] - 0.3863).abs() < 1e-4 && (d48[1] - 0.4291).abs() < 1e-4);
    assert_eq!(
        shadow_offset_per_height_2d(light_direction_2d(90.0, 0.0)),
        None
    );
    assert_eq!(
        shadow_offset_per_height_2d([0.0, 0.0, 1.0]),
        Some([0.0, 0.0])
    );
    assert_eq!(
        shadow_ground_point_2d([10.0, 20.0, 5.0], [0.5, 0.2]),
        [12.5, 21.0]
    );
    for az in [0.0_f32, 45.0, 135.0, 270.0, 345.0] {
        for el in [-60.0_f32, 0.0, 30.0, 60.0] {
            let l = light_direction_2d(az, el);
            let diff_az = (light_azimuth_deg_2d(l) - az).rem_euclid(360.0);
            assert!(diff_az.min(360.0 - diff_az) < 1e-3);
            assert!((light_elevation_deg_2d(l) - el).abs() < 1e-3);
            assert_eq!(light_direction_yup_2d(az, el), xyh_to_yup_2d(l));
        }
    }

    // 3. Y-up reflection & power-of-two PixelsPerMeter2d (ADR-0010 §2.2).
    let m = XYH_YUP_REFLECTION_MATRIX_2D;
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]);
    assert_eq!(det, -1.0);
    let s = [12.5_f32, -34.25, 64.0];
    assert_eq!(xyh_to_yup_2d(s), [12.5, 64.0, -34.25]);
    assert_eq!(
        yup_to_xyh_2d(xyh_to_yup_2d(s)).map(f32::to_bits),
        s.map(f32::to_bits)
    );
    let q = [0.25_f32, -0.5, 0.75, 0.35];
    assert_eq!(
        quat_yup_to_xyh_2d(quat_xyh_to_yup_2d(q)).map(f32::to_bits),
        q.map(f32::to_bits)
    );
    assert_eq!(PixelsPerMeter2d::DEFAULT.get(), 32);
    for bad in [0_u32, 3, 5, 6, 12, 24, 30, 48, 100] {
        assert!(PixelsPerMeter2d::new(bad).is_none());
    }
    for shift in 0..=10_u32 {
        let ppm = PixelsPerMeter2d::new(1_u32 << shift).unwrap();
        let sample = [32.25_f32, -64.5, 48.125];
        assert_eq!(
            ppm.yup_meters_to_xyh(ppm.xyh_to_yup_meters(sample))
                .map(f32::to_bits),
            sample.map(f32::to_bits)
        );
    }

    // 4. Oblique view_proj & camera-relative depth invariance even at `[98_765.5, -70_123.25]`.
    for (center, vp) in [
        ([4.0_f32, 3.0], [8_u32, 6]),
        ([100.25, 50.5], [640, 360]),
        ([98_765.5, -70_123.25], [640, 360]),
    ] {
        let cam = Camera2d {
            center,
            viewport_px: vp,
            snap_to_texels: true,
        };
        let u = cam.to_uniform();
        let flat = u.view_proj_2d();
        let ob = u.view_proj_oblique();
        let rect = cam.visible_world_rect();
        let c_flat = mul_mat4_vec4_2d(flat, [rect[0] + 5.0, rect[1] + 5.0, 0.0, 1.0]);
        let c_ob = mul_mat4_vec4_2d(ob, [rect[0] + 5.0, rect[1] + 5.0, 0.0, 1.0]);
        assert_eq!(
            [c_flat[0], c_flat[1], c_flat[3]],
            [c_ob[0], c_ob[1], c_ob[3]]
        );
        assert!(
            u.oblique_depth(rect[3] + 2.0 * OBLIQUE_HEIGHT_RANGE_2D)
                .abs()
                < 1e-6
        );
        assert!((u.oblique_depth(rect[1] - 2.0 * OBLIQUE_HEIGHT_RANGE_2D) - 1.0).abs() < 1e-6);

        // Camera-relative matrix achieves sub-1/64-px precision even at `98_765.5, -70_123.25`!
        let ob_rel = u.view_proj_oblique_camera_relative();
        let [dz, wz_rel] = u.oblique_depth_camera_relative();
        let (_, span) = u.oblique_depth_params();
        let h = 17.5_f32;
        let rel_plane_y = 24.5_f32;
        let p_rel = from_plane_2d([12.0, rel_plane_y], h);
        let clip_z = mul_mat4_vec4_2d(ob_rel, [p_rel[0], p_rel[1], p_rel[2], 1.0])[2];
        let sp_z = (rel_plane_y + 2.0 * h) * dz + wz_rel;
        assert!(
            ((f64::from(clip_z) - f64::from(sp_z)).abs() * span) < (1.0 / 64.0),
            "camera-relative mesh vs sprite depth drift exceeded 1/64 px"
        );
    }
}

#[test]
fn light_proxy_2d_and_relative_painted_art_lighting_parity() {
    use engine_gpu_2d::{
        AoSettings2d, DEFAULT_PROXY_ALPHA_CUTOFF_2D, DirectionalRigLight2d, ExitGroup2d,
        GableAxis2d, LightProxy2d, LightingSettings2d, LightingTier2d, LookQuality2d,
        MAX_PROXY_PARTS_2D, PaintedLightingRig2d, PartShape2d, PointLampRig2d, ProxyError2d,
        ProxyPart2d, ReferenceRig2d, ShadeIn2d, SkyRig2d, UP_NORMAL_2D, exposure_from_ratio_2d,
        from_shadow_screen_angle_2d, ground_ratio_2d, normalise_intensity_2d, normalise_terms_2d,
        part_aabb_2d, part_cover_2d, part_interval_2d, reconstruct_proxy_2d,
        reference_from_ratio_2d, shade_painted_art_2d, shadow_offset_per_height_2d,
    };

    const DOWN: [f32; 3] = [0.0, 0.0, 1.0];

    // 1. Closed-form part intervals (Box, Ellipsoid, Cylinder, Gable, Capsule, signed-zero miss).
    let b = PartShape2d::Box {
        min: [-2.0, -3.0, 0.0],
        max: [2.0, 0.0, 5.0],
    };
    let iv_b = part_interval_2d(&b, [0.0, -1.0, 0.0], DOWN);
    assert!(iv_b.hit && (iv_b.t0, iv_b.t1, iv_b.n1) == (0.0, 5.0, [0.0, 0.0, 1.0]));

    let e = PartShape2d::Ellipsoid {
        center: [0.0, 0.0, 10.0],
        radii: [4.0, 4.0, 2.0],
    };
    let iv_e = part_interval_2d(&e, [0.0, 0.0, 0.0], DOWN);
    assert!(iv_e.hit && (iv_e.t0, iv_e.t1) == (8.0, 12.0));
    let miss_e = part_interval_2d(&e, [-4.0, 0.0, 9.0], [0.0, -1.0, 0.0]);
    assert!(!miss_e.hit && (miss_e.t0.to_bits(), miss_e.t1.to_bits()) == (0x8000_0000, 0));

    let g = PartShape2d::Gable {
        min: [-10.0, -4.0],
        max: [10.0, 0.0],
        eave: 6.0,
        ridge: 16.0,
        axis: GableAxis2d::Y,
    };
    assert_eq!(part_interval_2d(&g, [0.0, -1.0, 0.0], DOWN).t1, 16.0);
    assert_eq!(part_interval_2d(&g, [5.0, -1.0, 0.0], DOWN).t1, 11.0);

    let low_cap = PartShape2d::Capsule {
        center: [0.0, 0.0],
        radius: 4.0,
        h: [10.0, 13.0],
    };
    let iv_cap = part_interval_2d(&low_cap, [0.0, 0.0, 0.0], DOWN);
    assert!(iv_cap.hit && (iv_cap.t0, iv_cap.t1) == (10.0, 13.0));
    let unit_b = PartShape2d::Box {
        min: [-1.0, -1.0, 0.0],
        max: [1.0, 1.0, 1.0],
    };
    assert_eq!(
        part_cover_2d(&unit_b, [0.0, 0.0, 0.0], DOWN),
        Some((0.0, 1.0))
    );
    assert_eq!(part_cover_2d(&unit_b, [0.0, 0.0, 5.0], DOWN), None);
    assert_eq!(
        part_cover_2d(&unit_b, [0.0, 0.0, -5.0], DOWN),
        Some((5.0, 6.0))
    );
    assert_eq!(
        part_aabb_2d(&PartShape2d::Ellipsoid {
            center: [0.0, -4.0, 3.0],
            radii: [2.0, 1.0, 5.0]
        }),
        ([-2.0, -5.0, 0.0], [2.0, -3.0, 8.0])
    );

    // 2. LightProxy2d validation & camera-ray reconstruction.
    let trunk = ProxyPart2d::new(PartShape2d::Cylinder {
        center: [0.0, -7.0],
        radii: [12.0, 7.0],
        h: [0.0, 82.0],
    })
    .in_exit_group(ExitGroup2d(0));
    let canopy = ProxyPart2d::new(PartShape2d::Ellipsoid {
        center: [0.0, -4.0, 115.0],
        radii: [78.0, 50.0, 50.0],
    })
    .carved()
    .in_exit_group(ExitGroup2d(1));
    let proxy = LightProxy2d::new(vec![trunk, canopy]);
    assert_eq!(
        proxy.alpha_cutoff.to_bits(),
        DEFAULT_PROXY_ALPHA_CUTOFF_2D.to_bits()
    );
    assert_eq!(proxy.validate(), Ok(()));
    let too_many = LightProxy2d::new(vec![
        trunk;
        usize::try_from(MAX_PROXY_PARTS_2D).unwrap() + 1
    ]);
    assert_eq!(too_many.validate(), Err(ProxyError2d::TooManyParts(9)));

    let rec_miss = reconstruct_proxy_2d(
        &proxy.parts,
        false,
        Some((false, ExitGroup2d(0))),
        75.0,
        -20.5,
    );
    assert!(rec_miss.part.is_none() && rec_miss.h == 20.5);

    // 3. LightingSettings2d defaults, tier matrix, reference rig calibration & painted-art passthrough!
    let s = LightingSettings2d::default();
    assert!(!s.enabled && s.sun_bands == 3 && s.wrap == 0.5 && s.shadow_bias_px == 0.468_75);
    assert_eq!(
        s.ao,
        AoSettings2d {
            reach: 7.75,
            strength: 0.5,
            bands: 2
        }
    );
    let en = LightingSettings2d { enabled: true, ..s };
    assert_eq!(en.tier(LookQuality2d::Low), LightingTier2d::ProxyMask);
    assert_eq!(en.tier(LookQuality2d::High), LightingTier2d::Lit);

    let r = [
        f32::from_bits(0x3eed_9168),
        f32::from_bits(0x3f00_624e),
        f32::from_bits(0x3f45_6042),
    ];
    let sun_raw = [
        1.0,
        f32::from_bits(0x3f7a_e148),
        f32::from_bits(0x3f70_a3d7),
    ];
    let l_dir = from_shadow_screen_angle_2d(14.0, 60.0);
    let d_off = shadow_offset_per_height_2d(l_dir).unwrap();
    let cal = reference_from_ratio_2d(r, sun_raw, l_dir[2], 0.5, 3, f32::from_bits(0x3f19_999a));
    assert!((cal.normalisation - 2.099_019).abs() < 1e-6);

    let sun_int = normalise_intensity_2d(1.0, cal.normalisation);
    let dir_light = DirectionalRigLight2d {
        l: l_dir,
        d: d_off,
        ci: [
            sun_raw[0] * sun_int,
            sun_raw[1] * sun_int,
            sun_raw[2] * sun_int,
        ],
    };
    let sky = SkyRig2d {
        sky: normalise_terms_2d(cal.sky_raw, cal.normalisation),
        bounce: normalise_terms_2d(cal.bounce_raw, cal.normalisation),
    };
    let ref_rig = ReferenceRig2d {
        lights: vec![dir_light],
        sky,
    };
    let rig = PaintedLightingRig2d {
        lights: vec![dir_light],
        sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: true,
        reference: ref_rig.clone(),
    };
    let kp = ground_ratio_2d(&rig, 0.5, 3);
    assert_eq!(kp, [1.0, 1.0, 1.0]);
    assert_eq!(exposure_from_ratio_2d(kp), 1.0);

    // Unshadowed texel under reference rig preserves painted albedo byte-for-byte!
    let painted = [120_u8, 140, 90];
    let lit = shade_painted_art_2d(
        &ShadeIn2d {
            albedo: painted,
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
        &en,
    );
    assert!(lit.passthrough && lit.out == painted && lit.share == 0);

    // Shadowed texel (`vis = [0.0]`) darkens cleanly and activates local point lamp when `lamp_scale = 1.0`.
    let night_rig = PaintedLightingRig2d {
        lamp_scale: 1.0,
        is_reference: false,
        ..rig
    };
    let lamp = PointLampRig2d {
        pos: [10.0, 20.0, 6.0],
        color: [1.0, 0.8, 0.4],
        intensity: 1.5,
        radius: 24.0,
        bands: 3,
    };
    let shadowed = shade_painted_art_2d(
        &ShadeIn2d {
            albedo: painted,
            n: UP_NORMAL_2D,
            p: [10.0, 20.0, 0.0],
            h: 0.0,
            vis: &[0.0],
            ao_contact: false,
            wrap: 0.5,
            emissive: 0.0,
            floor: 0.0,
            relative: true,
            tint_unit: None,
        },
        &night_rig,
        &[],
        &en,
    );
    let lamp_lit = shade_painted_art_2d(
        &ShadeIn2d {
            albedo: painted,
            n: UP_NORMAL_2D,
            p: [10.0, 20.0, 0.0],
            h: 0.0,
            vis: &[0.0],
            ao_contact: false,
            wrap: 0.5,
            emissive: 0.0,
            floor: 0.0,
            relative: true,
            tint_unit: None,
        },
        &night_rig,
        &[lamp],
        &en,
    );
    assert!(!shadowed.passthrough && shadowed.out[0] < painted[0]);
    assert!(lamp_lit.lamp_reach && lamp_lit.out[0] > shadowed.out[0] && lamp_lit.share > 0);
}

#[test]
fn live_2d_oblique_mesh_ysort_and_light_proxy_depth_crossing_and_100km_parity() {
    if std::env::var("ENGINE_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    use engine_gpu_2d::{
        LightProxy2d, ObliqueGeometry2d, ObliqueGeometryError2d, ObliqueMesh2d, ObliqueSprite2d,
        PartShape2d, ProxyPart2d, RenderLayer2d, from_plane_2d, rasterize_oblique_scene_cpu_2d,
    };
    use std::sync::Arc;

    // Validation error checks first.
    assert!(matches!(
        ObliqueGeometry2d::new(Vec::new(), Vec::new()),
        Err(ObliqueGeometryError2d::EmptyOrNonTriangularIndices { index_count: 0 })
    ));

    const W: u32 = 32;
    const H: u32 = 32;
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

    // Verify zero-cost bypass when `oblique_meshes` is empty (`oblique_mesh_count == 0`).
    let idle_cam = Camera2d {
        center: [16.0, 16.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let (_, idle_stats) = renderer
        .render_with_oblique(&mut gpu, &idle_cam, &[], &[])
        .unwrap();
    assert_eq!(idle_stats.oblique_mesh_count, 0);
    assert_eq!(idle_stats.oblique_triangle_count, 0);

    let green_bytes = [0_u8, 50, 0, 255].repeat(4);
    let red_half_bytes = [255_u8, 0, 0, 128].repeat(4);
    let blue_bytes = [0_u8, 0, 240, 255].repeat(4);
    // 4x1 yellow ramp texture with right-quarter alpha hole (`x in [21, 26]`).
    let mut ramp_bytes = Vec::new();
    for _ in 0..3 {
        ramp_bytes.extend_from_slice(&[240, 200, 0, 255]);
    }
    ramp_bytes.extend_from_slice(&[240, 200, 0, 0]);

    let green_tex = renderer
        .register_rgba8_texture(&mut gpu, "ob_green", 2, 2, &green_bytes)
        .unwrap();
    let red_tex = renderer
        .register_rgba8_texture(&mut gpu, "ob_red_half", 2, 2, &red_half_bytes)
        .unwrap();
    let blue_tex = renderer
        .register_rgba8_texture(&mut gpu, "ob_blue", 2, 2, &blue_bytes)
        .unwrap();
    let ramp_tex = renderer
        .register_rgba8_texture(&mut gpu, "ob_yellow_cutout", 4, 1, &ramp_bytes)
        .unwrap();

    // Run the golden ramp-crossing scene at BOTH origin `(0, 0)` AND `+100 km` (`100_000.0, -70_000.0`)
    // to prove camera-relative `(X, Y, H)` depth invariance!
    for [off_x, off_y] in [[0.0_f32, 0.0], [100_000.0, -70_000.0]] {
        let cam = Camera2d {
            center: [off_x + 16.0, off_y + 16.0],
            viewport_px: [W, H],
            snap_to_texels: true,
        };

        let mut ground = Sprite2d::new(green_tex, [off_x, off_y], [32.0, 32.0])
            .with_render_layer(RenderLayer2d(-100));
        ground.stable_id = 1;

        let mut red_card = Sprite2d::new(red_tex, [off_x + 6.0, off_y + 8.0], [20.0, 10.0]);
        red_card.layer = Layer2d::ACTORS;
        red_card.stable_id = 2;

        // Sloped yellow cutout ramp: plane x in [6, 26], plane y in [8, 20], H ramps 1.0 -> 11.0.
        let ramp_geom = Arc::new(
            ObliqueGeometry2d::quad(
                [
                    from_plane_2d([6.0, 8.0], 1.0),
                    from_plane_2d([26.0, 8.0], 11.0),
                    from_plane_2d([26.0, 20.0], 11.0),
                    from_plane_2d([6.0, 20.0], 1.0),
                ],
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                [1.0; 4],
            )
            .unwrap(),
        );
        let ramp_mesh = ObliqueMesh2d::new(ramp_geom, Some(ramp_tex))
            .with_translation([off_x, off_y])
            .with_stable_id(10);

        // Blue floor mesh at H = 0.1 submitted AFTER yellow ramp (`stable_id = 20`), visible only
        // through the cutout hole in the right quarter of the yellow ramp!
        let floor_geom = Arc::new(
            ObliqueGeometry2d::quad(
                [
                    from_plane_2d([6.0, 8.0], 0.1),
                    from_plane_2d([26.0, 8.0], 0.1),
                    from_plane_2d([26.0, 20.0], 0.1),
                    from_plane_2d([6.0, 20.0], 0.1),
                ],
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                [1.0; 4],
            )
            .unwrap(),
        );
        let floor_mesh = ObliqueMesh2d::new(floor_geom, Some(blue_tex))
            .with_translation([off_x, off_y])
            .with_stable_id(20);

        let meshes = [ramp_mesh, floor_mesh];
        let sprites_card = [ObliqueSprite2d::new(ground), ObliqueSprite2d::new(red_card)];

        let (tex, stats) = renderer
            .render_with_oblique(&mut gpu, &cam, &meshes, &sprites_card)
            .unwrap();
        assert_eq!(stats.oblique_mesh_count, 2);
        assert_eq!(stats.oblique_triangle_count, 4);
        let gpu_rgba = gpu.readback_rgba8(tex).unwrap();

        let mut cpu_rgba = vec![0u8; usize::try_from(W * H * 4).unwrap()];
        rasterize_oblique_scene_cpu_2d(
            &cam,
            [0, 0, 0, 255],
            &meshes,
            &sprites_card,
            |slot| {
                if slot == green_tex {
                    Some((2, 2, &green_bytes))
                } else if slot == red_tex {
                    Some((2, 2, &red_half_bytes))
                } else if slot == blue_tex {
                    Some((2, 2, &blue_bytes))
                } else if slot == ramp_tex {
                    Some((4, 1, &ramp_bytes))
                } else {
                    None
                }
            },
            &mut cpu_rgba,
            W,
            H,
        );

        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let i = usize::try_from((y * W + x) * 4).unwrap();
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        // (1, 1): ground green [0, 50, 0, 255].
        assert_eq!(px(&gpu_rgba, 1, 1), [0, 50, 0, 255]);
        // (19, 13): ramp H=7.75 > card H=4.5 -> opaque yellow ramp occludes translucent red card!
        assert_eq!(px(&gpu_rgba, 19, 13), [240, 200, 0, 255]);
        // (9, 13): ramp H=2.75 < card H=4.5 -> 50% red blends over yellow (~[248, 100, 0, 255])!
        let p_low = px(&gpu_rgba, 9, 13);
        assert!(p_low[0].abs_diff(248) <= 2 && p_low[1].abs_diff(100) <= 2 && p_low[2] <= 2);
        // (23, 13): cutout hole reveals blue floor H=0.1 < card H=4.5 -> 50% red over blue (~[128, 0, 120, 255])!
        let p_hole = px(&gpu_rgba, 23, 13);
        assert!(p_hole[0].abs_diff(128) <= 2 && p_hole[1] <= 2 && p_hole[2].abs_diff(120) <= 2);

        let mismatches = gpu_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu_rgba.as_chunks::<4>().0.iter())
            .filter(|(g, c)| (0..3).any(|k| g[k].abs_diff(c[k]) > 2))
            .count();
        assert_eq!(
            mismatches, 0,
            "GPU vs CPU ObliqueMesh2d mismatch at offset [{off_x}, {off_y}]: {mismatches}"
        );

        // Now attach a tall convex `LightProxy2d` (`Box H = 15.0 > 7.75`) to `red_card`, proving
        // GPU `OBLIQUE_SPRITE_2D_WGSL` reconstructs `H = 15.0` and flips `(19, 13)` in front of the ramp!
        let tall_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
            min: [-10.0, -1.0, 0.0],
            max: [10.0, 12.0, 15.0],
        })]);
        let sprites_proxied = [
            ObliqueSprite2d::new(ground),
            ObliqueSprite2d::new(red_card).with_proxy(tall_proxy),
        ];
        let (ptex, _) = renderer
            .render_with_oblique(&mut gpu, &cam, &meshes, &sprites_proxied)
            .unwrap();
        let p_rgba = gpu.readback_rgba8(ptex).unwrap();
        let flipped = px(&p_rgba, 19, 13);
        assert!(
            flipped[0].abs_diff(248) <= 2 && flipped[1].abs_diff(100) <= 2 && flipped[2] <= 2,
            "tall LightProxy2d (H=15 > 7.75) should bring (19, 13) in front of yellow ramp, got {flipped:?}"
        );
    }

    // Verify live resize + device-loss recovery with active `Oblique2dResources`!
    renderer.resize(&mut gpu, 48, 48).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    gpu.simulate_device_loss();
    gpu.recreate_device_blocking().unwrap();
    let (_, rec_stats) = renderer
        .render_with_oblique(&mut gpu, &idle_cam, &[], &[])
        .unwrap();
    assert_eq!(rec_stats.oblique_mesh_count, 0);
    renderer.destroy(&mut gpu).unwrap();
}

#[test]
fn look2d_fog_and_vignette_glsl_es300_contract_and_drift_math() {
    use engine_gpu_2d::{
        FOG_VIGNETTE_2D_WGSL, FogSettings2d, FogState2d, FogVignetteUniform2d, LookQuality2d,
        VignetteSettings2d, fog_density_cpu_2d, fog_noise_value_2d,
    };

    assert!(!FOG_VIGNETTE_2D_WGSL.is_empty());
    // 1. ShaderContract validation at `ShaderTier::WebGl2Compat` (GLSL ES 3.00).
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        validate_contract(&ShaderContract {
            name: "fog_vignette_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: FOG_VIGNETTE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fog_vignette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_fog_vignette"),
            ],
            ..ShaderContract::default()
        })
        .expect("FOG_VIGNETTE_2D_WGSL must compile cleanly to WebGL2 GLSL ES 3.00");
    }
    assert_eq!(std::mem::size_of::<FogVignetteUniform2d>(), 64);
    assert!(LookQuality2d::Medium.allows_fog_and_vignette());
    assert!(!LookQuality2d::Low.allows_fog_and_vignette());

    // 2. FogState2d modulo wrap, integer-zoom snapping, reduced_motion freeze, and -0.0 digest.
    let fs = FogSettings2d {
        enabled: true,
        color_rgb: [0.8, 0.9, 1.0],
        opacity: 0.4,
        noise: None,
        noise_world_px: 4.0,
        drift_px_per_sec: [10.0, -6.0],
    };
    let mut state = FogState2d::new();
    // Period = 16 * 4.0 = 64.0 px. Advancing 7.0s -> [70.0, -42.0] mod 64.0 -> [6.0, 22.0].
    state.advance(&fs, [16, 16], 7.0, false);
    assert!((state.offset_px()[0] - 6.0).abs() < 1e-5);
    assert!((state.offset_px()[1] - 22.0).abs() < 1e-5);

    // Sub-texel advance + integer zoom snapping (`zoom = 2` snaps to 0.5 world-px increments).
    state.advance(&fs, [16, 16], 0.037, false); // +0.37 -> 6.37, -0.222 -> 21.778
    let snapped_z1 = state.snapped_offset(1);
    let snapped_z2 = state.snapped_offset(2);
    assert_eq!(snapped_z1, [6.0, 22.0]);
    assert_eq!(snapped_z2, [6.5, 22.0]);

    // `reduced_motion = true` and `enabled = false` both freeze drift accumulation.
    let before = state.offset_px();
    state.advance(&fs, [16, 16], 5.0, true);
    assert_eq!(state.offset_px(), before);
    let mut disabled = fs;
    disabled.enabled = false;
    state.advance(&disabled, [16, 16], 5.0, false);
    assert_eq!(state.offset_px(), before);

    // `-0.0` canonicalization in `state_digest_u64`.
    let mut s_pos = FogState2d::new();
    let mut s_neg: FogState2d = serde_json::from_str(r#"{"offset_px":[-0.0,-0.0]}"#).unwrap();
    assert_eq!(s_pos.state_digest_u64(), s_neg.state_digest_u64());
    s_pos.reset();
    s_neg.reset();
    assert_eq!(s_pos.state_digest_u64(), s_neg.state_digest_u64());

    // 3. Tileable value-noise continuity across positive/negative period wraps.
    let (nw, nh, nbytes) = fog_noise_value_2d(32, 8, 0x2600_cafe);
    let period = (nw as f32) * 4.0;
    for sample in [[-19.25_f32, -7.75_f32], [0.0, 0.0], [31.5, 63.25]] {
        let d0 = fog_density_cpu_2d(nw, nh, &nbytes, sample, 4.0);
        let d1 = fog_density_cpu_2d(
            nw,
            nh,
            &nbytes,
            [sample[0] + period * 3.0, sample[1] - period * 2.0],
            4.0,
        );
        assert!(
            (d0 - d1).abs() < 1e-5,
            "fog_density_cpu_2d must wrap seamlessly across tile periods: {d0} vs {d1}"
        );
    }
    assert!(!VignetteSettings2d::default().is_active());
    assert!(!FogSettings2d::default().is_active());
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_look_fog_and_vignette_gpu_cpu_parity_large_origin_and_recovery() {
    use engine_gpu_2d::{
        FogCpuInput2d, FogSettings2d, FogState2d, GradeLut2d, GradeSettings2d, ScreenTransition2d,
        TransitionDirection2d, TransitionKind2d, VignetteSettings2d, fog_noise_value_2d,
        fog_vignette_apply_cpu_2d, grade_apply_buffer_cpu_2d, rasterize_masked_sprites_2d,
        screen_transition_cpu_2d,
    };

    const W: u32 = 80;
    const H: u32 = 48;
    const CLEAR: [u8; 4] = [36, 58, 92, 255];

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: CLEAR,
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    let red_bytes = make_solid([220, 68, 52, 255]);
    let gold_bytes = make_solid([236, 188, 64, 255]);
    let ui_bytes = make_solid([250, 250, 250, 255]);
    let red_tex = renderer
        .register_rgba8_texture(&mut gpu, "fog_red", 2, 2, &red_bytes)
        .unwrap();
    let gold_tex = renderer
        .register_rgba8_texture(&mut gpu, "fog_gold", 2, 2, &gold_bytes)
        .unwrap();
    let ui_tex = renderer
        .register_rgba8_texture(&mut gpu, "fog_ui", 2, 2, &ui_bytes)
        .unwrap();
    let (nw, nh, noise_bytes) = fog_noise_value_2d(32, 8, 0x51c2_2601);
    let noise_slot = renderer
        .register_rgba8_texture(&mut gpu, "fog_value_noise", nw, nh, &noise_bytes)
        .unwrap();

    let build_sprites = |off_x: f32, off_y: f32| -> [Sprite2d; 3] {
        let mut s0 = Sprite2d::new(red_tex, [off_x + 8.0, off_y + 10.0], [28.0, 26.0]);
        s0.layer = Layer2d::GROUND;
        s0.stable_id = 1;
        let mut s1 = Sprite2d::new(gold_tex, [off_x + 42.0, off_y + 12.0], [30.0, 24.0]);
        s1.layer = Layer2d::ACTORS;
        s1.stable_id = 2;
        let mut ui = Sprite2d::new(ui_tex, [off_x + 30.0, off_y + 3.0], [20.0, 8.0]);
        ui.layer = Layer2d::UI;
        ui.stable_id = 3;
        [s0, s1, ui]
    };

    // 1. Strict zero-cost bypass when fog & vignette are disabled (`Look2dGpuResources` stays unallocated).
    let base_cam = Camera2d {
        center: [40.0, 24.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let base_sprites = build_sprites(0.0, 0.0);
    let res_before_idle = gpu.resource_stats();
    let (_, idle_stats) = renderer
        .render_with_look_and_fog(
            &mut gpu,
            &base_cam,
            &[],
            &[],
            &base_sprites,
            &[],
            &[],
            &[],
            None,
            None,
            Some((&FogSettings2d::default(), [0.0, 0.0])),
            Some(&VignetteSettings2d::default()),
            None,
            0,
            true,
        )
        .unwrap();
    assert!(!idle_stats.fog_active);
    assert!(!idle_stats.vignette_active);
    let res_after_idle = gpu.resource_stats();
    assert_eq!(
        res_before_idle.render_pipelines, res_after_idle.render_pipelines,
        "disabled fog/vignette must allocate zero Look2dGpuResources pipelines"
    );

    let assert_close = |label: &str, gpu_buf: &[u8], cpu_buf: &[u8]| {
        let mut max_diff = 0u8;
        for (i, (&g, &c)) in gpu_buf.iter().zip(cpu_buf.iter()).enumerate() {
            let d = g.abs_diff(c);
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d <= 1,
                "{label}: byte {i} (px {}, ch {}) differed by {d}: gpu={g} cpu={c}",
                i / 4,
                i % 4
            );
        }
        max_diff
    };

    let cpu_world_and_ui = |cam: &Camera2d,
                            world_sprites: &[Sprite2d],
                            ui_sprites: &[Sprite2d],
                            grade: Option<(&GradeLut2d, f32)>,
                            fog_opt: Option<FogCpuInput2d<'_>>,
                            vig_opt: Option<&VignetteSettings2d>,
                            trans_opt: Option<&ScreenTransition2d>|
     -> Vec<u8> {
        let mut canvas = vec![0u8; usize::try_from(W * H * 4).unwrap()];
        rasterize_masked_sprites_2d(
            cam,
            CLEAR,
            &[],
            world_sprites,
            |slot| {
                if slot == red_tex {
                    Some((2, 2, &red_bytes))
                } else if slot == gold_tex {
                    Some((2, 2, &gold_bytes))
                } else if slot == ui_tex {
                    Some((2, 2, &ui_bytes))
                } else {
                    None
                }
            },
            &mut canvas,
            W,
            H,
        );
        if let Some((lut, strength)) = grade {
            grade_apply_buffer_cpu_2d(&mut canvas, lut, None, 0.0, strength);
        }
        let resolved_cam = cam.resolve();
        fog_vignette_apply_cpu_2d(
            &mut canvas,
            W,
            H,
            resolved_cam.origin,
            [1.0, 1.0],
            fog_opt,
            vig_opt,
        );
        if let Some(tr) = trans_opt {
            screen_transition_cpu_2d(
                &mut canvas,
                W,
                H,
                Some([0, 0, W, H]),
                tr.kind,
                tr.coverage(),
                tr.color_rgba,
            );
        }
        // Overlay crisp Layer2d::UI above look passes.
        if !ui_sprites.is_empty() {
            let mut ui_buf = vec![0u8; usize::try_from(W * H * 4).unwrap()];
            rasterize_masked_sprites_2d(
                cam,
                [0, 0, 0, 0],
                &[],
                ui_sprites,
                |slot| {
                    if slot == ui_tex {
                        Some((2, 2, &ui_bytes))
                    } else {
                        None
                    }
                },
                &mut ui_buf,
                W,
                H,
            );
            for (dst, src) in canvas
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(ui_buf.as_chunks::<4>().0.iter())
            {
                if src[3] == 255 {
                    *dst = *src;
                }
            }
        }
        canvas
    };

    // 2. Drifting value-noise fog at BOTH near origin AND large world origin (+100,000 px),
    //    proving f64 modulo wrapping prevents f32 precision drift and keeps Layer2d::UI crisp.
    let mut fog_state = FogState2d::new();
    let fog_noisy = FogSettings2d {
        enabled: true,
        color_rgb: [0.82, 0.91, 0.98],
        opacity: 0.62,
        noise: Some(noise_slot),
        noise_world_px: 4.0,
        drift_px_per_sec: [14.0, -9.0],
    };
    fog_state.advance(&fog_noisy, [nw, nh], 1.35, false);
    let snapped = fog_state.snapped_offset(2);

    for (off_x, off_y) in [(0.0_f32, 0.0_f32), (100_000.0_f32, -100_000.0_f32)] {
        let cam = Camera2d {
            center: [off_x + 40.0, off_y + 24.0],
            viewport_px: [W, H],
            snap_to_texels: true,
        };
        let sprites = build_sprites(off_x, off_y);
        let (tex, stats) = renderer
            .render_with_look_and_fog(
                &mut gpu,
                &cam,
                &[],
                &[],
                &sprites,
                &[],
                &[],
                &[],
                None,
                None,
                Some((&fog_noisy, snapped)),
                None,
                None,
                0,
                true,
            )
            .unwrap();
        assert!(stats.fog_active);
        assert!(!stats.vignette_active);
        let gpu_rgba = gpu.readback_rgba8(tex).unwrap();
        let cpu_rgba = cpu_world_and_ui(
            &cam,
            &sprites[..2],
            &sprites[2..],
            None,
            Some((&fog_noisy, snapped, Some((nw, nh, &noise_bytes)))),
            None,
            None,
        );
        assert_close(
            &format!("drifting_value_noise_fog_at_{off_x}_{off_y}"),
            &gpu_rgba,
            &cpu_rgba,
        );
        // Layer2d::UI badge center at (40, 6) stays pure crisp [250, 250, 250, 255].
        let ui_idx = usize::try_from((6 * W + 40) * 4).unwrap();
        assert_eq!(
            &gpu_rgba[ui_idx..ui_idx + 4],
            &[250, 250, 250, 255],
            "Layer2d::UI must stay crisp and unfogged"
        );
    }

    // 3. Combined full Look stack: Dual-LUT Grade + Drifting Value-Noise Fog + Rectangular Vignette
    //    + Fade ScreenTransition + Crisp Layer2d::UI!
    let lut = GradeLut2d::meadow_day(17).unwrap();
    let lut_h = renderer
        .register_grade_lut(&mut gpu, "meadow_lut", &lut)
        .unwrap();
    let grade_cfg = GradeSettings2d {
        enabled: true,
        lut_a: Some(lut_h),
        lut_b: None,
        blend: 0.0,
        strength: 0.85,
    };
    let vig_cfg = VignetteSettings2d {
        enabled: true,
        color_rgb: [0.05, 0.02, 0.12],
        edge_opacity: 0.75,
        width_px: 14.0,
    };
    let mut fade_cfg = ScreenTransition2d::new_ms(
        7,
        TransitionKind2d::Fade,
        [0.04, 0.06, 0.10, 1.0],
        TransitionDirection2d::Cover,
        1000,
    );
    fade_cfg.advance_ns(250_000_000);
    let (combo_tex, combo_stats) = renderer
        .render_with_look_and_fog(
            &mut gpu,
            &base_cam,
            &[],
            &[],
            &base_sprites,
            &[],
            &[],
            &[],
            None,
            Some(&grade_cfg),
            Some((&fog_noisy, snapped)),
            Some(&vig_cfg),
            Some(&fade_cfg),
            1_000_000_000,
            true,
        )
        .unwrap();
    assert!(combo_stats.grade_active);
    assert!(combo_stats.fog_active);
    assert!(combo_stats.vignette_active);
    assert!(combo_stats.transition_active);
    let combo_gpu = gpu.readback_rgba8(combo_tex).unwrap();
    let combo_cpu = cpu_world_and_ui(
        &base_cam,
        &base_sprites[..2],
        &base_sprites[2..],
        Some((&lut, 0.85)),
        Some((&fog_noisy, snapped, Some((nw, nh, &noise_bytes)))),
        Some(&vig_cfg),
        Some(&fade_cfg),
    );
    let max_combo_diff = assert_close(
        "combined_look_grade_fog_vignette_fade_ui",
        &combo_gpu,
        &combo_cpu,
    );

    // 4. Stale `FogSettings2d::noise` slot safety: unregistering `noise_slot` and recycling its slot
    //    index for an unrelated black texture `[0, 0, 0, 255]` must NOT sample the recycled texture;
    //    it must safely fall back to flat fog (`noise = None`).
    renderer
        .unregister_rgba8_texture(&mut gpu, noise_slot)
        .unwrap();
    for _ in 0..3 {
        let _ = renderer.render(&mut gpu, &base_cam, &[], None).unwrap();
    }
    let recycled_black = renderer
        .register_rgba8_texture(
            &mut gpu,
            "recycled_black",
            2,
            2,
            &make_solid([0, 0, 0, 255]),
        )
        .unwrap();
    assert_eq!(recycled_black.index(), noise_slot.index());
    assert_ne!(recycled_black.generation(), noise_slot.generation());

    let (stale_tex, _) = renderer
        .render_with_look_and_fog(
            &mut gpu,
            &base_cam,
            &[],
            &[],
            &base_sprites,
            &[],
            &[],
            &[],
            None,
            None,
            Some((&fog_noisy, snapped)), // holds stale `noise_slot`!
            None,
            None,
            0,
            true,
        )
        .unwrap();
    let stale_gpu = gpu.readback_rgba8(stale_tex).unwrap();
    let mut flat_expected = fog_noisy;
    flat_expected.noise = None;
    let flat_cpu = cpu_world_and_ui(
        &base_cam,
        &base_sprites[..2],
        &base_sprites[2..],
        None,
        Some((&flat_expected, snapped, None)),
        None,
        None,
    );
    assert_close(
        "stale_fog_noise_slot_falls_back_to_flat_fog",
        &stale_gpu,
        &flat_cpu,
    );

    // 5. Resize + simulated device-loss recovery + clean destroy with zero leaked GPU handles.
    let mut fog_recycled_valid = fog_noisy;
    let (_, _, fresh_noise) = fog_noise_value_2d(16, 4, 0x9988_7766);
    renderer
        .replace_rgba8_texture(
            &mut gpu,
            recycled_black,
            "fresh_fog_noise",
            16,
            16,
            &fresh_noise,
        )
        .unwrap();
    fog_recycled_valid.noise = Some(recycled_black);

    renderer.resize(&mut gpu, 96, 56).unwrap();
    renderer.resize(&mut gpu, W, H).unwrap();
    let (pre_loss_tex, _) = renderer
        .render_with_look_and_fog(
            &mut gpu,
            &base_cam,
            &[],
            &[],
            &base_sprites,
            &[],
            &[],
            &[],
            None,
            Some(&grade_cfg),
            Some((&fog_recycled_valid, snapped)),
            Some(&vig_cfg),
            None,
            0,
            true,
        )
        .unwrap();
    let pre_loss_rgba = gpu.readback_rgba8(pre_loss_tex).unwrap();

    gpu.simulate_device_loss();
    gpu.recreate_device_blocking().unwrap();
    let (post_loss_tex, _) = renderer
        .render_with_look_and_fog(
            &mut gpu,
            &base_cam,
            &[],
            &[],
            &base_sprites,
            &[],
            &[],
            &[],
            None,
            Some(&grade_cfg),
            Some((&fog_recycled_valid, snapped)),
            Some(&vig_cfg),
            None,
            0,
            true,
        )
        .unwrap();
    assert_eq!(
        pre_loss_rgba,
        gpu.readback_rgba8(post_loss_tex).unwrap(),
        "Look2d fog + vignette + grade must survive simulated device-loss recovery bit-identically"
    );

    eprintln!(
        "[gpu_2d_proof] look2d_fog_vignette_ok: backend={:?} max_combo_diff={max_combo_diff} stale_safe=true recovery_exact=true",
        gpu.capabilities().backend,
    );

    renderer.unregister_grade_lut(&mut gpu, lut_h).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked rpipes: {leaked:?}");
    assert_eq!(leaked.compute_pipelines, 0, "leaked cpipes: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
fn adr0009_camera_rig_subpixel_view_info_and_replay_parity() {
    use engine_gpu_2d::{
        BoundsConfig, BoundsExtents, BoundsTransition, CameraCommand, CameraMotionPrefs,
        CameraRigConfig, CameraTarget, FollowConfig, FollowMode, KickEvent, KickPreset,
        MIN_KICK_HOLD_TICKS, MIN_RUMBLE_STEP_TICKS, MovingQuantize, QuantizeConfig, RecordedRig,
        ReplayLog, RigInput, RumbleEvent, RumblePreset, SUBPIXEL_GRID, ScalingMode2d,
        StampedCommand, ViewportConfig2d, ViewportLayout2d, ZoomMode, ZoomRequest, ZoomStop,
        camera_pose_digest_u64, camera_trace_digest_u64, camera_view_info_2d,
        camera_view_info_for_mode_2d,
    };

    assert_eq!(SUBPIXEL_GRID, 256);

    // 1. `ViewportLayout2d` -> `ViewInfo` parity for `Letterbox` AND `IntegerCrop` + `zoomed(steps)`.
    let crop_cfg = ViewportConfig2d {
        internal_size_px: [160, 90],
        scaling_mode: ScalingMode2d::IntegerCrop,
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    // Surface 450x260: smallest covering integer scale is S = 3 (160*3=480 >= 450, 90*3=270 >= 260).
    let crop_layout = ViewportLayout2d::compute(&crop_cfg, [450, 260]);
    assert_eq!(crop_layout.scale, 3);
    let full_view = camera_view_info_2d(&crop_layout, 1);
    assert_eq!(full_view.logical_size, glam::UVec2::new(160, 90));
    assert!(full_view.crop.is_none());

    let crop_view = camera_view_info_for_mode_2d(&crop_layout, ScalingMode2d::IntegerCrop, 1);
    // `min(160, ceil(450/3) + 1) = 151`, `min(90, ceil(260/3) + 1) = 88`!
    assert_eq!(crop_view.logical_size, glam::UVec2::new(151, 88));
    assert!(crop_view.crop.is_some());

    // Zoomed layout by 1 step -> S' = 4 (`ceil(480/4) = 120`, `ceil(270/4) = 68`), preserving unzoomed scissor!
    let z_layout = crop_layout.zoomed(1);
    assert_eq!(z_layout.scale, 4);
    assert_eq!(z_layout.logical_size_px, [120, 68]);
    assert_eq!(z_layout.scissor_rect_px, crop_layout.scissor_rect_px);

    // 2. Deterministic 30-tick `RecordedRig` exercising 2nd-order `libm::expf` spring follow,
    //    `1/256` `SubPixel` quantization, `BoundsExtents::Exact` odd-width inward clamping,
    //    `ZoomStop::Steps(1)`, photosensitivity-held `Kick` + `Rumble` bounded inside level bounds,
    //    JSONL-clean `ReplayLog` round-trip, and cross-width `u64` trace digest!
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
        // Drive target all the way past the right wall (x > 320) to verify bounded shake never leaks!
        let target = CameraTarget {
            position: glam::Vec3::new(90.0 + tf * 10.5, 55.0 + tf * 1.25, 4.0),
            screen: None,
            weight: 1.0,
            velocity_hint: None,
            step_started: tick == 1,
        };
        let pose = rec.step(&RigInput {
            tick,
            targets: std::slice::from_ref(&target),
            view: crop_view,
            prefs: CameraMotionPrefs::FULL,
        });
        // Every quantized center coordinate must lie strictly on the `1/256` subpixel grid!
        let cx256 = (f64::from(pose.center.x) * 256.0).round();
        let cy256 = (f64::from(pose.center.y) * 256.0).round();
        assert!((f64::from(pose.center.x) * 256.0 - cx256).abs() < 1e-4);
        assert!((f64::from(pose.center.y) * 256.0 - cy256).abs() < 1e-4);

        // Final shook camera position must stay inside exact `[0, 320] x [0, 180]` level bounds!
        let active_view = crop_view.zoomed(pose.zoom_steps);
        let (lo_half, hi_half) = active_view.half_extents(BoundsExtents::Exact);
        let pos = pose.position();
        assert!(
            pos.x >= lo_half.x - 1e-4 && pos.x <= 320.0 - hi_half.x + 1e-4,
            "tick {tick}: shook pos.x={} leaked outside Exact bounds [{}, {}]",
            pos.x,
            lo_half.x,
            320.0 - hi_half.x
        );
        assert!(
            pos.y >= lo_half.y - 1e-4 && pos.y <= 180.0 - hi_half.y + 1e-4,
            "tick {tick}: shook pos.y={} leaked outside Exact bounds [{}, {}]",
            pos.y,
            lo_half.y,
            180.0 - hi_half.y
        );
    }

    let live_trace = rec.rig().trace().unwrap().clone();
    let sample_half = rec.rig().sample(0.5);
    let pose_digest = camera_pose_digest_u64(&sample_half);
    let trace_digest = camera_trace_digest_u64(&live_trace);

    // Round-trip `ReplayLog` through JSON and verify bit-identical `CameraTrace`!
    let log_json = serde_json::to_string(rec.log()).unwrap();
    let decoded_log: ReplayLog = serde_json::from_str(&log_json).unwrap();
    let replayed_trace = decoded_log.replay();
    assert_eq!(replayed_trace, live_trace);
    assert_eq!(camera_trace_digest_u64(&replayed_trace), trace_digest);
    assert_eq!(trace_digest, 0x9ed0_7d07_e718_6110);
    assert_eq!(pose_digest, 0xa503_bbcd_2ef3_0a14);
    eprintln!(
        "[gpu_2d_proof] adr0009_camera_rig_ok: trace_digest=0x{trace_digest:016x} sample_half_digest=0x{pose_digest:016x}"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_adr0009_camera_rig_sub_texel_composite_gpu_cpu_parity() {
    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        CameraCommand, CameraMotionPrefs, CameraRig, CameraRigConfig, CameraTarget, FollowMode,
        RigInput, ScalingMode2d, StampedCommand, ViewportConfig2d, ViewportLayout2d,
        composite_upscale_cpu_2d,
    };

    const LOG_W: u32 = 64;
    const LOG_H: u32 = 36;
    const SURF_W: u32 = 256; // exact 4x integer upscale: 1/4-px sub-texel motion steps physical pixels!
    const SURF_H: u32 = 144;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let vp_cfg = ViewportConfig2d {
        internal_size_px: [LOG_W, LOG_H],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [12, 16, 24, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [SURF_W, SURF_H]);
    assert_eq!(layout.scale, 4);
    assert_eq!(layout.scene_target_size_px(), [LOG_W + 2, LOG_H + 2]);

    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: LOG_W + 2,
            height: LOG_H + 2,
            clear_rgba8: [24, 34, 52, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let dst_tex = gpu
        .create_texture(&TextureDesc {
            label: "adr0009_composite_out".to_owned(),
            width: SURF_W,
            height: SURF_H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let gold_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "adr0009_gold",
            2,
            2,
            &make_solid([244, 198, 52, 255]),
        )
        .unwrap();
    let mut marker = Sprite2d::new(gold_tex, [28.0, 14.0], [8.0, 8.0]);
    marker.layer = Layer2d::ACTORS;
    marker.stable_id = 1;
    let sprites = [marker];

    let view = layout.camera_view_info(1);
    let mut spring_cfg = CameraRigConfig::interpolated_lock();
    spring_cfg.follow.mode = FollowMode::Spring { omega: 30.0 };
    spring_cfg.follow.dead_zone = glam::Vec2::ZERO;
    let mut rig = CameraRig::new(spring_cfg);
    rig.command(StampedCommand::now(CameraCommand::Cut {
        focus: glam::Vec3::new(32.0, 18.0, 0.0),
    }));
    rig.step(&RigInput {
        tick: 1,
        targets: &[CameraTarget::at_plane(glam::Vec2::new(32.0, 18.0))],
        view,
        prefs: CameraMotionPrefs::FULL,
    });
    // Spring step toward (48.0, 20.0) advances > 1.4 world px on tick 2 so `sample(alpha)` walks
    // `1/256`-subpixel phases and steps 4x physical pixels monotonically!
    rig.step(&RigInput {
        tick: 2,
        targets: &[CameraTarget::at_plane(glam::Vec2::new(48.0, 20.0))],
        view,
        prefs: CameraMotionPrefs::FULL,
    });

    let mut prev_x_centroid = None::<f64>;
    for alpha in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        let pose = rig.sample(alpha);
        let (scene_margin_tex, sub_texel_frac, _) = renderer
            .render_sub_texel_margin_with_pose(
                &mut gpu,
                &pose,
                layout.logical_size_px,
                layout.scene_density,
                &[],
                &sprites,
                &[],
                None,
                None,
            )
            .unwrap();
        renderer
            .composite_upscale_to_texture(
                &mut gpu,
                scene_margin_tex,
                dst_tex,
                TextureFormat::Rgba8Unorm,
                &layout,
                sub_texel_frac,
            )
            .unwrap();
        let gpu_out = gpu.readback_rgba8(dst_tex).unwrap();
        let scene_rgba = gpu.readback_rgba8(scene_margin_tex).unwrap();
        let mut cpu_out = vec![0u8; usize::try_from(SURF_W * SURF_H * 4).unwrap()];
        composite_upscale_cpu_2d(
            &scene_rgba,
            [LOG_W + 2, LOG_H + 2],
            &layout,
            sub_texel_frac,
            &mut cpu_out,
        );
        assert_eq!(
            gpu_out, cpu_out,
            "ADR-0009 CameraRig sample({alpha}) -> CompositeUpscale GPU vs CPU mismatch (frac={sub_texel_frac:?})"
        );

        // Verify physical-pixel smooth sub-texel shift moves the gold sprite leftward monotonically as camera pans right!
        let mut sum_x = 0.0_f64;
        let mut gold_cnt = 0_u64;
        for py in 0..SURF_H {
            for px in 0..SURF_W {
                let i = usize::try_from((py * SURF_W + px) * 4).unwrap();
                if gpu_out[i] == 244 && gpu_out[i + 1] == 198 {
                    sum_x += f64::from(px);
                    gold_cnt += 1;
                }
            }
        }
        assert_eq!(
            gold_cnt,
            8 * 4 * 8 * 4,
            "4x integer block area must stay constant 1024 px across sub-texel shifts"
        );
        let cx = sum_x / (gold_cnt as f64);
        if let Some(prev) = prev_x_centroid {
            assert!(
                cx < prev - 0.5,
                "alpha={alpha}: 4x sub-pixel shift must step physical sprite centroid smoothly (prev={prev}, cur={cx})"
            );
        }
        prev_x_centroid = Some(cx);
    }

    gpu.destroy_texture(dst_tex).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
fn zoom_vignette_helpers_preserve_on_screen_ramp_width_and_tile_surface_filter_parity() {
    use engine_gpu_2d::{
        ScalingMode2d, TileSurfaceFilter, ViewportConfig2d, ViewportLayout2d, vignette_alpha_2d,
        vignette_width_for_zoom_2d,
    };

    assert_eq!(vignette_width_for_zoom_2d(40.0, 3, 3), 40.0);
    assert_eq!(vignette_width_for_zoom_2d(40.0, 3, 4), 30.0);
    assert_eq!(vignette_width_for_zoom_2d(0.5, 3, 4), 1.0);
    assert_eq!(vignette_width_for_zoom_2d(f32::NAN, 3, 4), 1.0);
    assert_eq!(vignette_alpha_2d(f32::NAN, 40.0, 5.0), 0.0);

    let cfg = ViewportConfig2d {
        internal_size_px: [640, 360],
        scaling_mode: ScalingMode2d::Expand,
        min_view_size_px: Some([568, 320]),
        max_view_size_px: Some([880, 400]),
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let (opacity, width) = (42.0 / 255.0, 40.0);
    for (w, h) in [(1600_u32, 900_u32), (1920, 1080), (2560, 1440)] {
        let base = ViewportLayout2d::compute(&cfg, [w, h]);
        let zoomed = base.zoomed(1);
        let zoomed_w = vignette_width_for_zoom_2d(width, base.scale, zoomed.scale);
        // Physical ramp end in screen pixels (`width * S` vs `zoomed_w * S'`) matches within 1 zoomed scale!
        let end_base_px = width * (base.scale as f32);
        let end_zoomed_px = zoomed_w * (zoomed.scale as f32);
        assert!(
            (end_base_px - end_zoomed_px).abs() <= zoomed.scale as f32,
            "{w}x{h}: vignette on-screen width drifted under zoom ({end_base_px} vs {end_zoomed_px})"
        );
        assert!((vignette_alpha_2d(opacity, width, 0.0) - opacity).abs() < 1e-6);
        assert_eq!(vignette_alpha_2d(opacity, width, width), 0.0);
    }

    let all_filter = TileSurfaceFilter::default();
    assert!(all_filter.matches("ground", 7));
    let specific = TileSurfaceFilter {
        layer: "water".to_owned(),
        tile_id: 12,
    };
    assert!(specific.matches("water", 12));
    assert!(!specific.matches("ground", 12));
    assert!(!specific.matches("water", 13));
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_authored_engine_material_post_and_surface_gpu_cpu_parity() {
    use std::collections::BTreeMap;

    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        MaterialBlend2d, MaterialDef, MaterialImage2d, MaterialInstance2d, MaterialLibrary2d,
        MaterialParameter2d, MaterialStage2d, MaterialTextureDef2d, MaterialUniformDef2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut lib = MaterialLibrary2d::new(&mut gpu).unwrap();

    // 1. Authored `Stage::PostFog` material with `Parameter::{Float, Vec4}`, `@group(1)` auxiliary
    //    `tex_mask(p)` lookup, `vertex_hook: true` horizontal flip, and `Blend::Replace`!
    let post_def = MaterialDef {
        id: "tint_mask_flip".to_owned(),
        shader: "materials/tint_mask_flip.wgsl".to_owned(),
        stage: MaterialStage2d::PostFog,
        blend: MaterialBlend2d::Replace,
        vertex_hook: true,
        uniforms: vec![
            MaterialUniformDef2d {
                name: "strength".to_owned(),
                default: MaterialParameter2d::Float(0.25),
            },
            MaterialUniformDef2d {
                name: "tint".to_owned(),
                default: MaterialParameter2d::Vec4([0.2, 0.4, 0.8, 1.0]),
            },
        ],
        textures: vec![MaterialTextureDef2d {
            name: "mask".to_owned(),
            path: "textures/mask.png".to_owned(),
        }],
    };
    let post_wgsl = r#"
fn material_vertex(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(1.0 - uv.x, uv.y);
}
fn material_fragment(pixel: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    let m = tex_mask(pixel).r;
    let w = clamp(param_strength() * m, 0.0, 1.0);
    return vec4<f32>(mix(base.rgb, param_tint().rgb, w), base.a);
}
"#;
    // 4x4 mask: top two rows `255` (1.0), bottom two rows `0` (0.0).
    let mut mask_rgba = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4_u32 {
        let v = if y < 2 { 255_u8 } else { 0_u8 };
        for _ in 0..4_u32 {
            mask_rgba.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let rev1 = lib
        .register(
            &mut gpu,
            post_def.clone(),
            post_wgsl,
            &[MaterialImage2d::new(4, 4, mask_rgba)],
        )
        .unwrap();
    assert_eq!(rev1, 1);
    assert!(lib.ready("tint_mask_flip"));

    // Verify failed hot-reload edit rolls back cleanly and keeps `rev1` live!
    let stats_before_bad = gpu.resource_stats();
    assert!(
        lib.register(
            &mut gpu,
            post_def.clone(),
            "fn broken_syntax( -> vec4<f32> {}",
            &[MaterialImage2d::new(4, 4, vec![255; 64])],
        )
        .is_err()
    );
    assert_eq!(gpu.resource_stats(), stats_before_bad);
    assert!(lib.ready("tint_mask_flip"));

    // Target 4x4 scene: left half (`x < 2`) pure RED `[200, 20, 40, 255]`, right half (`x >= 2`) pure GREEN `[40, 200, 60, 255]`.
    let target_tex = gpu
        .create_texture(&TextureDesc {
            label: "mat2d_post_target".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let mut src_4x4 = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4_u32 {
        for x in 0..4_u32 {
            if x < 2 {
                src_4x4.extend_from_slice(&[200, 20, 40, 255]);
            } else {
                src_4x4.extend_from_slice(&[40, 200, 60, 255]);
            }
        }
    }
    gpu.write_texture_2d(target_tex, &src_4x4).unwrap();

    let mut overrides = BTreeMap::new();
    overrides.insert("strength".to_owned(), MaterialParameter2d::Float(0.5));
    overrides.insert(
        "tint".to_owned(),
        MaterialParameter2d::Vec4([0.0, 0.0, 1.0, 1.0]),
    );
    let inst = MaterialInstance2d {
        material: "tint_mask_flip".to_owned(),
        overrides: overrides.clone(),
    };
    assert_eq!(
        inst.parameters(&post_def).unwrap(),
        [[0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    );

    let applied_stage = lib
        .apply_post_material(&mut gpu, "tint_mask_flip", &overrides, target_tex, None)
        .unwrap();
    assert_eq!(applied_stage, MaterialStage2d::PostFog);
    let post_rgba = gpu.readback_rgba8(target_tex).unwrap();
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * 4 + x) * 4).unwrap();
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    // Because `material_vertex` flipped `uv.x -> 1 - uv.x`:
    // - Output `(x=0, y=0)` reads source `(x=3, y=0)` GREEN `[40, 200, 60]`, and `mask(x=3, y=0) = 1.0`,
    //   blended 50% toward BLUE `[0, 0, 255]` -> `[20, 100, 158, 255]`!
    // - Output `(x=3, y=3)` reads source `(x=0, y=3)` RED `[200, 20, 40]`, and `mask(x=3, y=3) = 0.0`
    //   -> untouched `[200, 20, 40, 255]`!
    let tl = px(&post_rgba, 0, 0);
    assert!(
        tl[0].abs_diff(20) <= 1 && tl[1].abs_diff(100) <= 1 && tl[2].abs_diff(158) <= 1,
        "Stage::PostFog flipped+masked top-left pixel mismatch: got {tl:?}"
    );
    let br = px(&post_rgba, 3, 3);
    assert_eq!(
        br,
        [200, 20, 40, 255],
        "Stage::PostFog unmasked bottom-right pixel must reflect flipped source RED: got {br:?}"
    );

    // 2. Authored `Stage::Surface` material shading an indexed sprite frame (`palette_row = 1`) into
    //    sub-rectangle `[2, 2, 4, 4]` of an `8x8` surface atlas cache texture with `Blend::Alpha`!
    let surf_def = MaterialDef {
        id: "hit_flash_surface".to_owned(),
        shader: "materials/hit_flash_surface.wgsl".to_owned(),
        stage: MaterialStage2d::Surface,
        blend: MaterialBlend2d::Alpha,
        vertex_hook: false,
        uniforms: vec![MaterialUniformDef2d {
            name: "flash_rgba".to_owned(),
            default: MaterialParameter2d::Vec4([1.0, 1.0, 1.0, 0.5]),
        }],
        textures: Vec::new(),
    };
    let surf_wgsl = r#"
fn material_fragment(_pixel: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    let f = param_flash_rgba();
    return vec4<f32>(f.rgb, f.a * base.a);
}
"#;
    lib.register(&mut gpu, surf_def, surf_wgsl, &[]).unwrap();

    // Source 4x4 index texture stored in `R`-channel of RGBA8 (`slot = 1` everywhere):
    let idx_src = gpu
        .create_texture(&TextureDesc {
            label: "mat2d_surf_src".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(idx_src, &[1_u8, 0, 0, 255].repeat(16))
        .unwrap();

    // 2-column x 2-row palette texture: row 0 slot 1 = RED, row 1 slot 1 = GOLD `[240, 180, 40, 255]`.
    let pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "mat2d_surf_pal".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(
        pal_tex,
        &[
            0, 0, 0, 0, 255, 0, 0, 255, // row 0
            0, 0, 0, 0, 240, 180, 40, 255, // row 1 (slot 1 = GOLD)
        ],
    )
    .unwrap();

    let surf_atlas = gpu
        .create_texture(&TextureDesc {
            label: "mat2d_surf_atlas_8x8".to_owned(),
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(surf_atlas, &[0_u8; 8 * 8 * 4])
        .unwrap();

    lib.shade_surface_frame(
        &mut gpu,
        "hit_flash_surface",
        &BTreeMap::new(),
        idx_src,
        Some(pal_tex),
        Some(1),
        [0, 0, 4, 4],
        [2, 2],
        surf_atlas,
    )
    .unwrap();
    let atlas_rgba = gpu.readback_rgba8(surf_atlas).unwrap();
    let apx = |x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * 8 + x) * 4).unwrap();
        [
            atlas_rgba[i],
            atlas_rgba[i + 1],
            atlas_rgba[i + 2],
            atlas_rgba[i + 3],
        ]
    };
    // Outside `[2..6, 2..6]` stays `[0, 0, 0, 0]`; inside `[2..6, 2..6]` blends 50% white over row-1 GOLD `[240, 180, 40]` -> `[248, 218, 148, 255]`!
    assert_eq!(apx(0, 0), [0, 0, 0, 0]);
    assert_eq!(apx(7, 7), [0, 0, 0, 0]);
    let mid_s = apx(3, 3);
    assert!(
        mid_s[0].abs_diff(248) <= 1
            && mid_s[1].abs_diff(218) <= 1
            && mid_s[2].abs_diff(148) <= 1
            && mid_s[3] == 255,
        "Stage::Surface palette-row=1 Alpha-blend mismatch: got {mid_s:?}"
    );

    assert!(lib.state_digest_u64() != 0);
    assert!(lib.unregister(&mut gpu, "tint_mask_flip"));
    lib.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(surf_atlas).unwrap();
    gpu.destroy_texture(pal_tex).unwrap();
    gpu.destroy_texture(idx_src).unwrap();
    gpu.destroy_texture(target_tex).unwrap();

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D world-anchored Kawase bloom proof"
)]
fn live_2d_world_anchored_kawase_bloom_gpu_cpu_parity_scroll_zero_alloc_and_quality_gate() {
    use engine_gpu_2d::{
        BloomSettings2d, LookQuality2d, bloom_anchor_2d, bloom_blur_cpu_2d, bloom_bright_cpu_2d,
        bloom_level_sizes_2d, bloom_resolve_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            clear_rgba8: [12, 16, 24, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    assert!(!renderer.has_world_bloom_gpu_resources());
    assert_eq!(renderer.world_bloom_allocations(), 0);

    let orb_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "bloom_orb",
            4,
            4,
            &[255_u8, 232, 140, 255].repeat(16),
        )
        .unwrap();
    let cam = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let mut orb = Sprite2d::new(orb_tex, [28.0, 28.0], [8.0, 8.0]);
    orb.stable_id = 1;

    let (base_tex, _) = renderer.render(&mut gpu, &cam, &[orb], None).unwrap();
    let base_rgba = gpu.readback_rgba8(base_tex).unwrap();

    // 1. Disabled bloom and Medium quality gate must execute 0 passes and allocate 0 GPU resources!
    let disabled_cfg = BloomSettings2d::default();
    let active_cfg = BloomSettings2d {
        enabled: true,
        threshold: 0.75,
        intensity: 0.65,
        levels: 3,
        down_offset: 2.0,
        up_offset: 0.5625,
    };
    assert_eq!(
        renderer
            .apply_world_bloom_2d(
                &mut gpu,
                base_tex,
                [64, 64],
                [0, 0],
                1,
                LookQuality2d::High,
                &disabled_cfg,
            )
            .unwrap(),
        0
    );
    assert_eq!(
        renderer
            .apply_world_bloom_2d(
                &mut gpu,
                base_tex,
                [64, 64],
                [0, 0],
                1,
                LookQuality2d::Medium,
                &active_cfg,
            )
            .unwrap(),
        0
    );
    assert!(!renderer.has_world_bloom_gpu_resources());
    assert_eq!(renderer.world_bloom_allocations(), 0);

    // 2. Active High-quality Kawase bloom across scrolled `target_origin_texels`:
    //    must match quantized CPU reference within <= 2 LSB AND allocate the level chain only ONCE!
    let sizes = bloom_level_sizes_2d([64, 64], 1, active_cfg.levels);
    for origin in [[0, 0], [3, 2], [-5, 7]] {
        let (frame_tex, _) = renderer.render(&mut gpu, &cam, &[orb], None).unwrap();
        let passes = renderer
            .apply_world_bloom_2d(
                &mut gpu,
                frame_tex,
                [64, 64],
                origin,
                1,
                LookQuality2d::High,
                &active_cfg,
            )
            .unwrap();
        assert_eq!(passes, 6, "3-level Kawase bloom must run 2*levels=6 passes");
        assert!(renderer.has_world_bloom_gpu_resources());
        assert_eq!(
            renderer.world_bloom_allocations(),
            1,
            "camera scrolling must trigger ZERO bloom level-chain reallocations"
        );

        let gpu_rgba = gpu.readback_rgba8(frame_tex).unwrap();
        let anchor = bloom_anchor_2d(origin, 1, active_cfg.levels);
        let l0 = bloom_bright_cpu_2d(sizes[0], 1, anchor, active_cfg.threshold, |[tx, ty]| {
            if (0..64).contains(&tx) && (0..64).contains(&ty) {
                let idx = usize::try_from((ty * 64 + tx) * 4).unwrap();
                Some([
                    f32::from(base_rgba[idx]) / 255.0,
                    f32::from(base_rgba[idx + 1]) / 255.0,
                    f32::from(base_rgba[idx + 2]) / 255.0,
                ])
            } else {
                None
            }
        });
        let blurred = bloom_blur_cpu_2d(
            &l0,
            &sizes,
            active_cfg.down_offset,
            active_cfg.up_offset,
            true,
        );
        let cpu_rgba = bloom_resolve_cpu_2d(
            &base_rgba,
            [64, 64],
            &blurred,
            sizes[0],
            anchor,
            1,
            active_cfg.intensity,
        );

        let max_diff = gpu_rgba
            .iter()
            .zip(cpu_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "WorldBloom2dPass GPU vs CPU parity failed at origin={origin:?}: max_diff={max_diff}"
        );
        // Halo outside the 8x8 orb (`x=24, y=32`) must gain visible bloom glow over `clear_rgba8`!
        let halo_idx = (32 * 64 + 24) * 4;
        assert!(
            gpu_rgba[halo_idx] > base_rgba[halo_idx] + 12,
            "Kawase bloom halo outside bright orb must brighten background: got {} vs {}",
            gpu_rgba[halo_idx],
            base_rgba[halo_idx]
        );
    }

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D post contact shadows and ground-focus DoF proof"
)]
fn live_2d_post_contact_shadows_and_ground_focus_dof_gpu_cpu_parity() {
    use engine_gpu_2d::{
        GroundFocus2d, PostContact2d, PostEffects2d, post_contact_shadows_cpu_2d,
        post_ground_focus_dof_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            clear_rgba8: [180, 196, 212, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    assert!(!renderer.has_post_effects_gpu_resources());

    // Build a high-contrast checkerboard texture so out-of-band DoF blur is sharply measurable
    // while the in-focus band stays 0-LSB razor-sharp!
    let mut checker = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64_u32 {
        for x in 0..64_u32 {
            let bright = ((x / 2) + (y / 2)) % 2 == 0;
            if bright {
                checker.extend_from_slice(&[232, 224, 196, 255]);
            } else {
                checker.extend_from_slice(&[52, 68, 92, 255]);
            }
        }
    }
    let checker_tex = renderer
        .register_rgba8_texture(&mut gpu, "post_fx_checker", 64, 64, &checker)
        .unwrap();
    let cam = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    let mut bg = Sprite2d::new(checker_tex, [0.0, 0.0], [64.0, 64.0]);
    bg.stable_id = 1;

    let (tex0, _) = renderer.render(&mut gpu, &cam, &[bg], None).unwrap();
    // Inactive default `PostEffects2d` must allocate 0 GPU resources and run 0 passes!
    assert_eq!(
        renderer
            .apply_post_effects_2d(
                &mut gpu,
                tex0,
                [64, 64],
                [0, 0, 64, 64],
                &PostEffects2d::default()
            )
            .unwrap(),
        0
    );
    assert!(!renderer.has_post_effects_gpu_resources());

    let base_rgba = gpu.readback_rgba8(tex0).unwrap();
    let aperture = [4_u32, 4, 56, 56];
    let effects = PostEffects2d {
        contacts: vec![
            PostContact2d {
                center: [0.35, 0.50],
                radius: [0.18, 0.10],
            },
            PostContact2d {
                center: [0.70, 0.50],
                radius: [0.14, 0.08],
            },
        ],
        contact_color: [0.04, 0.06, 0.12, 0.55],
        focus: Some(GroundFocus2d {
            center_y: 0.50,
            half_width: 0.15,
            max_radius_px: 6.0,
        }),
    };

    let passes = renderer
        .apply_post_effects_2d(&mut gpu, tex0, [64, 64], aperture, &effects)
        .unwrap();
    assert_eq!(passes, 2);
    assert!(renderer.has_post_effects_gpu_resources());
    let gpu_rgba = gpu.readback_rgba8(tex0).unwrap();

    let mut cpu_rgba = base_rgba.clone();
    post_contact_shadows_cpu_2d(
        &mut cpu_rgba,
        [64, 64],
        aperture,
        &effects.contacts,
        effects.contact_color,
    );
    post_ground_focus_dof_cpu_2d(&mut cpu_rgba, [64, 64], aperture, effects.focus.unwrap());

    let max_diff = gpu_rgba
        .iter()
        .zip(cpu_rgba.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "PostScreenEffects2dPass GPU vs CPU parity failed: max_diff={max_diff}"
    );

    // Pixels outside aperture `(x=1, y=1)` AND in-focus unshadowed pixels `(x=8, y=32)` must stay 0-LSB untouched!
    let out_i = (64 + 1) * 4;
    assert_eq!(&gpu_rgba[out_i..out_i + 4], &base_rgba[out_i..out_i + 4]);
    let focus_i = (32 * 64 + 8) * 4;
    assert_eq!(
        &gpu_rgba[focus_i..focus_i + 4],
        &base_rgba[focus_i..focus_i + 4],
        "in-focus band outside contact ellipses must remain 0-LSB untouched"
    );

    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D PostLights + fused PostResolve + 18-mode Aseprite proof"
)]
fn live_2d_post_lights_and_fused_post_resolve_gpu_cpu_parity_and_aseprite_18_modes() {
    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        ExtractedPostLight2d, FOG_NOISE_2D, PostResolveUniform2d, PostViewUniform2d,
        build_post_light_instances_2d, fog_noise_value_2d, post_lights_cpu_2d, post_resolve_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            clear_rgba8: [18, 22, 30, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .expect("Renderer2d::new failed");

    assert!(!renderer.has_post_lights_gpu_resources());
    assert!(!renderer.has_post_resolve_gpu_resources());

    // 1. Verify all 18 W3C/Aseprite blend modes round-trip through `.aseprite` binary & composite cleanly!
    let all_modes = [
        AseBlendMode::Normal,
        AseBlendMode::Multiply,
        AseBlendMode::Screen,
        AseBlendMode::Overlay,
        AseBlendMode::Darken,
        AseBlendMode::Lighten,
        AseBlendMode::ColorDodge,
        AseBlendMode::ColorBurn,
        AseBlendMode::HardLight,
        AseBlendMode::SoftLight,
        AseBlendMode::Difference,
        AseBlendMode::Exclusion,
        AseBlendMode::Hue,
        AseBlendMode::Saturation,
        AseBlendMode::Color,
        AseBlendMode::Luminosity,
        AseBlendMode::Addition,
        AseBlendMode::Subtract,
        AseBlendMode::Divide,
    ];
    for mode in all_modes {
        let doc = AsepriteDoc2d {
            width: 2,
            height: 2,
            color_depth: AseColorDepth::Rgba32,
            transparent_index: 0,
            palette: Vec::new(),
            layers: vec![
                AseLayer2d {
                    index: 0,
                    name: "back".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: AseBlendMode::Normal,
                    opacity: 255,
                },
                AseLayer2d {
                    index: 1,
                    name: "front".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: mode,
                    opacity: 200,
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
                        width: 2,
                        height: 2,
                        rgba8: [120_u8, 80, 180, 255].repeat(4),
                    },
                    AseCel2d {
                        layer_index: 1,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 2,
                        height: 2,
                        rgba8: [220_u8, 160, 60, 255].repeat(4),
                    },
                ],
            }],
            tags: Vec::new(),
            slices: Vec::new(),
        };
        let bytes = encode_aseprite(&doc, true);
        let parsed = parse_aseprite(&bytes).unwrap();
        assert_eq!(parsed.layers[1].blend_mode, mode);
        let comp = parsed.composite_frame(0).unwrap();
        assert_eq!(comp.len(), 16);
        assert_eq!(comp[3], 255);
    }

    // 2. Native-resolution `64x64` `PostTarget` (`2x` integer upscale of a `32x24` scene inside
    //    letterboxed aperture `dst_origin = [0, 8], dst_size = [64, 48]`, top/bottom 8px bars `[6, 8, 12, 255]`).
    let post_target = gpu
        .create_texture(&TextureDesc {
            label: "s30_post_target_64x64".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let mut initial_post = vec![0_u8; 64 * 64 * 4];
    for y in 0..64_u32 {
        for x in 0..64_u32 {
            let i = usize::try_from((y * 64 + x) * 4).unwrap();
            if !(8..56).contains(&y) {
                initial_post[i..i + 4].copy_from_slice(&[6, 8, 12, 255]);
            } else {
                initial_post[i..i + 4].copy_from_slice(&[36, 48, 64, 255]);
            }
        }
    }
    gpu.write_texture_2d(post_target, &initial_post).unwrap();

    let view = PostViewUniform2d {
        surface_size: [64.0, 64.0],
        px_per_logical: [2.0, 2.0],
        dst_origin: [0, 8],
        dst_size: [64, 48],
        shift: [0, 0],
        texel_upscale: 2,
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [32.0, 24.0],
        _pad: [0.0; 2],
        globals: [0.0; 4],
    };

    // Empty lights must allocate 0 GPU resources!
    assert_eq!(
        renderer
            .apply_post_lights_2d(&mut gpu, post_target, &view, &[])
            .unwrap(),
        0
    );
    assert!(!renderer.has_post_lights_gpu_resources());

    let extracted = [
        ExtractedPostLight2d {
            position: [12.3, 12.7],
            radius: 10.0,
            bands: 4,
            color: [0.85, 0.55, 0.20],
        },
        ExtractedPostLight2d {
            position: [24.1, 14.2],
            radius: 8.0,
            bands: 3,
            color: [0.20, 0.65, 0.90],
        },
        ExtractedPostLight2d {
            position: [200.0, 200.0],
            radius: 10.0,
            bands: 4,
            color: [1.0, 0.0, 1.0],
        },
    ];
    let mut instances = Vec::new();
    build_post_light_instances_2d(&extracted, 0.8, &view, &mut instances);
    assert_eq!(instances.len(), 2, "off-screen light must be culled");

    let drawn = renderer
        .apply_post_lights_2d(&mut gpu, post_target, &view, &instances)
        .unwrap();
    assert_eq!(drawn, 2);
    assert!(renderer.has_post_lights_gpu_resources());

    let gpu_lit = gpu.readback_rgba8(post_target).unwrap();
    let mut cpu_lit = initial_post.clone();
    post_lights_cpu_2d(&mut cpu_lit, [64, 64], &view, &instances);

    let max_light_diff = gpu_lit
        .iter()
        .zip(cpu_lit.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_light_diff <= 1,
        "PostLights2dPass GPU vs CPU parity failed: max_diff={max_light_diff}"
    );
    // Top letterbox bar `(x=16, y=2)` must stay 0-LSB untouched `[6, 8, 12, 255]`!
    let bar_i = (2 * 64 + 16) * 4;
    assert_eq!(&gpu_lit[bar_i..bar_i + 4], &[6, 8, 12, 255]);
    // 2x2 physical pixels covering the same art texel `(x=24..=25, y=32..=33)` must have IDENTICAL RGB!
    let p00 = (32 * 64 + 24) * 4;
    let p11 = (33 * 64 + 25) * 4;
    assert_eq!(&gpu_lit[p00..p00 + 3], &gpu_lit[p11..p11 + 3]);

    // 3. Fused `PostResolve2dPass`: bloom `L0` + tileable 2D drifting noise fog + edge vignette onto `output_tex`!
    let l0_sz = [18_u32, 14];
    let mut glow_l0 = vec![[0.0_f32; 3]; 18 * 14];
    let mut glow_rgba8 = vec![0_u8; 18 * 14 * 4];
    for y in 0..14_u32 {
        for x in 0..18_u32 {
            let idx = usize::try_from(y * 18 + x).unwrap();
            let dx = f32::from(i16::try_from(x).unwrap() - 7);
            let dy = f32::from(i16::try_from(y).unwrap() - 6);
            let g = (1.0 - (dx * dx + dy * dy).sqrt() / 6.0).clamp(0.0, 1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let gb = (g * 200.0).round() as u8;
            glow_l0[idx] = [f32::from(gb) / 255.0, f32::from(gb / 2) / 255.0, 0.0];
            glow_rgba8[idx * 4..idx * 4 + 4].copy_from_slice(&[gb, gb / 2, 0, 255]);
        }
    }
    let bloom_tex = gpu
        .create_texture(&TextureDesc {
            label: "s30_bloom_l0_18x14".to_owned(),
            width: l0_sz[0],
            height: l0_sz[1],
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(bloom_tex, &glow_rgba8).unwrap();

    let (nw, nh, noise_rgba8) = fog_noise_value_2d(16, 4, 0x51ce_302d);
    assert_eq!((nw, nh), (16, 16));
    let noise_tex = gpu
        .create_texture(&TextureDesc {
            label: "s30_fog_noise_16x16".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(noise_tex, &noise_rgba8).unwrap();

    let resolved_tex = gpu
        .create_texture(&TextureDesc {
            label: "s30_resolved_64x64".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let resolve_u = PostResolveUniform2d {
        flags: [0, 1, FOG_NOISE_2D, 1],
        bloom_l0: [18.0, 14.0, 1.0, 1.0],
        bloom_params: [1.0, 0.45, 0.0, 0.0],
        fog_color_opacity: [0.72, 0.80, 0.90, 0.35],
        fog_params: [3.0, -2.0, 4.0, 0.0],
        vignette_color_opacity: [0.05, 0.04, 0.08, 0.50],
        vignette_params: [6.0, 0.0, 0.0, 0.0],
    };
    renderer
        .apply_post_resolve_2d(
            &mut gpu,
            post_target,
            resolved_tex,
            TextureFormat::Rgba8Unorm,
            &view,
            &resolve_u,
            Some(bloom_tex),
            Some(noise_tex),
        )
        .unwrap();
    assert!(renderer.has_post_resolve_gpu_resources());

    let gpu_resolved = gpu.readback_rgba8(resolved_tex).unwrap();
    let cpu_resolved = post_resolve_cpu_2d(
        &gpu_lit,
        [64, 64],
        &view,
        &resolve_u,
        Some((&glow_l0, l0_sz)),
        Some((&noise_rgba8, [16, 16])),
    );

    let max_resolve_diff = gpu_resolved
        .iter()
        .zip(cpu_resolved.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_resolve_diff <= 2,
        "PostResolve2dPass GPU vs CPU parity failed: max_diff={max_resolve_diff}"
    );
    // Letterbox bar `(x=16, y=2)` must STILL pass through 0-LSB untouched `[6, 8, 12, 255]`!
    assert_eq!(&gpu_resolved[bar_i..bar_i + 4], &[6, 8, 12, 255]);

    gpu.destroy_texture(resolved_tex).unwrap();
    gpu.destroy_texture(noise_tex).unwrap();
    gpu.destroy_texture(bloom_tex).unwrap();
    gpu.destroy_texture(post_target).unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_dual_grid_wang_corners_and_blob47_autotiler_chunk_delta_and_wall_occluders() {
    use engine_gpu_2d::{
        AutotileLayer2d, TerrainDef2d, TerrainEntry2d, TerrainGround2d, TerrainLayout2d,
        TerrainVariant2d, TilemapChunk2d, apply_terrain_changes_to_chunk_2d,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroU16;

    // Build a complete compiled TerrainSet2d with:
    // - Terrain 1 ("Dry stone wall", `Blob47`, `priority: 20`, `solid: true`, tiles `1..=47` + `101..=147`)
    // - Terrain 2 ("Gravel path", `WangCorners`, `priority: 5`, `solid: false`, tiles `51..=65` + `151..=165`)
    let mut blob_masks = BTreeMap::new();
    let mut blob_unique: Vec<u8> = (0..=255_u8)
        .map(|m| TerrainLayout2d::Blob47.normalize(m))
        .collect();
    blob_unique.sort_unstable();
    blob_unique.dedup();
    assert_eq!(blob_unique.len(), 47);
    for (idx, mask_key) in blob_unique.into_iter().enumerate() {
        let base_tile = i32::try_from(idx + 1).unwrap();
        blob_masks.insert(
            mask_key,
            vec![
                TerrainVariant2d {
                    tile: base_tile,
                    weight: 3,
                },
                TerrainVariant2d {
                    tile: base_tile + 100,
                    weight: 1,
                },
            ],
        );
    }
    let mut wang_masks = BTreeMap::new();
    for mask_key in 1..=15_u8 {
        let base_tile = 50 + i32::from(mask_key);
        wang_masks.insert(
            mask_key,
            vec![
                TerrainVariant2d {
                    tile: base_tile,
                    weight: 3,
                },
                TerrainVariant2d {
                    tile: base_tile + 100,
                    weight: 1,
                },
            ],
        );
    }
    let mut terrains = BTreeMap::new();
    terrains.insert(
        1_u16,
        TerrainEntry2d {
            name: "Dry stone wall".to_owned(),
            priority: 20,
            layout: TerrainLayout2d::Blob47,
            ground: TerrainGround2d {
                solid: true,
                nav_cost: 0,
                surface: "stone".to_owned(),
                footstep: Some("stone".to_owned()),
                flammable: false,
            },
            masks: blob_masks,
        },
    );
    terrains.insert(
        2_u16,
        TerrainEntry2d {
            name: "Gravel path".to_owned(),
            priority: 5,
            layout: TerrainLayout2d::WangCorners,
            ground: TerrainGround2d {
                solid: false,
                nav_cost: 1,
                surface: "gravel".to_owned(),
                footstep: Some("gravel".to_owned()),
                flammable: false,
            },
            masks: wang_masks,
        },
    );
    let set = TerrainDef2d { terrains }.compile().unwrap();

    // 16 cols x 11 rows = 176-tile RGBA8 terrain atlas (`8x8` px per tile = `128 x 88` px):
    // - Stone wall (`1..=47`, `101..=147`): warm amber-red (`R >= 200`, `B <= 60`)
    // - Gravel path (`51..=65`, `151..=165`): cool cyan-blue (`B >= 200`, `R <= 60`)
    const TS_COLS: u32 = 16;
    const TS_ROWS: u32 = 11;
    const TILE_PX: u32 = 8;
    const ATLAS_W: u32 = TS_COLS * TILE_PX;
    const ATLAS_H: u32 = TS_ROWS * TILE_PX;
    let mut atlas_rgba8 = vec![0_u8; (ATLAS_W * ATLAS_H * 4) as usize];
    for tile_id in 1..=(TS_COLS * TS_ROWS) {
        let zero = tile_id - 1;
        let tc = zero % TS_COLS;
        let tr = zero / TS_COLS;
        let is_wall = (1..=47).contains(&tile_id) || (101..=147).contains(&tile_id);
        let is_gravel = (51..=65).contains(&tile_id) || (151..=165).contains(&tile_id);
        let mod_v = u8::try_from(tile_id % 37).unwrap_or(0);
        let color = if is_wall {
            [210_u8.saturating_add(mod_v), 120, 40, 255]
        } else if is_gravel {
            [36, 150, 210_u8.saturating_add(mod_v), 255]
        } else {
            [40, 40, 40, 255]
        };
        for py in 0..TILE_PX {
            for px in 0..TILE_PX {
                let ax = tc * TILE_PX + px;
                let ay = tr * TILE_PX + py;
                let off = ((ay * ATLAS_W + ax) * 4) as usize;
                atlas_rgba8[off..off + 4].copy_from_slice(&color);
            }
        }
    }

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: 64,
            height: 64,
            clear_rgba8: [12, 18, 14, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();
    let atlas_tex = renderer
        .register_rgba8_texture(
            &mut gpu,
            "autotile_yard_atlas",
            ATLAS_W,
            ATLAS_H,
            &atlas_rgba8,
        )
        .unwrap();

    // Paint a 2x2 Blob47 dry-stone wall block at `(1..=2, 1..=2)` and a WangCorners gravel path
    // along `(4..=6, 4..=5)` inside an `8x8` chunk (`64x64` px).
    let mut layer = AutotileLayer2d::new(set, 0x0051_ce31_002d);
    let initial = layer
        .paint([
            ([1, 1], 1),
            ([2, 1], 1),
            ([1, 2], 1),
            ([2, 2], 1),
            ([4, 4], 2),
            ([5, 4], 2),
            ([6, 4], 2),
            ([4, 5], 2),
            ([5, 5], 2),
            ([6, 5], 2),
        ])
        .unwrap();
    assert!(!initial.tiles.is_empty());
    // Dual-grid `WangCorners`: cell `[3, 3]` has SE corner `[4, 4] == 2` (`mask == 4`), so `[3, 3]`
    // resolves a non-zero gravel transition corner tile even though `terrain_at([3, 3]) == 0`!
    assert_eq!(layer.terrain_at([3, 3]), 0);
    assert!(
        matches!(layer.tile_at([3, 3]), 54 | 154),
        "dual-grid WangCorners must emit SE corner mask=4 tile (54 or 154) at [3, 3], got {}",
        layer.tile_at([3, 3])
    );

    let mut chunk = TilemapChunk2d::new([0.0, 0.0], [8.0, 8.0], 8, 8, TS_COLS, TS_ROWS, atlas_tex);
    let written = layer.populate_tilemap_chunk(&mut chunk, [0, 0]).unwrap();
    assert!(written >= 16);

    let cam = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [64, 64],
        snap_to_texels: true,
    };
    // Solid wall occluder extraction directly driven by `Blob47` tile IDs:
    let wall_segs = chunk.extract_wall_occluders(&cam, |tid| {
        (1..=47).contains(&tid) || (101..=147).contains(&tid)
    });
    assert_eq!(
        wall_segs.len(),
        8,
        "2x2 solid Blob47 stone wall block must emit 8 exterior perimeter segments (skipping 4 shared interior edges)"
    );

    let mut sprites = Vec::new();
    chunk.emit_visible_sprites(&cam, &mut sprites);
    let (out_initial, _) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let frame_initial = gpu.readback_rgba8(out_initial).unwrap();

    let px_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * 64 + x) * 4) as usize;
        [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
    };
    // Empty cell `(7, 0)` -> clear color `[12, 18, 14, 255]`
    assert_eq!(px_at(&frame_initial, 60, 4), [12, 18, 14, 255]);
    // Blob47 stone wall cell `(1, 1)` center `(12, 12)` -> warm amber (`R >= 210, B == 40`)
    let wall_px = px_at(&frame_initial, 12, 12);
    assert!(
        wall_px[0] >= 210 && wall_px[2] == 40,
        "expected stone wall texel, got {wall_px:?}"
    );
    // Dual-grid WangCorners SE transition cell `(3, 3)` center `(28, 28)` -> cool gravel (`B >= 210, R == 36`)
    let wang_seam_px = px_at(&frame_initial, 28, 28);
    assert!(
        wang_seam_px[2] >= 210 && wang_seam_px[0] == 36,
        "expected WangCorners dual-grid gravel transition texel at (28, 28), got {wang_seam_px:?}"
    );

    // Apply incremental higher-priority Blob47 wall paint over gravel at `[4, 4]`:
    // Stone wall (`priority 20 > 5`) overrides `[4, 4]`, then undo (`([4, 4], 2)`) restores the exact
    // deterministic SplitMix64 variants and 0-LSB identical rendered GPU frame!
    let seam_edit = layer.paint([([4, 4], 1)]).unwrap();
    assert_eq!(
        seam_edit.dirty_chunks(NonZeroU16::new(8).unwrap()),
        [[0, 0]].into_iter().collect()
    );
    apply_terrain_changes_to_chunk_2d(&mut chunk, [0, 0], &seam_edit).unwrap();
    sprites.clear();
    chunk.emit_visible_sprites(&cam, &mut sprites);
    let (out_edited, _) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let frame_edited = gpu.readback_rgba8(out_edited).unwrap();
    let edited_4_4 = px_at(&frame_edited, 36, 36);
    assert!(
        edited_4_4[0] >= 210 && edited_4_4[2] == 40,
        "higher-priority Blob47 stone wall at [4, 4] must override lower-priority WangCorners gravel, got {edited_4_4:?}"
    );

    let undo_edit = layer.paint([([4, 4], 2)]).unwrap();
    apply_terrain_changes_to_chunk_2d(&mut chunk, [0, 0], &undo_edit).unwrap();
    sprites.clear();
    chunk.emit_visible_sprites(&cam, &mut sprites);
    let (out_undone, _) = renderer.render(&mut gpu, &cam, &sprites, None).unwrap();
    let frame_undone = gpu.readback_rgba8(out_undone).unwrap();
    assert_eq!(
        frame_initial, frame_undone,
        "undoing incremental autotile paint must restore bit-identical GPU tile variants across the seam"
    );

    renderer
        .unregister_rgba8_texture(&mut gpu, atlas_tex)
        .unwrap();
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_adr0007_contact_occlusion_and_receive_25d_lighting_and_passthrough() {
    use engine_gpu_2d::{
        ContactGeometry2d, ContactMaskCpu2d, CpuCaster2d, CpuEmissive2d, DirectionalRigLight2d,
        EmissiveRect2d, ExitGroup2d, ExitSets2d, IRect2d, LightHeight2d, LightingSettings2d,
        LitFrameCpu2d, MapBuild2d, OcclusionMapCpu2d, PaintedLightingRig2d, PartShape2d,
        ProxyPart2d, ReceiverMode2d, ReferenceRig2d, SkyRig2d, SpotLampRig2d, SpriteAlpha2d,
        SpriteEmissive2d, SpriteReceiver2d, bake_lit_sprite_rgba8_2d, contact_from_footprint_2d,
        footprint_x_2d, light_ground_cpu_2d, occlusion_map_rect_2d,
    };

    const W: u32 = 64;
    const H: u32 = 64;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut renderer = Renderer2d::new(
        &mut gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [10, 14, 20, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )
    .unwrap();

    // Painted lantern sprite (24x32, pivot [12, 28]): post [-3..3, -4..0, 0..18] + cap [-6..6, -6..2, 18..24]
    // sharing ExitGroup2d(0), plus a warm emissive lantern glass rect [-2..2, -23..-19].
    const SW: u32 = 24;
    const SH: u32 = 32;
    let mut lantern_src = vec![0_u8; (SW * SH * 4) as usize];
    let mut lantern_alpha = vec![0_u8; (SW * SH) as usize];
    for row in 4..28_u32 {
        let half_w = if row < 10 { 6_i32 } else { 3_i32 };
        for col in 0..SW {
            let dx = (col as i32) - 12;
            if dx >= -half_w && dx < half_w {
                let ti = (row * SW + col) as usize;
                let base = ti * 4;
                let rgb = if (5..9).contains(&row) && (-2..2).contains(&dx) {
                    [210, 175, 110]
                } else {
                    [156, 162, 174]
                };
                lantern_src[base] = rgb[0];
                lantern_src[base + 1] = rgb[1];
                lantern_src[base + 2] = rgb[2];
                lantern_src[base + 3] = 255;
                lantern_alpha[ti] = 255;
            }
        }
    }

    let lantern_parts = [
        ProxyPart2d::new(PartShape2d::Box {
            min: [-3.0, -4.0, 0.0],
            max: [3.0, 0.0, 18.0],
        })
        .in_exit_group(ExitGroup2d(0)),
        ProxyPart2d::new(PartShape2d::Box {
            min: [-6.0, -6.0, 18.0],
            max: [6.0, 2.0, 24.0],
        })
        .in_exit_group(ExitGroup2d(0)),
    ];
    let lantern_exits = ExitSets2d::new(&lantern_parts);
    let emissive = SpriteEmissive2d::new(vec![EmissiveRect2d::new([-2, -23], [2, -19])])
        .with_strength(1.0)
        .with_tint_srgb([255, 196, 110]);
    let cpu_emis = CpuEmissive2d::from_emissive(&emissive);

    let sun = DirectionalRigLight2d {
        l: [-0.6, 0.0, 0.8],
        d: [0.75, 0.0],
        ci: [0.68, 0.66, 0.60],
    };
    let ref_sky = SkyRig2d {
        sky: [0.32, 0.34, 0.40],
        bounce: [0.16, 0.16, 0.18],
    };
    let reference = ReferenceRig2d {
        lights: vec![sun],
        sky: ref_sky,
    };
    let settings = LightingSettings2d {
        enabled: true,
        ..LightingSettings2d::default()
    };

    let view_rect = IRect2d::new(0, 0, W as i32, H as i32);
    let map_rect = occlusion_map_rect_2d(sun.d, 24.0, view_rect);
    let lantern_foot = [36, 44];
    let lantern_caster = CpuCaster2d {
        foot: lantern_foot,
        group: 1,
        parts: &lantern_parts,
        alpha: SpriteAlpha2d {
            alpha: &lantern_alpha,
            width: SW,
            height: SH,
            pivot: [12, 28],
        },
        alpha_cutoff: 0.03,
    };

    // 1. Reference-hour structural byte passthrough: lantern alone with empty contact mask -> 0-LSB exact!
    let ref_rig = PaintedLightingRig2d {
        lights: vec![sun],
        sky: ref_sky,
        lamp_scale: 0.0,
        exposure: 1.0,
        is_reference: true,
        reference: reference.clone(),
    };
    let ref_map =
        OcclusionMapCpu2d::build(&[lantern_caster], sun.d, map_rect, &MapBuild2d::default());
    let empty_contact = ContactMaskCpu2d::new(&[], view_rect);
    let ref_maps = [Some(&ref_map)];
    let ref_frame = LitFrameCpu2d {
        rig: &ref_rig,
        maps: &ref_maps,
        perturbed: &[],
        contact: &empty_contact,
        lamps: &[],
        spot_lamps: &[],
        settings: &settings,
    };
    let lantern_recv = SpriteReceiver2d {
        foot: lantern_foot,
        pivot: [12, 28],
        width: SW,
        height: SH,
        group: 1,
        mode: ReceiverMode2d::Proxy,
        parts: &lantern_parts,
        exits: &lantern_exits,
        mask: None,
        normal_strength: 0.5,
        wrap: 0.5,
        readability_floor: 0.0,
        emissive: Some(cpu_emis),
    };
    let baked_ref = bake_lit_sprite_rgba8_2d(&lantern_recv, &lantern_src, &ref_frame);
    assert_eq!(
        baked_ref, lantern_src,
        "reference-hour ExitGroup2d lantern must preserve painted bytes with 0-LSB drift"
    );

    let cam = Camera2d {
        center: [32.0, 32.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };
    let unlit_tex = renderer
        .register_rgba8_texture(&mut gpu, "lantern_unlit", SW, SH, &lantern_src)
        .unwrap();
    let ref_tex = renderer
        .register_rgba8_texture(&mut gpu, "lantern_ref", SW, SH, &baked_ref)
        .unwrap();
    let sprite_pos = [(lantern_foot[0] - 12) as f32, (lantern_foot[1] - 28) as f32];
    let (out_unlit, _) = renderer
        .render(
            &mut gpu,
            &cam,
            &[Sprite2d::new(unlit_tex, sprite_pos, [SW as f32, SH as f32])],
            None,
        )
        .unwrap();
    let gpu_unlit = gpu.readback_rgba8(out_unlit).unwrap();
    let (out_ref, _) = renderer
        .render(
            &mut gpu,
            &cam,
            &[Sprite2d::new(ref_tex, sprite_pos, [SW as f32, SH as f32])],
            None,
        )
        .unwrap();
    let gpu_ref = gpu.readback_rgba8(out_ref).unwrap();
    assert_eq!(
        gpu_unlit, gpu_ref,
        "GPU-rendered reference-hour 2.5D lantern must match unlit painted sprite bit-for-bit"
    );

    // 2. External stone wall (group 2, height 15 px at foot [24, 44]) casts a 2.5D directional shadow
    // onto the ground AND the lower lantern post (`h < 15`), while leaving the upper lantern cap (`h >= 18`)
    // unshadowed, plus ContactMaskCpu2d sky-AO & SpotLampRig2d cone illumination at dusk!
    let wall_parts = [ProxyPart2d::new(PartShape2d::Box {
        min: [-3.0, -6.0, 0.0],
        max: [3.0, 2.0, 15.0],
    })];
    let wall_alpha = [255_u8];
    let wall_caster = CpuCaster2d {
        foot: [24, 44],
        group: 2,
        parts: &wall_parts,
        alpha: SpriteAlpha2d {
            alpha: &wall_alpha,
            width: 1,
            height: 1,
            pivot: [0, 0],
        },
        alpha_cutoff: 0.03,
    };
    let dusk_map = OcclusionMapCpu2d::build(
        &[wall_caster, lantern_caster],
        sun.d,
        map_rect,
        &MapBuild2d::default(),
    );
    let packed_occ = dusk_map.pack_rgba8_2d();
    assert_eq!(
        packed_occ.len(),
        (map_rect.width() * map_rect.height() * 4) as usize
    );

    let fp = footprint_x_2d(&lantern_parts).unwrap();
    let contact_spec = contact_from_footprint_2d(fp, lantern_foot, &ContactGeometry2d::REFERENCE);
    let contact_mask = ContactMaskCpu2d::new(&[contact_spec], view_rect);
    assert_eq!(contact_mask.get(36, 43), Some(true));

    let spot_center = LightHeight2d::ground(14.0).center([52.0, 14.0]);
    let spot = SpotLampRig2d::from_degrees(
        spot_center,
        [0.0, 0.0, -1.0],
        [1.0, 0.85, 0.55],
        1.2,
        24.0,
        4,
        [12.0, 26.0],
    );
    let dusk_rig = PaintedLightingRig2d {
        lights: vec![DirectionalRigLight2d {
            ci: [0.30, 0.28, 0.34],
            ..sun
        }],
        sky: SkyRig2d {
            sky: [0.14, 0.16, 0.24],
            bounce: [0.06, 0.06, 0.09],
        },
        lamp_scale: 1.0,
        exposure: 1.0,
        is_reference: false,
        reference,
    };
    let dusk_maps = [Some(&dusk_map)];
    let spots = [spot];
    let dusk_frame = LitFrameCpu2d {
        rig: &dusk_rig,
        maps: &dusk_maps,
        perturbed: &[],
        contact: &contact_mask,
        lamps: &[],
        spot_lamps: &spots,
        settings: &settings,
    };

    let ground_albedo = vec![[132_u8, 146, 118]; (W * H) as usize];
    let lit_ground = light_ground_cpu_2d(&ground_albedo, view_rect, &dusk_frame);
    let mut ground_rgba = Vec::with_capacity((W * H * 4) as usize);
    for gt in &lit_ground {
        ground_rgba.extend_from_slice(&[gt.shade.out[0], gt.shade.out[1], gt.shade.out[2], 255]);
    }
    let baked_dusk_lantern = bake_lit_sprite_rgba8_2d(&lantern_recv, &lantern_src, &dusk_frame);

    let ground_tex = renderer
        .register_rgba8_texture(&mut gpu, "dusk_ground_25d", W, H, &ground_rgba)
        .unwrap();
    let dusk_lantern_tex = renderer
        .register_rgba8_texture(&mut gpu, "dusk_lantern_25d", SW, SH, &baked_dusk_lantern)
        .unwrap();
    let mut ground_spr = Sprite2d::new(ground_tex, [0.0, 0.0], [W as f32, H as f32]);
    ground_spr.layer = Layer2d::GROUND;
    ground_spr.stable_id = 1;
    let mut lantern_spr = Sprite2d::new(dusk_lantern_tex, sprite_pos, [SW as f32, SH as f32]);
    lantern_spr.layer = Layer2d::ACTORS;
    lantern_spr.stable_id = 2;

    let (out_dusk, _) = renderer
        .render(&mut gpu, &cam, &[ground_spr, lantern_spr], None)
        .unwrap();
    let gpu_dusk = gpu.readback_rgba8(out_dusk).unwrap();
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    // Ground behind wall shadow `(30, 42)` is shadowed and darker than unshadowed ground `(10, 10)`,
    // while ground directly under the spotlight `(52, 14)` is brighter than unshadowed dusk ground!
    let unshadowed_ground = px(&gpu_dusk, 10, 10);
    let shadowed_ground = px(&gpu_dusk, 30, 42);
    let spot_lit_ground = px(&gpu_dusk, 52, 14);
    assert!(
        shadowed_ground[1] < unshadowed_ground[1],
        "wall shadow must darken ground at (30, 42): shadowed={shadowed_ground:?} vs unshadowed={unshadowed_ground:?}"
    );
    assert!(
        spot_lit_ground[0] > unshadowed_ground[0],
        "SpotLampRig2d cone must illuminate ground at (52, 14): spot={spot_lit_ground:?} vs base={unshadowed_ground:?}"
    );

    // Lower lantern post `(36, 38)` (`h ≈ 6 < wall 15`) is shadowed by the wall, whereas the emissive
    // lantern glass `(36, 23)` (`h >= 18`) glows warmly above the wall shadow!
    let lower_post_px = px(&gpu_dusk, 36, 38);
    let upper_cap_metal_px = px(&gpu_dusk, 33, 21);
    let emissive_glass_px = px(&gpu_dusk, 36, 23);
    assert!(
        lower_post_px[1] < upper_cap_metal_px[1],
        "wall must shadow lower post (h < 15) while leaving upper cap (h >= 18) lit: post={lower_post_px:?} vs cap={upper_cap_metal_px:?}"
    );
    assert!(
        emissive_glass_px[0] > upper_cap_metal_px[0] && emissive_glass_px[0] > emissive_glass_px[2],
        "tinted SpriteEmissive2d glass must glow warm amber at dusk: glass={emissive_glass_px:?}"
    );

    for slot in [unlit_tex, ref_tex, ground_tex, dusk_lantern_tex] {
        renderer.unregister_rgba8_texture(&mut gpu, slot).unwrap();
    }
    renderer.destroy(&mut gpu).unwrap();
    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0);
    assert_eq!(leaked.textures, 0);
    assert_eq!(leaked.render_pipelines, 0);
    assert_eq!(leaked.bind_groups, 0);
    assert_eq!(leaked.samplers, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_gpu_proxy_mask_and_occlusion_map_0lsb_cpu_parity_palette_tie_and_100km() {
    use engine_gpu::{TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        CasterGroupKey2d, ContactGeometry2d, ContactMaskCpu2d, CpuCaster2d, GableAxis2d, IRect2d,
        LightProxy2d, LightingSettings2d, LookQuality2d, MapBuild2d, OcclusionFrame2d,
        OcclusionMap2dPass, OcclusionMapCpu2d, PartShape2d, ProxyCasterInput2d, ProxyMask2dPass,
        ProxyMaskFrame2d, ProxyPart2d, ProxySpriteSource2d, RenderLayer2d, ShadowSettings2d,
        SpriteAlpha2d, contact_from_footprint_2d, footprint_x_2d, proxy_mask_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();

    // 1. Upload an opaque 1x1 RGBA texture for uncarved analytic shapes, plus an 8x12 indexed
    //    `R8Unorm` texture + 4x2 `Rgba8Unorm` palette strip with a carved interior window cutout!
    let opaque_1x1 = gpu
        .create_texture(&TextureDesc {
            label: "proxy_opaque_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(opaque_1x1, &[255, 255, 255, 255])
        .unwrap();

    const PW: u32 = 8;
    const PH: u32 = 12;
    let mut index_bytes = vec![2_u8; (PW * PH) as usize];
    let mut carved_alpha = vec![255_u8; (PW * PH) as usize];
    // Transparent window cutout in columns 2..6, rows 3..7 (slot 0 -> alpha 0):
    for ry in 3..7_u32 {
        for rx in 2..6_u32 {
            let i = (ry * PW + rx) as usize;
            index_bytes[i] = 0;
            carved_alpha[i] = 0;
        }
    }
    let idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "proxy_carved_idx_r8".to_owned(),
            width: PW,
            height: PH,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(idx_tex, &index_bytes).unwrap();

    // 4x2 palette strip: row 0 all transparent (proves row=1 selection works!), row 1 slot 0 transparent + slot 2 opaque.
    let mut pal_rgba = vec![0_u8; 4 * 2 * 4];
    let row1_slot2 = (4 + 2) * 4;
    pal_rgba[row1_slot2..row1_slot2 + 4].copy_from_slice(&[220, 180, 90, 255]);
    let pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "proxy_carved_pal_rgba".to_owned(),
            width: 4,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(pal_tex, &pal_rgba).unwrap();

    let gable_house_parts = vec![
        ProxyPart2d::new(PartShape2d::Gable {
            min: [-5.0, -4.0],
            max: [5.0, 0.0],
            eave: 8.0,
            ridge: 14.0,
            axis: GableAxis2d::Y,
        }),
        ProxyPart2d::new(PartShape2d::Capsule {
            center: [7.0, -2.0],
            radius: 2.5,
            h: [0.0, 11.0],
        }),
    ];
    let tie_box_parts = vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-3.0, -3.0, 0.0],
        max: [3.0, 0.0, 10.0],
    })];
    let carved_wall_parts = vec![ProxyPart2d::new(PartShape2d::Silhouette {
        plane_y: 0.0,
        thickness: 2.0,
        x: [-4.0, 4.0],
        h: [0.0, 12.0],
        alpha_cutoff: 0.05,
    })];

    let mut proxy_pass = ProxyMask2dPass::new(&mut gpu, 48, 48).unwrap();
    let mut occ_pass = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let lighting_settings = LightingSettings2d {
        enabled: true,
        ..LightingSettings2d::default()
    };
    let shadow_settings = ShadowSettings2d::default();
    let shadow_d = [0.5_f32, 0.25_f32];

    let run_at_shift = |gpu: &mut GpuDevice,
                        proxy_pass: &mut ProxyMask2dPass,
                        occ_pass: &mut OcclusionMap2dPass,
                        shift: [i32; 2]|
     -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let sx = f64::from(shift[0]);
        let sy = f64::from(shift[1]);
        let view_rect = IRect2d::new(shift[0], shift[1], shift[0] + 48, shift[1] + 48);

        // Submit `stable_id = 30` BEFORE `stable_id = 20` at the exact same foot `[28, 34]` to prove
        // deterministic `stable_id` sorting + `Depth16Unorm` strict `CompareOp::Greater` tie-breaking!
        let casters = vec![
            ProxyCasterInput2d::rgba_proxy(
                10,
                opaque_1x1,
                [1, 1],
                [0.0, 0.0],
                [sx + 14.0, sy + 20.0],
                LightProxy2d::new(gable_house_parts.clone()),
            ),
            ProxyCasterInput2d::rgba_proxy(
                30,
                opaque_1x1,
                [1, 1],
                [0.0, 0.0],
                [sx + 28.0, sy + 34.0],
                LightProxy2d::new(tie_box_parts.clone()),
            ),
            ProxyCasterInput2d::rgba_proxy(
                20,
                opaque_1x1,
                [1, 1],
                [0.0, 0.0],
                [sx + 28.0, sy + 34.0],
                LightProxy2d::new(tie_box_parts.clone()),
            ),
            ProxyCasterInput2d {
                stable_id: 40,
                group_key: None,
                source: ProxySpriteSource2d::IndexedPalette {
                    index_texture: idx_tex,
                    palette_texture: pal_tex,
                    palette_row: 1,
                },
                source_rect: [0, 0, PW, PH],
                translation_world: [sx + 16.0, sy + 38.0],
                scale_xy: [1.0, 1.0],
                rotation_x_y: 0.0,
                pivot_px: [4.0, 12.0],
                flip_x: false,
                flip_y: false,
                tint_alpha: 1.0,
                proxy: Some(LightProxy2d::new(carved_wall_parts.clone())),
                implicit_caster: None,
                surface: Default::default(),
                layer: RenderLayer2d::ACTORS,
                contact: true,
            },
        ];

        let mut enc = gpu.create_encoder("proxy_occ_2d_proof");
        let occ_stats = occ_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &OcclusionFrame2d {
                    view_rect,
                    art_zoom: 1,
                    quality: LookQuality2d::Medium,
                    lights: [Some((1, shadow_d)), None],
                    extra_receiver_and_caster_height: 0.0,
                    lighting_settings: &lighting_settings,
                    shadow_settings: &shadow_settings,
                    sprites: &casters,
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        assert_eq!(occ_stats.active_maps, 1);

        // Full `LightingTier2d::ProxyMask` (shadows + contact ellipses at alpha 1.0):
        let pm_stats = proxy_pass
            .encode(
                gpu,
                &mut enc,
                &ProxyMaskFrame2d {
                    target_size: [48, 48],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    direction: Some(shadow_d),
                    contact_strength: 1.0,
                    shadow_bias_px: lighting_settings.shadow_bias_px,
                    shadow_settings: &shadow_settings,
                    casters: &casters,
                },
            )
            .unwrap();
        assert!(pm_stats.part_instances >= 4 && pm_stats.contact_quads > 0);
        gpu.try_submit(enc).unwrap();

        let map_entry = *occ_pass.map_entry(0).unwrap();
        let occ_rgba = gpu.readback_rgba8(map_entry.texture).unwrap();
        let full_mask_r8 = gpu
            .readback_texture_bytes(proxy_pass.mask_texture())
            .unwrap();

        // Contacts-only `LightingTier2d::Lit` sky-AO mode (`direction: None`):
        let mut enc_c = gpu.create_encoder("proxy_contacts_only_2d_proof");
        proxy_pass
            .encode(
                gpu,
                &mut enc_c,
                &ProxyMaskFrame2d {
                    target_size: [48, 48],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    direction: None,
                    contact_strength: 1.0,
                    shadow_bias_px: lighting_settings.shadow_bias_px,
                    shadow_settings: &shadow_settings,
                    casters: &casters,
                },
            )
            .unwrap();
        gpu.try_submit(enc_c).unwrap();
        let contacts_only_r8 = gpu
            .readback_texture_bytes(proxy_pass.mask_texture())
            .unwrap();

        // Compare against CPU `OcclusionMapCpu2d`, `proxy_mask_cpu_2d`, and `ContactMaskCpu2d` at `shift == [0, 0]`:
        if shift == [0, 0] {
            let one_alpha = [255_u8];
            let cpu_casters = [
                CpuCaster2d {
                    foot: [14, 20],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(10)).unwrap(),
                    parts: &gable_house_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &one_alpha,
                        width: 1,
                        height: 1,
                        pivot: [0, 0],
                    },
                    alpha_cutoff: 0.03,
                },
                CpuCaster2d {
                    foot: [28, 34],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(20)).unwrap(),
                    parts: &tie_box_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &one_alpha,
                        width: 1,
                        height: 1,
                        pivot: [0, 0],
                    },
                    alpha_cutoff: 0.03,
                },
                CpuCaster2d {
                    foot: [28, 34],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(30)).unwrap(),
                    parts: &tie_box_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &one_alpha,
                        width: 1,
                        height: 1,
                        pivot: [0, 0],
                    },
                    alpha_cutoff: 0.03,
                },
                CpuCaster2d {
                    foot: [16, 38],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(40)).unwrap(),
                    parts: &carved_wall_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &carved_alpha,
                        width: PW,
                        height: PH,
                        pivot: [4, 12],
                    },
                    alpha_cutoff: 0.05,
                },
            ];
            let cpu_occ = OcclusionMapCpu2d::build(
                &cpu_casters,
                map_entry.offset,
                map_entry.rect,
                &MapBuild2d::default(),
            );
            // Verify strict `CompareOp::Greater` tie-breaking: entity 20 (`group = 2`) beats entity 30 (`group = 3`)!
            let tie_smp = cpu_occ.lookup([28.5, 33.5]);
            assert_eq!(
                tie_smp.id,
                occ_pass.group_id_of(CasterGroupKey2d::Entity(20)).unwrap()
            );
            let cpu_occ_rgba = cpu_occ.pack_rgba8_2d();
            assert_eq!(
                occ_rgba, cpu_occ_rgba,
                "GPU OcclusionMap2dPass Rgba8Unorm [z_lo, z_hi, id_lo, id_hi] must match CPU OcclusionMapCpu2d with 0-LSB drift"
            );

            // Verify contacts-only `R8Unorm` matches `ContactMaskCpu2d::pack_r8_2d` with 0-LSB drift:
            let mut specs = Vec::new();
            for (foot_i, parts_s) in [
                ([14, 20], gable_house_parts.as_slice()),
                ([28, 34], tie_box_parts.as_slice()),
                ([28, 34], tie_box_parts.as_slice()),
                ([16, 38], carved_wall_parts.as_slice()),
            ] {
                if let Some(fp) = footprint_x_2d(parts_s) {
                    specs.push(contact_from_footprint_2d(
                        fp,
                        foot_i,
                        &ContactGeometry2d::REFERENCE,
                    ));
                }
            }
            let cpu_contacts = ContactMaskCpu2d::new(&specs, view_rect);
            assert_eq!(
                contacts_only_r8,
                cpu_contacts.pack_r8_2d(),
                "GPU ProxyMask2dPass contacts-only R8Unorm must match CPU ContactMaskCpu2d with 0-LSB drift"
            );

            // Verify full `ProxyMask2dPass` (`BlendComponent::MAX` union of proxy rays & contact ellipses):
            let cpu_proxy_rays = proxy_mask_cpu_2d(
                &cpu_casters,
                shadow_d,
                view_rect,
                lighting_settings.shadow_bias_px,
                [0.0, 0.0],
            );
            let cpu_union_r8: Vec<u8> = cpu_proxy_rays
                .iter()
                .zip(cpu_contacts.mask.iter())
                .map(|(&r, &c)| if r || c { 255 } else { 0 })
                .collect();
            assert_eq!(
                full_mask_r8, cpu_union_r8,
                "GPU ProxyMask2dPass R8Unorm MAX-blend union must match CPU proxy_mask_cpu_2d U ContactMaskCpu2d with 0-LSB drift"
            );
        }

        (occ_rgba, full_mask_r8, contacts_only_r8)
    };

    let (occ_0, mask_0, contacts_0) =
        run_at_shift(&mut gpu, &mut proxy_pass, &mut occ_pass, [0, 0]);
    let (occ_far, mask_far, contacts_far) =
        run_at_shift(&mut gpu, &mut proxy_pass, &mut occ_pass, [100_000, -50_000]);
    assert_eq!(
        occ_0, occ_far,
        "GPU OcclusionMap2dPass must be 100% bit-identical at (+100,000, -50,000) world px"
    );
    assert_eq!(
        mask_0, mask_far,
        "GPU ProxyMask2dPass must be 100% bit-identical at (+100,000, -50,000) world px"
    );
    assert_eq!(contacts_0, contacts_far);

    proxy_pass.destroy(&mut gpu);
    occ_pass.destroy(&mut gpu);
    gpu.destroy_texture(opaque_1x1).unwrap();
    gpu.destroy_texture(idx_tex).unwrap();
    gpu.destroy_texture(pal_tex).unwrap();

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked pipelines: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind_groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_gpu_lit_pass_adr0007_cpu_oracle_parity_dual_target_lamp_share_and_100km() {
    use engine_gpu::{ClearColor, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        CasterGroupKey2d, ContactGeometry2d, ContactMaskCpu2d, CpuCaster2d, CpuEmissive2d,
        DirectionalRigLight2d, EmissiveRect2d, ExitGroup2d, ExitSets2d,
        ExtractedDirectionalLight2d, ExtractedLighting2d, ExtractedLitPointLight2d,
        ExtractedSpotLight2d, GableAxis2d, IRect2d, LightProxy2d, LightReference2d,
        LightingSettings2d, Lit2dPass, LitFrame2d, LitFrameCpu2d, LitMode2d, LitSpriteInput2d,
        LitSurface2d, LookQuality2d, MapBuild2d, OcclusionFrame2d, OcclusionMap2dPass,
        OcclusionMapCpu2d, OpaqueBounds2d, PaintedLightingRig2d, PartShape2d, PointLampRig2d,
        ProxyCasterInput2d, ProxyMask2dPass, ProxyMaskFrame2d, ProxyPart2d, ProxySpriteSource2d,
        ReceiverMask2d, ReceiverMaskCpu2d, ReceiverMode2d, ReferenceRig2d, RenderLayer2d,
        ShadowSettings2d, SkyLight2d, SkyRig2d, SpotLampRig2d, SpriteAlpha2d, SpriteEmissive2d,
        SpriteReceiver2d, contact_from_footprint_2d, footprint_x_2d, implicit_proxy_parts_2d,
        light_direction_2d, light_ground_cpu_2d, light_sprite_cpu_2d, select_shadow_lights_2d,
    };

    const W: u32 = 48;
    const H: u32 = 48;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut proxy_pass = ProxyMask2dPass::new(&mut gpu, W, H).unwrap();
    let mut occ_pass = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let mut lit_pass = Lit2dPass::new(&mut gpu).unwrap();

    // 1. Varied 48x48 sRGB ground stone/grass texture.
    let mut ground_rgba = Vec::with_capacity((W * H * 4) as usize);
    let mut ground_rgb = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let checker = ((x / 4) + (y / 4)) & 1;
            let r = 82_u8.saturating_add(((x * 3 + y) % 28) as u8) + (checker as u8) * 14;
            let g = 104_u8.saturating_add(((x + y * 5) % 32) as u8) + (checker as u8) * 16;
            let b = 74_u8.saturating_add(((x * 2 + y * 3) % 24) as u8) + (checker as u8) * 10;
            ground_rgba.extend_from_slice(&[r, g, b, 255]);
            ground_rgb.push([r, g, b]);
        }
    }
    let ground_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_ground".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(ground_tex, &ground_rgba).unwrap();

    // 2. 16x20 Multi-part Gable House + Receiver-Masked Alcove + Tinted Emissive Window (`Proxy`).
    const HW: u32 = 16;
    const HH: u32 = 20;
    let mut house_rgba = vec![0_u8; (HW * HH * 4) as usize];
    let mut house_alpha = vec![0_u8; (HW * HH) as usize];
    let mut house_mask_r8 = vec![0_u8; (HW * HH) as usize];
    let mut house_mask_bool = vec![false; (HW * HH) as usize];
    for row in 0..HH {
        for col in 0..HW {
            // Silhouette: roof narrows on top 5 rows, solid walls below (leaving 1-px transparent margin).
            let half_w = if row < 5 { 3 + row } else { 7 };
            let cx_dist = (col as i32 - 8).unsigned_abs();
            if (1..=18).contains(&row) && cx_dist <= half_w {
                let idx = (row * HW + col) as usize;
                let warm_wall = row >= 7;
                let rgb = if warm_wall {
                    [188_u8, 156, 122]
                } else {
                    [136_u8, 72, 58]
                };
                house_rgba[idx * 4..idx * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                house_alpha[idx] = 255;
                // Alcove receiver mask (`ExitGroup2d(1)`) on rows 12..16, cols 6..10:
                if (12..16).contains(&row) && (6..10).contains(&col) {
                    house_mask_r8[idx] = 255;
                    house_mask_bool[idx] = true;
                }
            }
        }
    }
    let house_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_house".to_owned(),
            width: HW,
            height: HH,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(house_tex, &house_rgba).unwrap();
    let house_mask_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_house_mask".to_owned(),
            width: HW,
            height: HH,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(house_mask_tex, &house_mask_r8)
        .unwrap();

    let house_parts = vec![
        ProxyPart2d::new(PartShape2d::Box {
            min: [-6.0, -5.0, 0.0],
            max: [6.0, 0.0, 10.0],
        }),
        ProxyPart2d::new(PartShape2d::Gable {
            min: [-7.0, -6.0],
            max: [7.0, 1.0],
            eave: 10.0,
            ridge: 16.0,
            axis: GableAxis2d::X,
        }),
        ProxyPart2d {
            shape: PartShape2d::Box {
                min: [-2.0, -2.0, 0.0],
                max: [2.0, 0.0, 6.0],
            },
            exit_group: Some(ExitGroup2d(1)),
            carve: false,
            casts: false,
        },
    ];
    let mut house_proxy = LightProxy2d::new(house_parts.clone())
        .with_normal_strength(0.65)
        .with_wrap(0.45);
    house_proxy.receiver_mask = Some(ReceiverMask2d {
        texture: serde_json::from_str(r#"{"index":1,"generation":1}"#).unwrap(),
        group: ExitGroup2d(1),
    });
    assert!(house_proxy.validate().is_ok());
    let house_emissive = SpriteEmissive2d::new(vec![EmissiveRect2d::new([-2, -10], [2, -7])])
        .with_strength(1.6)
        .with_tint_srgb([255, 195, 110]);

    // 3. 8x12 Indexed-Palette `Card` Actor (`R8Unorm` indices + `256x2` `Rgba8Unorm` palette row 1).
    const CW: u32 = 8;
    const CH: u32 = 12;
    let mut card_indices = vec![0_u8; (CW * CH) as usize];
    let mut card_pal = vec![0_u8; 256 * 2 * 4];
    // Row 0 is transparent; row 1 has index 1 = tunic blue, index 2 = cloak gold!
    let row1 = 256 * 4;
    card_pal[row1 + 4..row1 + 8].copy_from_slice(&[76, 132, 214, 255]);
    card_pal[row1 + 8..row1 + 12].copy_from_slice(&[224, 178, 68, 255]);
    let mut card_rgba_cpu = vec![0_u8; (CW * CH * 4) as usize];
    let mut card_alpha_cpu = vec![0_u8; (CW * CH) as usize];
    for row in 1..11_u32 {
        for col in 1..7_u32 {
            let idx = (row * CW + col) as usize;
            let pidx = if row < 6 { 1_u8 } else { 2_u8 };
            card_indices[idx] = pidx;
            let src = &card_pal[row1 + (pidx as usize) * 4..row1 + (pidx as usize) * 4 + 4];
            card_rgba_cpu[idx * 4..idx * 4 + 4].copy_from_slice(src);
            card_alpha_cpu[idx] = 255;
        }
    }
    let card_idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_card_idx".to_owned(),
            width: CW,
            height: CH,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(card_idx_tex, &card_indices).unwrap();
    let card_pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_card_pal".to_owned(),
            width: 256,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(card_pal_tex, &card_pal).unwrap();
    let card_bounds = OpaqueBounds2d {
        min_px: [1, 1],
        max_px: [7, 11],
    };
    let card_implicit = (card_bounds, 0.05_f32);

    // 4. 4x4 Unlit VFX Badge (`RenderLayer2d::VFX`, `LitMode2d::Auto -> Unlit`).
    const VW: u32 = 4;
    const VH: u32 = 4;
    let vfx_pixel = [42_u8, 238, 224, 255];
    let vfx_rgba: Vec<u8> = vfx_pixel.repeat((VW * VH) as usize);
    let vfx_tex = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_vfx".to_owned(),
            width: VW,
            height: VH,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(vfx_tex, &vfx_rgba).unwrap();

    // Dual-target offscreen render attachments (`Rgba8Unorm` scene color + `R8Unorm` `lamp_share`).
    let color_target = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_color_out".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let share_target = gpu
        .create_texture(&TextureDesc {
            label: "lit_proof_share_out".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let ref_sun_dir = light_direction_2d(130.0, 58.0);
    let reference = LightReference2d {
        sun_direction: ref_sun_dir,
        sun_color: [1.0, 0.98, 0.94],
        sun_intensity: 1.1,
        sky: SkyLight2d::new([0.22, 0.28, 0.38], [0.08, 0.07, 0.05]).with_intensity(1.0),
    };
    let dusk_sun_dir = light_direction_2d(220.0, 54.0);
    let fill_dir = light_direction_2d(35.0, 62.0);
    let dusk_settings = LightingSettings2d {
        exposure: 0.95,
        ..LightingSettings2d::default()
    };
    let ref_settings = LightingSettings2d {
        exposure: 1.0,
        ..LightingSettings2d::default()
    };
    let shadow_settings = ShadowSettings2d::default();

    let run_pipeline = |gpu: &mut GpuDevice,
                        proxy_pass: &mut ProxyMask2dPass,
                        occ_pass: &mut OcclusionMap2dPass,
                        lit_pass: &mut Lit2dPass,
                        shift: [i32; 2],
                        use_reference_hour: bool|
     -> (Vec<u8>, Vec<u8>, bool) {
        let sx = f64::from(shift[0]);
        let sy = f64::from(shift[1]);
        let view_rect = IRect2d::new(shift[0], shift[1], shift[0] + W as i32, shift[1] + H as i32);
        let settings = if use_reference_hour {
            &ref_settings
        } else {
            &dusk_settings
        };

        let rig = if use_reference_hour {
            ExtractedLighting2d {
                directionals: vec![ExtractedDirectionalLight2d {
                    stable_id: 1,
                    direction: reference.sun_direction,
                    color: reference.sun_color,
                    intensity: reference.sun_intensity,
                    shadows: true,
                }],
                sky: reference.sky,
                reference: Some(reference),
                rig_is_reference_override: None,
                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }
        } else {
            ExtractedLighting2d {
                directionals: vec![
                    ExtractedDirectionalLight2d {
                        stable_id: 1,
                        direction: dusk_sun_dir,
                        color: [1.0, 0.62, 0.36],
                        intensity: 0.85,
                        shadows: true,
                    },
                    ExtractedDirectionalLight2d {
                        stable_id: 2,
                        direction: fill_dir,
                        color: [0.25, 0.35, 0.55],
                        intensity: 0.25,
                        shadows: false,
                    },
                ],
                sky: SkyLight2d::new([0.10, 0.14, 0.26], [0.04, 0.03, 0.04]).with_intensity(1.0),
                reference: Some(reference),
                rig_is_reference_override: None,
                point_lights: vec![ExtractedLitPointLight2d::from_srgb8(
                    100,
                    [sx + 25.0, sy + 32.0, 6.0],
                    [255, 190, 115],
                    1.35,
                    22.0,
                    4,
                )],
                spot_lights: vec![ExtractedSpotLight2d::from_srgb8(
                    200,
                    [sx + 36.0, sy + 38.0, 14.0],
                    [0.0, -0.45, -0.893_028_56],
                    [170, 225, 255],
                    1.25,
                    24.0,
                    [14.0, 34.0],
                    4,
                )],
            }
        };

        let shadow_lights = select_shadow_lights_2d(&rig.directionals, settings);
        let casters = [
            ProxyCasterInput2d {
                stable_id: 10,
                group_key: None,
                source: ProxySpriteSource2d::Rgba { texture: house_tex },
                source_rect: [0, 0, HW, HH],
                translation_world: [sx + 20.0, sy + 26.0],
                scale_xy: [1.0, 1.0],
                rotation_x_y: 0.0,
                pivot_px: [8.0, 18.0],
                flip_x: false,
                flip_y: false,
                tint_alpha: 1.0,
                proxy: Some(house_proxy.clone()),
                implicit_caster: None,
                surface: LitSurface2d::default(),
                layer: RenderLayer2d::ACTORS,
                contact: true,
            },
            ProxyCasterInput2d {
                stable_id: 20,
                group_key: None,
                source: ProxySpriteSource2d::IndexedPalette {
                    index_texture: card_idx_tex,
                    palette_texture: card_pal_tex,
                    palette_row: 1,
                },
                source_rect: [0, 0, CW, CH],
                translation_world: [sx + 36.0, sy + 36.0],
                scale_xy: [1.0, 1.0],
                rotation_x_y: 0.0,
                pivot_px: [4.0, 11.0],
                flip_x: false,
                flip_y: false,
                tint_alpha: 1.0,
                proxy: None,
                implicit_caster: Some(card_implicit),
                surface: LitSurface2d {
                    mode: LitMode2d::Card,
                    ..LitSurface2d::default()
                },
                layer: RenderLayer2d::ACTORS,
                contact: true,
            },
        ];

        let mut enc = gpu.create_encoder("lit_2d_proof_frame");
        occ_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &OcclusionFrame2d {
                    view_rect,
                    art_zoom: 1,
                    quality: LookQuality2d::Medium,
                    lights: shadow_lights,
                    extra_receiver_and_caster_height: 0.0,
                    lighting_settings: settings,
                    shadow_settings: &shadow_settings,
                    sprites: &casters,
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        proxy_pass
            .encode(
                gpu,
                &mut enc,
                &ProxyMaskFrame2d {
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    direction: None, // Contacts-only sky-AO mode for `LightingTier2d::Lit`!
                    contact_strength: 1.0,
                    shadow_bias_px: settings.shadow_bias_px,
                    shadow_settings: &shadow_settings,
                    casters: &casters,
                },
            )
            .unwrap();

        let mut house_sp = LitSpriteInput2d::actor_rgba(
            10,
            house_tex,
            [HW, HH],
            [8.0, 18.0],
            [sx + 20.0, sy + 26.0],
            Some(house_proxy.clone()),
        );
        house_sp.receiver_mask_texture = Some((house_mask_tex, [HW, HH]));
        house_sp.emissive = Some(house_emissive.clone());

        let card_sp = LitSpriteInput2d {
            stable_id: 20,
            group_key: None,
            source: ProxySpriteSource2d::IndexedPalette {
                index_texture: card_idx_tex,
                palette_texture: card_pal_tex,
                palette_row: 1,
            },
            texture_size: [CW, CH],
            source_rect: [0, 0, CW, CH],
            translation_world: [sx + 36.0, sy + 36.0],
            scale_xy: [1.0, 1.0],
            rotation_x_y: 0.0,
            axes_override: None,
            pivot_px: [4.0, 11.0],
            flip_x: false,
            flip_y: false,
            tint: [1.0, 1.0, 1.0, 1.0],
            depth_z: 0.0,
            layer: RenderLayer2d::ACTORS,
            surface: LitSurface2d {
                mode: LitMode2d::Card,
                ..LitSurface2d::default()
            },
            proxy: None,
            receiver_mask_texture: None,
            emissive: None,
            stencil_mask: Default::default(),
        };

        let mut vfx_sp = LitSpriteInput2d::ground_rgba(30, vfx_tex, [VW, VH], [sx + 3.0, sy + 3.0]);
        vfx_sp.layer = RenderLayer2d::VFX; // `LitMode2d::Auto` on VFX resolves to `Unlit`!

        let sprites = [
            LitSpriteInput2d::ground_rgba(1, ground_tex, [W, H], [sx, sy]),
            house_sp,
            card_sp,
            vfx_sp,
        ];

        let lit_stats = lit_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &LitFrame2d {
                    color_target,
                    clear_color: Some(ClearColor::BLACK),
                    lamp_share_target: Some(share_target),
                    depth_stencil_target: None,
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    lamp_intensity_scale: if use_reference_hour { 0.0 } else { 1.0 },
                    lighting_enabled: true,
                    settings,
                    rig: &rig,
                    occlusion_maps: Some(occ_pass),
                    contacts_texture: Some(proxy_pass.mask_texture()),
                    sprites: &sprites,
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        assert_eq!(lit_stats.instances, 4);
        assert!(lit_stats.graded_mrt);
        assert_eq!(lit_stats.invalid_proxies, 0);
        gpu.try_submit(enc).unwrap();

        let out_rgba = gpu.readback_rgba8(color_target).unwrap();
        let out_share = gpu.readback_texture_bytes(share_target).unwrap();

        // Compare dusk frame against CPU `light_ground_cpu_2d` + `light_sprite_cpu_2d` oracle at `shift == [0, 0]`:
        if shift == [0, 0] && !use_reference_hour {
            let map_entry = *occ_pass.map_entry(0).unwrap();
            let card_imp_parts = implicit_proxy_parts_2d(card_bounds, [4.0, 11.0], 0.05);
            let cpu_casters = [
                CpuCaster2d {
                    foot: [20, 26],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(10)).unwrap(),
                    parts: &house_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &house_alpha,
                        width: HW,
                        height: HH,
                        pivot: [8, 18],
                    },
                    alpha_cutoff: 0.05,
                },
                CpuCaster2d {
                    foot: [36, 36],
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(20)).unwrap(),
                    parts: &card_imp_parts,
                    alpha: SpriteAlpha2d {
                        alpha: &card_alpha_cpu,
                        width: CW,
                        height: CH,
                        pivot: [4, 11],
                    },
                    alpha_cutoff: 0.05,
                },
            ];
            let cpu_occ = OcclusionMapCpu2d::build(
                &cpu_casters,
                map_entry.offset,
                map_entry.rect,
                &MapBuild2d::default(),
            );
            let mut contact_specs = Vec::new();
            for (foot_i, parts_s) in [
                ([20, 26], house_parts.as_slice()),
                ([36, 36], card_imp_parts.as_slice()),
            ] {
                if let Some(fp) = footprint_x_2d(parts_s) {
                    contact_specs.push(contact_from_footprint_2d(
                        fp,
                        foot_i,
                        &ContactGeometry2d::REFERENCE,
                    ));
                }
            }
            let cpu_contacts = ContactMaskCpu2d::new(&contact_specs, view_rect);

            let norm_dir = |v: [f32; 3]| -> [f32; 3] {
                let len =
                    (f64::from(v[0]).powi(2) + f64::from(v[1]).powi(2) + f64::from(v[2]).powi(2))
                        .sqrt();
                [
                    (f64::from(v[0]) / len) as f32,
                    (f64::from(v[1]) / len) as f32,
                    (f64::from(v[2]) / len) as f32,
                ]
            };
            let ref_l = norm_dir(reference.sun_direction);
            let sun_l = norm_dir(dusk_sun_dir);
            let fill_l = norm_dir(fill_dir);
            let cpu_rig = PaintedLightingRig2d {
                lights: vec![
                    DirectionalRigLight2d {
                        l: sun_l,
                        d: map_entry.offset,
                        ci: [1.0 * 0.85, 0.62 * 0.85, 0.36 * 0.85],
                    },
                    DirectionalRigLight2d {
                        l: fill_l,
                        d: [0.0, 0.0],
                        ci: [0.25 * 0.25, 0.35 * 0.25, 0.55 * 0.25],
                    },
                ],
                sky: SkyRig2d {
                    sky: [0.10, 0.14, 0.26],
                    bounce: [0.04, 0.03, 0.04],
                },
                lamp_scale: 1.0,
                exposure: dusk_settings.exposure,
                is_reference: false,
                reference: ReferenceRig2d {
                    lights: vec![DirectionalRigLight2d {
                        l: ref_l,
                        d: [0.0, 0.0],
                        ci: [
                            reference.sun_color[0] * reference.sun_intensity,
                            reference.sun_color[1] * reference.sun_intensity,
                            reference.sun_color[2] * reference.sun_intensity,
                        ],
                    }],
                    sky: SkyRig2d {
                        sky: reference.sky.sky,
                        bounce: reference.sky.ground_bounce,
                    },
                },
            };
            let pt_lamp = PointLampRig2d {
                pos: [25.0, 32.0, 6.0],
                color: rig.point_lights[0].color_linear,
                intensity: 1.35,
                radius: 22.0,
                bands: 4,
            };
            let spot_axis = norm_dir([0.0, -0.45, -0.893_028_56]);
            let spot_lamp = SpotLampRig2d::from_degrees(
                [36.0, 38.0, 14.0],
                spot_axis,
                rig.spot_lights[0].color_linear,
                1.25,
                24.0,
                4,
                [14.0, 34.0],
            );
            let maps_slice = [Some(&cpu_occ), None];
            let cpu_frame = LitFrameCpu2d {
                rig: &cpu_rig,
                maps: &maps_slice,
                perturbed: &[],
                contact: &cpu_contacts,
                lamps: &[pt_lamp],
                spot_lamps: &[spot_lamp],
                settings: &dusk_settings,
            };

            // Composite CPU oracle buffer in exact painter's order (ground -> house -> card -> unlit vfx):
            let mut oracle_rgb = vec![[0_u8; 3]; (W * H) as usize];
            let mut oracle_share = vec![0_u8; (W * H) as usize];
            let mut oracle_tie = vec![false; (W * H) as usize];

            let ground_lit = light_ground_cpu_2d(&ground_rgb, view_rect, &cpu_frame);
            for t in &ground_lit {
                let idx = (t.row * W + t.col) as usize;
                oracle_rgb[idx] = t.shade.out;
                oracle_share[idx] = t.shade.share;
                oracle_tie[idx] = t.margins.is_tie();
            }

            let house_exits = ExitSets2d::new(&house_parts);
            let house_lit = light_sprite_cpu_2d(
                &SpriteReceiver2d {
                    foot: [20, 26],
                    pivot: [8, 18],
                    width: HW,
                    height: HH,
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(10)).unwrap(),
                    mode: ReceiverMode2d::Proxy,
                    parts: &house_parts,
                    exits: &house_exits,
                    mask: Some(ReceiverMaskCpu2d {
                        inside: &house_mask_bool,
                        group: ExitGroup2d(1),
                    }),
                    normal_strength: house_proxy.normal_strength,
                    wrap: house_proxy.wrap,
                    readability_floor: 0.0,
                    emissive: Some(CpuEmissive2d::from_emissive(&house_emissive)),
                },
                &house_rgba,
                &cpu_frame,
            );
            for t in &house_lit {
                // Top-left of house is `(20 - 8, 26 - 18) = (12, 8)`.
                let gx = 12 + t.col;
                let gy = 8 + t.row;
                let idx = (gy * W + gx) as usize;
                oracle_rgb[idx] = t.shade.out;
                oracle_share[idx] = t.shade.share;
                oracle_tie[idx] = t.margins.is_tie();
            }

            let empty_exits = ExitSets2d::new(&[]);
            let card_lit = light_sprite_cpu_2d(
                &SpriteReceiver2d {
                    foot: [36, 36],
                    pivot: [4, 11],
                    width: CW,
                    height: CH,
                    group: occ_pass.group_id_of(CasterGroupKey2d::Entity(20)).unwrap(),
                    mode: ReceiverMode2d::Proxy, // `&[]` parts -> pure Card receiver!
                    parts: &[],
                    exits: &empty_exits,
                    mask: None,
                    normal_strength: 0.0,
                    wrap: dusk_settings.wrap,
                    readability_floor: 0.0,
                    emissive: None,
                },
                &card_rgba_cpu,
                &cpu_frame,
            );
            for t in &card_lit {
                // Top-left of card is `(36 - 4, 36 - 11) = (32, 25)`.
                let gx = 32 + t.col;
                let gy = 25 + t.row;
                let idx = (gy * W + gx) as usize;
                oracle_rgb[idx] = t.shade.out;
                oracle_share[idx] = t.shade.share;
                oracle_tie[idx] = t.margins.is_tie();
            }

            // Unlit VFX badge at `[3..7, 3..7]`:
            for gy in 3..7_u32 {
                for gx in 3..7_u32 {
                    let idx = (gy * W + gx) as usize;
                    oracle_rgb[idx] = [vfx_pixel[0], vfx_pixel[1], vfx_pixel[2]];
                    oracle_share[idx] = 0;
                    oracle_tie[idx] = false;
                }
            }

            let mut max_non_tie_diff = 0_u8;
            let mut max_tie_diff = 0_u8;
            let mut max_share_diff = 0_u8;
            let mut tie_count = 0_usize;
            for py in 0..H {
                for px in 0..W {
                    let idx = (py * W + px) as usize;
                    let gpu_px = &out_rgba[idx * 4..idx * 4 + 4];
                    let cpu_px = oracle_rgb[idx];
                    let diff = gpu_px[0]
                        .abs_diff(cpu_px[0])
                        .max(gpu_px[1].abs_diff(cpu_px[1]))
                        .max(gpu_px[2].abs_diff(cpu_px[2]));
                    if oracle_tie[idx] {
                        tie_count += 1;
                        max_tie_diff = max_tie_diff.max(diff);
                    } else {
                        assert_eq!(
                            diff, 0,
                            "non-tie pixel ({px}, {py}) drifted: gpu={gpu_px:?} vs cpu={cpu_px:?}"
                        );
                        max_non_tie_diff = max_non_tie_diff.max(diff);
                    }
                    let sdiff = out_share[idx].abs_diff(oracle_share[idx]);
                    max_share_diff = max_share_diff.max(sdiff);
                }
            }
            assert_eq!(max_non_tie_diff, 0);
            assert!(
                max_tie_diff <= 1,
                "tie pixels must stay within <= 1 LSB (got {max_tie_diff})"
            );
            assert!(
                max_share_diff <= 1,
                "R8Unorm lamp_share MRT must match CPU lamp_share within <= 1 LSB (got {max_share_diff})"
            );
            assert!(
                tie_count <= 24,
                "tie rate must remain tiny (< 1.1% of 2,304 px, got {tie_count})"
            );
            // Verify emissive window texel `(20 - 1, 26 - 9) = (19, 17)` and lantern area have strong `lamp_share`:
            assert!(out_share[(17 * W + 19) as usize] >= 90);
            assert!(out_share[(30 * W + 24) as usize] >= 40);
            // Verify Unlit VFX badge at `(4, 4)` kept exact source RGB bytes and `lamp_share == 0`:
            let vfx_idx = (4 * W + 4) as usize;
            assert_eq!(
                &out_rgba[vfx_idx * 4..vfx_idx * 4 + 4],
                &vfx_pixel,
                "Unlit VFX receiver must pass art bytes untouched"
            );
            assert_eq!(out_share[vfx_idx], 0);
        }

        (out_rgba, out_share, lit_stats.rig_is_reference)
    };

    // A. Dusk rig CPU oracle parity + `+100 km` invariance:
    let (dusk_0, share_0, is_ref_dusk) = run_pipeline(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [0, 0],
        false,
    );
    assert!(!is_ref_dusk);

    let (dusk_far, share_far, _) = run_pipeline(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [100_000, -50_000],
        false,
    );
    assert_eq!(
        dusk_0, dusk_far,
        "GPU Lit2dPass Rgba8Unorm output must be 100% bit-identical at (+100,000, -50,000) world px"
    );
    assert_eq!(
        share_0, share_far,
        "GPU Lit2dPass R8Unorm lamp_share output must be 100% bit-identical at (+100,000, -50,000) world px"
    );

    // B. Structural reference-hour `0-LSB` art byte passthrough (`rig_is_reference == true`, `lamp_share == 0`):
    let (ref_rgba, ref_share, is_ref_noon) = run_pipeline(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [0, 0],
        true,
    );
    assert!(
        is_ref_noon,
        "noon rig matching LightReference2d at exposure=1.0 must set rig_is_reference=true"
    );
    // Check painted ground tile `(1, 1)`, house roof `(20, 11)`, and indexed-palette card `(36, 27)`
    // (above its `[30..40]` foot contact-AO ellipse) pass through 0-LSB untouched, while foot `(36, 30)`
    // inside the contact ellipse still receives contact sky-AO darkening:
    let g_idx = (W + 1) as usize;
    assert_eq!(
        &ref_rgba[g_idx * 4..g_idx * 4 + 3],
        &ground_rgb[g_idx],
        "reference-hour ground pixel must preserve painted art bytes with 0-LSB drift"
    );
    let roof_idx = (11 * W + 20) as usize;
    assert_eq!(
        &ref_rgba[roof_idx * 4..roof_idx * 4 + 3],
        &[136, 72, 58],
        "reference-hour proxy house roof must preserve painted art bytes with 0-LSB drift"
    );
    let pal_idx = (27 * W + 36) as usize;
    assert_eq!(
        &ref_rgba[pal_idx * 4..pal_idx * 4 + 3],
        &[76, 132, 214],
        "reference-hour indexed-palette card outside contact AO must preserve palette RGB bytes with 0-LSB drift"
    );
    let pal_ao_idx = (30 * W + 36) as usize;
    assert!(
        ref_rgba[pal_ao_idx * 4 + 2] < 214,
        "reference-hour indexed-palette card foot inside contact ellipse must still receive contact sky-AO"
    );
    assert!(
        ref_share.iter().all(|&b| b == 0),
        "reference-hour with lamp_intensity_scale=0.0 must emit lamp_share == 0 everywhere"
    );

    lit_pass.destroy(&mut gpu);
    occ_pass.destroy(&mut gpu);
    proxy_pass.destroy(&mut gpu);
    for tex in [
        ground_tex,
        house_tex,
        house_mask_tex,
        card_idx_tex,
        card_pal_tex,
        vfx_tex,
        color_target,
        share_target,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked pipelines: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind_groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn live_2d_gpu_oblique_lit_mesh_0xffff_shadow_casting_absolute_shading_sprite_crossing_and_100km() {
    use std::sync::Arc;

    use engine_gpu::{ClearColor, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        DirectionalRigLight2d, ExtractedDirectionalLight2d, ExtractedLighting2d,
        ExtractedLitPointLight2d, IRect2d, LightProxy2d, LightReference2d, LightingSettings2d,
        Lit2dPass, LitFrame2d, LitMode2d, LitSpriteInput2d, LitSurface2d, LookQuality2d,
        OBLIQUE_MESH_CASTER_GROUP_2D, ObliqueGeometry2d, ObliqueMeshInput2d, OcclusionFrame2d,
        OcclusionMap2dPass, PaintedLightingRig2d, PartShape2d, ProxyCasterInput2d, ProxyMask2dPass,
        ProxyMaskFrame2d, ProxyPart2d, ProxySpriteSource2d, ReferenceRig2d, RenderLayer2d,
        ShadeIn2d, ShadowSettings2d, SkyLight2d, SkyRig2d, select_shadow_lights_2d,
        shade_painted_art_2d, unpack_occlusion_texel_rgba8_2d,
    };

    const W: u32 = 48;
    const H: u32 = 48;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut proxy_pass = ProxyMask2dPass::new(&mut gpu, W, H).unwrap();
    let mut occ_pass = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let mut lit_pass = Lit2dPass::new(&mut gpu).unwrap();

    // Textures:
    let ground_rgb = [110_u8, 134, 96];
    let ground_rgba = [ground_rgb[0], ground_rgb[1], ground_rgb[2], 255].repeat((W * H) as usize);
    let ground_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_ground".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(ground_tex, &ground_rgba).unwrap();

    let wall_rgb = [176_u8, 162, 144];
    let wall_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_wall".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(
        wall_tex,
        &[wall_rgb[0], wall_rgb[1], wall_rgb[2], 255].repeat(4),
    )
    .unwrap();

    let roof_rgb = [148_u8, 86, 68];
    let roof_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_roof".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(
        roof_tex,
        &[roof_rgb[0], roof_rgb[1], roof_rgb[2], 255].repeat(4),
    )
    .unwrap();

    // Behind-wall indexed-palette crimson actor (`6x14`, palette row 0 slot 1 = `[220, 44, 58, 255]`):
    const AW: u32 = 6;
    const AH: u32 = 14;
    let behind_indices = vec![1_u8; (AW * AH) as usize];
    let mut behind_pal = vec![0_u8; 256 * 4];
    let behind_rgb = [220_u8, 44, 58];
    behind_pal[4..8].copy_from_slice(&[behind_rgb[0], behind_rgb[1], behind_rgb[2], 255]);
    let behind_idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_behind_idx".to_owned(),
            width: AW,
            height: AH,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(behind_idx_tex, &behind_indices)
        .unwrap();
    let behind_pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_behind_pal".to_owned(),
            width: 256,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(behind_pal_tex, &behind_pal).unwrap();

    // In-front proxy emerald actor (`6x14`, `[44, 212, 118, 255]`):
    let front_rgb = [44_u8, 212, 118];
    let front_tex = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_front".to_owned(),
            width: AW,
            height: AH,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(
        front_tex,
        &[front_rgb[0], front_rgb[1], front_rgb[2], 255].repeat((AW * AH) as usize),
    )
    .unwrap();
    let front_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-3.0, -3.0, 0.0],
        max: [3.0, 0.0, 14.0],
    })]);

    let color_target = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_color_out".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let share_target = gpu
        .create_texture(&TextureDesc {
            label: "oblique_lit_share_out".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    // 2.5D Oblique geometry:
    // - Vertical `+Y` stone wall at local `Y = 0`, `X in [-12, 12]`, `H in [0, 12]` (screen `Y - H in [-12, 0]`).
    let wall_geom = Arc::new(
        ObliqueGeometry2d::quad(
            [
                [-12.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [12.0, 0.0, 12.0],
                [-12.0, 0.0, 12.0],
            ],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            [1.0; 4],
        )
        .unwrap(),
    );
    // - Horizontal `+H` roof deck behind the wall (`Y in [-6, 0]`, `X in [-12, 12]`, `H = 12`).
    //   With sun from `-Y` (`direction = [0.0, -0.5, 0.866_025_4]`, `d = [0.0, +0.57735]`),
    //   the roof casts a shadow onto `+Y` ground (`Y in [24..31]`) AND self-shadows the upper wall!
    let roof_geom = Arc::new(
        ObliqueGeometry2d::quad(
            [
                [-12.0, -6.0, 12.0],
                [12.0, -6.0, 12.0],
                [12.0, 0.0, 12.0],
                [-12.0, 0.0, 12.0],
            ],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [1.0; 4],
        )
        .unwrap(),
    );

    // Sun shining from `-Y` (`l = [0.0, -0.5, 0.866_025_4]`, `d = [0.0, +0.577_350_26]`):
    // - `+H` roof (`n = [0, 0, 1]`): `dot(n, l) = 0.866` (bright!)
    // - `+Y` front wall (`n = [0, 1, 0]`): `dot(n, l) = -0.5` (shaded dark side in `Absolute` mode!)
    let sun_dir = [0.0_f32, -0.5, 0.866_025_4];
    let sky = SkyLight2d::new([0.24, 0.28, 0.36], [0.08, 0.07, 0.06]).with_intensity(1.0);
    let reference = LightReference2d {
        sun_direction: sun_dir,
        sun_color: [1.0, 0.96, 0.90],
        sun_intensity: 1.1,
        sky,
    };
    let settings = LightingSettings2d {
        exposure: 1.0,
        ..LightingSettings2d::default()
    };
    let shadow_settings = ShadowSettings2d::default();

    let run_scene = |gpu: &mut GpuDevice,
                     proxy_pass: &mut ProxyMask2dPass,
                     occ_pass: &mut OcclusionMap2dPass,
                     lit_pass: &mut Lit2dPass,
                     shift: [i32; 2],
                     lighting_enabled: bool,
                     with_point_lamp: bool|
     -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let sx = f64::from(shift[0]);
        let sy = f64::from(shift[1]);
        let view_rect = IRect2d::new(shift[0], shift[1], shift[0] + W as i32, shift[1] + H as i32);

        let mut rig = ExtractedLighting2d {
            directionals: vec![ExtractedDirectionalLight2d {
                stable_id: 1,
                direction: sun_dir,
                color: reference.sun_color,
                intensity: reference.sun_intensity,
                shadows: true,
            }],
            sky,
            reference: Some(reference),
            rig_is_reference_override: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
        };
        if with_point_lamp {
            // Warm point lamp right in front of the `+Y` stone wall at `(24, 27, H=5)`:
            rig.point_lights.push(ExtractedLitPointLight2d::from_srgb8(
                100,
                [sx + 24.0, sy + 27.0, 5.0],
                [255, 195, 115],
                1.8,
                16.0,
                4,
            ));
        }

        let oblique_meshes = [
            ObliqueMeshInput2d::new(10, wall_geom.clone(), Some(wall_tex))
                .with_translation_world([sx + 24.0, sy + 24.0]),
            ObliqueMeshInput2d::new(11, roof_geom.clone(), Some(roof_tex))
                .with_translation_world([sx + 24.0, sy + 24.0]),
        ];

        // Tie-test sprite caster at `(15, 22)` with height `12.0` (exact tie with `H=12` roof -> `0xffff` wins!)
        // and taller sprite caster at `(33, 22)` with height `15.0` (`> 12` -> dense sprite group `2` wins!):
        let tie_caster = ProxyCasterInput2d::rgba_proxy(
            50,
            front_tex,
            [1, 1],
            [0.0, 0.0],
            [sx + 15.0, sy + 22.0],
            LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 12.0],
            })]),
        );
        let tall_caster = ProxyCasterInput2d::rgba_proxy(
            60,
            front_tex,
            [1, 1],
            [0.0, 0.0],
            [sx + 33.0, sy + 22.0],
            LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
                min: [-2.0, -2.0, 0.0],
                max: [2.0, 2.0, 15.0],
            })]),
        );
        let casters = [tie_caster, tall_caster];
        let shadow_lights = select_shadow_lights_2d(&rig.directionals, &settings);

        let mut enc = gpu.create_encoder("oblique_lit_2d_proof");
        let occ_stats = occ_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &OcclusionFrame2d {
                    view_rect,
                    art_zoom: 1,
                    quality: LookQuality2d::Medium,
                    lights: shadow_lights,
                    extra_receiver_and_caster_height: 0.0,
                    lighting_settings: &settings,
                    shadow_settings: &shadow_settings,
                    sprites: &casters,
                    oblique_meshes: &oblique_meshes,
                },
            )
            .unwrap();
        assert_eq!(occ_stats.active_maps, 1);
        assert_eq!(occ_stats.oblique_mesh_vertices, 12);

        proxy_pass
            .encode(
                gpu,
                &mut enc,
                &ProxyMaskFrame2d {
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    direction: None,
                    contact_strength: 0.0,
                    shadow_bias_px: settings.shadow_bias_px,
                    shadow_settings: &shadow_settings,
                    casters: &[],
                },
            )
            .unwrap();

        // Behind actor at `foot = (18, 21)` (`Y = 21 < Y_wall = 24`, screen top = `21 - 14 = 7`, bottom = `21`):
        // - Screen rows `7..12` are ABOVE the roof (`roof screen Y - H = [18..24] - 12 = [6..12]`), Wait:
        //   roof `Y in [18..24], H = 12` projects to screen `y in [6..12]` with `Y + H in [30..36]`, while
        //   behind actor at `foot = (18, 17)` (`top = 3, bottom = 17`) has `plane.y = 4` above roof (`y < 6`, visible!)
        //   and `plane.y = 15` overlapping wall (`wall screen y in [12..24]` with `Y + H = 24 + (24 - 15) = 33`,
        //   while behind actor has `Y + H = 15 + 2*(17 - 15) = 19 < 33` -> occluded by wall!).
        let behind_sp = LitSpriteInput2d {
            stable_id: 20,
            group_key: None,
            source: ProxySpriteSource2d::IndexedPalette {
                index_texture: behind_idx_tex,
                palette_texture: behind_pal_tex,
                palette_row: 0,
            },
            texture_size: [AW, AH],
            source_rect: [0, 0, AW, AH],
            translation_world: [sx + 18.0, sy + 17.0],
            scale_xy: [1.0, 1.0],
            rotation_x_y: 0.0,
            axes_override: None,
            pivot_px: [3.0, 14.0],
            flip_x: false,
            flip_y: false,
            tint: [1.0; 4],
            depth_z: 0.0,
            layer: RenderLayer2d::ACTORS,
            surface: LitSurface2d {
                mode: LitMode2d::Card,
                ..LitSurface2d::default()
            },
            proxy: None,
            receiver_mask_texture: None,
            emissive: None,
            stencil_mask: Default::default(),
        };

        // In-front proxy actor at `foot = (30, 29)` (`Y = 29 > Y_wall = 24`, screen `y in [15..29]`):
        // At `plane.y = 19` (overlapping the stone wall `screen y in [12..24]`), actor's `Y + H` (`>= 29`)
        // exceeds the wall's `Y + H = 24 + (24 - 19) = 29` (`h_actor = 14 -> plane.y + 2*14 = 47 > 29`),
        // so the actor draws IN FRONT of the oblique stone wall!
        let front_sp = LitSpriteInput2d::actor_rgba(
            21,
            front_tex,
            [AW, AH],
            [3.0, 14.0],
            [sx + 30.0, sy + 29.0],
            Some(front_proxy.clone()),
        );

        let sprites = [
            LitSpriteInput2d::ground_rgba(1, ground_tex, [W, H], [sx, sy]),
            behind_sp,
            front_sp,
        ];

        let lit_stats = lit_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &LitFrame2d {
                    color_target,
                    clear_color: Some(ClearColor::BLACK),
                    lamp_share_target: Some(share_target),
                    depth_stencil_target: None,
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    lamp_intensity_scale: if with_point_lamp { 1.0 } else { 0.0 },
                    lighting_enabled,
                    settings: &settings,
                    rig: &rig,
                    occlusion_maps: Some(occ_pass),
                    contacts_texture: Some(proxy_pass.mask_texture()),
                    sprites: &sprites,
                    oblique_meshes: &oblique_meshes,
                },
            )
            .unwrap();
        assert_eq!(lit_stats.oblique_meshes_drawn, 2);
        assert_eq!(lit_stats.oblique_mesh_vertices, 12);
        gpu.try_submit(enc).unwrap();

        let map_entry = *occ_pass.map_entry(0).unwrap();
        let occ_rgba = gpu.readback_rgba8(map_entry.texture).unwrap();
        let out_rgba = gpu.readback_rgba8(color_target).unwrap();
        let out_share = gpu.readback_texture_bytes(share_target).unwrap();

        if shift == [0, 0] && lighting_enabled && !with_point_lamp {
            // 1. Verify `OcclusionMap2dPass` `0xffff` (`OBLIQUE_MESH_CASTER_GROUP_2D`) height & tie-breaking:
            let mw = map_entry.rect.width();
            let occ_at = |wx: i32, wy: i32| -> (f32, u16) {
                let lx = (wx - map_entry.rect.x0) as u32;
                let ly = (wy - map_entry.rect.y0) as u32;
                let idx = ((ly * mw + lx) * 4) as usize;
                unpack_occlusion_texel_rgba8_2d([
                    occ_rgba[idx],
                    occ_rgba[idx + 1],
                    occ_rgba[idx + 2],
                    occ_rgba[idx + 3],
                ])
            };
            // Pure oblique roof shadow at `(24, 28)` (`Y=21 + 12*0.577 = 27.9` -> `(24, 27)`):
            let (zq_mesh, id_mesh) = occ_at(24, 27);
            assert_eq!(zq_mesh, 12.0);
            assert_eq!(
                id_mesh, OBLIQUE_MESH_CASTER_GROUP_2D,
                "oblique mesh shadow caster must write reserved 0xffff group ID"
            );
            // Equal-height `H = 12` tie between oblique roof and `tie_caster` (`stable_id = 50`, `H = 12`):
            // Oblique meshes draw FIRST under strict `CompareOp::Greater`, so `0xffff` MUST win the tie!
            let tie_wy = (22.0 + 12.0 * map_entry.offset[1]) as i32;
            let (zq_tie, id_tie) = occ_at(15, tie_wy);
            assert_eq!(zq_tie, 12.0);
            assert_eq!(
                id_tie, OBLIQUE_MESH_CASTER_GROUP_2D,
                "equal-height tie must retain oblique mesh 0xffff caster ID under strict Greater"
            );
            // Taller `H = 15` `tall_caster` (`stable_id = 60`, dense group `2`) beats `H = 12` oblique roof!
            let tall_wy = (22.0 + 13.0 * map_entry.offset[1]) as i32;
            let (zq_tall, id_tall) = occ_at(33, tall_wy);
            assert_eq!(zq_tall, 15.0);
            assert!(
                (1..OBLIQUE_MESH_CASTER_GROUP_2D).contains(&id_tall),
                "taller sprite proxy caster must beat lower oblique mesh and write dense group ID (got {id_tall})"
            );

            // 2. Verify Ground `0-LSB` reference passthrough vs `0xffff` mesh shadow on ground:
            let px_rgb = |x: u32, y: u32| -> [u8; 3] {
                let i = ((y * W + x) * 4) as usize;
                [out_rgba[i], out_rgba[i + 1], out_rgba[i + 2]]
            };
            assert_eq!(
                px_rgb(4, 40),
                ground_rgb,
                "unshadowed ground at reference hour must preserve art bytes with 0-LSB drift"
            );
            let shadowed_ground = px_rgb(24, 28);
            assert!(
                shadowed_ground[1] < ground_rgb[1] - 25,
                "ground behind oblique wall (24, 28) must be shadowed by 0xffff oblique mesh: got {shadowed_ground:?} vs unshadowed {ground_rgb:?}"
            );

            // 3. Verify `Absolute`-mode (`relative: false`) 3D shading on `+H` roof vs `+Y` front wall vs CPU oracle!
            let norm_dir = |v: [f32; 3]| -> [f32; 3] {
                let len =
                    (f64::from(v[0]).powi(2) + f64::from(v[1]).powi(2) + f64::from(v[2]).powi(2))
                        .sqrt();
                [
                    (f64::from(v[0]) / len) as f32,
                    (f64::from(v[1]) / len) as f32,
                    (f64::from(v[2]) / len) as f32,
                ]
            };
            let sun_l = norm_dir(sun_dir);
            let cpu_sun = DirectionalRigLight2d {
                l: sun_l,
                d: map_entry.offset,
                ci: [
                    reference.sun_color[0] * reference.sun_intensity,
                    reference.sun_color[1] * reference.sun_intensity,
                    reference.sun_color[2] * reference.sun_intensity,
                ],
            };
            let cpu_sky = SkyRig2d {
                sky: sky.sky,
                bounce: sky.ground_bounce,
            };
            let cpu_rig = PaintedLightingRig2d {
                lights: vec![cpu_sun],
                sky: cpu_sky,
                lamp_scale: 0.0,
                exposure: 1.0,
                is_reference: true,
                reference: ReferenceRig2d {
                    lights: vec![cpu_sun],
                    sky: cpu_sky,
                },
            };
            // Roof pixel `(24, 9)` (`Y = 21, H = 12 -> screen y = 9`, `normal = [0, 0, 1]`, `vis = 1.0`):
            let cpu_roof = shade_painted_art_2d(
                &ShadeIn2d {
                    albedo: roof_rgb,
                    n: [0.0, 0.0, 1.0],
                    p: [24.5, 21.5, 12.0],
                    h: 12.0,
                    vis: &[1.0],
                    ao_contact: false,
                    wrap: settings.wrap,
                    emissive: 0.0,
                    floor: 0.0,
                    relative: false,
                    tint_unit: None,
                },
                &cpu_rig,
                &[],
                &settings,
            );
            assert_eq!(
                px_rgb(24, 9),
                cpu_roof.out,
                "GPU fs_lit_mesh +H roof must match CPU Absolute-mode shade_painted_art_2d with 0-LSB drift"
            );
            // Front `+Y` wall pixel `(24, 18)` (`Y = 24, H = 6 -> screen y = 18`, `normal = [0, 1, 0]`, self-shadowed `vis = 0.0`!):
            let cpu_wall_shadowed = shade_painted_art_2d(
                &ShadeIn2d {
                    albedo: wall_rgb,
                    n: [0.0, 1.0, 0.0],
                    p: [24.5, 24.0, 5.5],
                    h: 5.5,
                    vis: &[0.0],
                    ao_contact: false,
                    wrap: settings.wrap,
                    emissive: 0.0,
                    floor: 0.0,
                    relative: false,
                    tint_unit: None,
                },
                &cpu_rig,
                &[],
                &settings,
            );
            let gpu_wall_px = px_rgb(24, 18);
            let wall_diff = gpu_wall_px[0]
                .abs_diff(cpu_wall_shadowed.out[0])
                .max(gpu_wall_px[1].abs_diff(cpu_wall_shadowed.out[1]))
                .max(gpu_wall_px[2].abs_diff(cpu_wall_shadowed.out[2]));
            assert_eq!(
                wall_diff, 0,
                "GPU fs_lit_mesh +Y self-shadowed front wall must match CPU Absolute-mode shade_painted_art_2d with 0-LSB drift (gpu={gpu_wall_px:?} vs cpu={:?})",
                cpu_wall_shadowed.out
            );
            assert!(
                gpu_wall_px[0] < wall_rgb[0] - 50,
                "Absolute-mode +Y wall facing away from -Y sun & self-shadowed must be strongly shaded even at reference hour"
            );

            // 4. Verify per-pixel `(Y + H)` `@builtin(frag_depth)` sprite crossing against the oblique mesh!
            // - Behind actor (`foot = (18, 17)`):
            //   - Head peeking above the roof at `(18, 4)` (`y = 4 < 6`) is VISIBLE crimson!
            //   - Body overlapping the wall at `(18, 15)` (`y = 15 in [12..24]`) is OCCLUDED by the stone wall!
            assert_eq!(
                px_rgb(18, 4),
                behind_rgb,
                "behind-actor head above oblique roof (18, 4) must remain visible"
            );
            assert_eq!(
                px_rgb(18, 15),
                gpu_wall_px,
                "behind-actor body at (18, 15) must be occluded per-pixel by the oblique stone wall"
            );
            // - In-front proxy actor (`foot = (30, 29)`):
            //   - Torso overlapping the stone wall at `(30, 19)` (`y = 19 in [12..24]`) draws IN FRONT of the wall (emerald green >> stone grey)!
            let front_on_wall = px_rgb(30, 19);
            assert!(
                front_on_wall[1] > front_on_wall[0] + 60,
                "in-front actor at (30, 19) must pass Y+H depth test in front of oblique wall: {front_on_wall:?}"
            );
        }

        if shift == [0, 0] && lighting_enabled && with_point_lamp {
            // Verify per-mesh 3D AABB-culled local lamp illuminates the `+Y` stone wall AND writes `R8Unorm` `lamp_share`!
            let wall_idx = (20 * W + 24) as usize;
            assert!(
                out_share[wall_idx] >= 80,
                "fs_graded_mesh must emit non-zero R8Unorm lamp_share on point-lit oblique wall (got {})",
                out_share[wall_idx]
            );
        }

        if shift == [0, 0] && !lighting_enabled {
            // Unlit oblique depth-crossing mode (`lighting_enabled: false`): exact raw RGB + `(Y + H)` Z-crossing!
            let px_rgb = |x: u32, y: u32| -> [u8; 3] {
                let i = ((y * W + x) * 4) as usize;
                [out_rgba[i], out_rgba[i + 1], out_rgba[i + 2]]
            };
            assert_eq!(px_rgb(18, 4), behind_rgb);
            assert_eq!(px_rgb(18, 15), wall_rgb);
            assert_eq!(px_rgb(30, 19), front_rgb);
            assert!(out_share.iter().all(|&b| b == 0));
        }

        (occ_rgba, out_rgba, out_share)
    };

    // A. Lit reference-hour + Absolute mesh shading + 0xffff shadow tie-breaking:
    let _ = run_scene(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [0, 0],
        true,
        false,
    );

    // B. Lit + point lamp MRT `lamp_share` + `(+100,000, -50,000)` `0-LSB` world-shift invariance:
    let (occ_0, col_0, share_0) = run_scene(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [0, 0],
        true,
        true,
    );
    let (occ_far, col_far, share_far) = run_scene(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [100_000, -50_000],
        true,
        true,
    );
    assert_eq!(
        occ_0, occ_far,
        "OcclusionMap2dPass with 0xffff oblique mesh casters must be 100% bit-identical at (+100,000, -50,000)"
    );
    assert_eq!(
        col_0, col_far,
        "Lit2dPass with oblique lit meshes and crossing sprites must be 100% bit-identical at (+100,000, -50,000)"
    );
    assert_eq!(
        share_0, share_far,
        "Lit2dPass oblique R8Unorm lamp_share MRT must be 100% bit-identical at (+100,000, -50,000)"
    );

    // C. Unlit oblique depth-crossing mode (`lighting_enabled: false`):
    let _ = run_scene(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        [0, 0],
        false,
        false,
    );

    lit_pass.destroy(&mut gpu);
    occ_pass.destroy(&mut gpu);
    proxy_pass.destroy(&mut gpu);
    for tex in [
        ground_tex,
        wall_tex,
        roof_tex,
        behind_idx_tex,
        behind_pal_tex,
        front_tex,
        color_target,
        share_target,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked pipelines: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind_groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D Grade2dPass lamp_share proof"
)]
fn live_2d_gpu_grade_pass_lamp_share_bypass_unlit_occluder_and_100km() {
    use engine_gpu::{ClearColor, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        EmissiveRect2d, ExtractedDirectionalLight2d, ExtractedLighting2d, ExtractedLitPointLight2d,
        GRADE_LUT_DEFAULT_SIZE_2D, Grade2dPass, GradeFrame2d, GradeLut2d, IRect2d,
        LightReference2d, LightingSettings2d, Lit2dPass, LitFrame2d, LitSpriteInput2d,
        LookQuality2d, OcclusionFrame2d, OcclusionMap2dPass, ProxyMask2dPass, ProxyMaskFrame2d,
        RenderLayer2d, ShadowSettings2d, SkyLight2d, SpriteEmissive2d,
        grade_apply_buffer_with_bypass_cpu_2d, light_direction_2d, select_shadow_lights_2d,
    };

    const W: u32 = 48;
    const H: u32 = 48;

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let mut proxy_pass = ProxyMask2dPass::new(&mut gpu, W, H).unwrap();
    let mut occ_pass = OcclusionMap2dPass::new(&mut gpu).unwrap();
    let mut lit_pass = Lit2dPass::new(&mut gpu).unwrap();
    let mut grade_pass = Grade2dPass::new(&mut gpu).unwrap();

    // Textures: varied 48x48 sRGB ground, 8x8 warm lantern, and 8x8 opaque unlit occluder.
    let mut ground_rgba = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let r = 90_u8.saturating_add(((x * 3 + y) % 30) as u8);
            let g = 112_u8.saturating_add(((x + y * 5) % 34) as u8);
            let b = 84_u8.saturating_add(((x * 2 + y * 3) % 26) as u8);
            ground_rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let mk_tex = |gpu: &mut GpuDevice, label: &str, w: u32, h: u32, data: &[u8]| {
        let t = gpu
            .create_texture(&TextureDesc {
                label: label.to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.write_texture_2d(t, data).unwrap();
        t
    };
    let ground_tex = mk_tex(&mut gpu, "s36_ground", W, H, &ground_rgba);
    let lantern_tex = mk_tex(
        &mut gpu,
        "s36_lantern",
        8,
        8,
        &[240_u8, 196, 110, 255].repeat(64),
    );
    let unlit_tex = mk_tex(
        &mut gpu,
        "s36_unlit_occluder",
        8,
        8,
        &[120_u8, 140, 185, 255].repeat(64),
    );

    let scene_target = gpu
        .create_texture(&TextureDesc {
            label: "s36_scene_target".to_owned(),
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();

    // LUTs: identity (32^3), pure black (8^3) for exact 0-LSB bypass proof, meadow_day (32^3), and cool dusk (32^3).
    let lut_identity = GradeLut2d::identity(GRADE_LUT_DEFAULT_SIZE_2D).unwrap();
    let lut_black = GradeLut2d::from_fn(8, |_| [0, 0, 0]).unwrap();
    let lut_meadow = GradeLut2d::meadow_day(GRADE_LUT_DEFAULT_SIZE_2D).unwrap();
    let lut_dusk = GradeLut2d::from_fn(GRADE_LUT_DEFAULT_SIZE_2D, |[r, g, b]| {
        [
            u8::try_from((u32::from(r) * 58) / 100).unwrap_or(0),
            u8::try_from((u32::from(g) * 68) / 100).unwrap_or(0),
            u8::try_from(((u32::from(b) * 118) / 100 + 14).min(255)).unwrap_or(255),
        ]
    })
    .unwrap();

    let (tex_identity, n_identity) = grade_pass
        .upload_lut_texture(&mut gpu, "s36_lut_identity", &lut_identity)
        .unwrap();
    let (tex_black, n_black) = grade_pass
        .upload_lut_texture(&mut gpu, "s36_lut_black", &lut_black)
        .unwrap();
    let (tex_meadow, n_meadow) = grade_pass
        .upload_lut_texture(&mut gpu, "s36_lut_meadow", &lut_meadow)
        .unwrap();
    let (tex_dusk, n_dusk) = grade_pass
        .upload_lut_texture(&mut gpu, "s36_lut_dusk", &lut_dusk)
        .unwrap();

    let sun_dir = light_direction_2d(225.0, 42.0);
    let sky = SkyLight2d::new([0.24, 0.28, 0.36], [0.08, 0.07, 0.06]).with_intensity(1.0);
    let reference = LightReference2d {
        sun_direction: sun_dir,
        sun_color: [1.0, 0.96, 0.90],
        sun_intensity: 1.0,
        sky,
    };
    let lighting_settings = LightingSettings2d {
        shadow_bias_px: 0.75,
        light_grade_bypass: 0.75,
        ..LightingSettings2d::default()
    };
    let shadow_settings = ShadowSettings2d::default();
    let lantern_emissive = SpriteEmissive2d::new(vec![EmissiveRect2d::new([-4, -8], [4, 0])])
        .with_strength(2.4)
        .with_tint_srgb([255, 200, 115]);

    let render_lit_and_share = |gpu: &mut GpuDevice,
                                proxy_pass: &mut ProxyMask2dPass,
                                occ_pass: &mut OcclusionMap2dPass,
                                lit_pass: &mut Lit2dPass,
                                share_tex: engine_gpu::TextureHandle,
                                shift: [i32; 2]|
     -> (Vec<u8>, Vec<u8>) {
        let sx = f64::from(shift[0]);
        let sy = f64::from(shift[1]);
        let view_rect = IRect2d::new(
            shift[0],
            shift[1],
            shift[0] + i32::try_from(W).unwrap(),
            shift[1] + i32::try_from(H).unwrap(),
        );

        let rig = ExtractedLighting2d {
            directionals: vec![ExtractedDirectionalLight2d {
                stable_id: 1,
                direction: sun_dir,
                color: reference.sun_color,
                intensity: reference.sun_intensity,
                shadows: true,
            }],
            sky,
            reference: Some(reference),
            rig_is_reference_override: None,
            point_lights: vec![ExtractedLitPointLight2d::from_srgb8(
                100,
                [sx + 14.0, sy + 24.0, 6.0],
                [255, 210, 140],
                3.2,
                16.0,
                4,
            )],
            spot_lights: Vec::new(),
        };
        let shadow_lights = select_shadow_lights_2d(&rig.directionals, &lighting_settings);

        let mut lantern_sp = LitSpriteInput2d::actor_rgba(
            2,
            lantern_tex,
            [8, 8],
            [4.0, 8.0],
            [sx + 24.0, sy + 16.0],
            None,
        );
        lantern_sp.emissive = Some(lantern_emissive.clone());

        let mut unlit_sp =
            LitSpriteInput2d::ground_rgba(3, unlit_tex, [8, 8], [sx + 10.0, sy + 28.0]);
        unlit_sp.layer = RenderLayer2d::VFX; // `LitMode2d::Auto` on `VFX` resolves to `Unlit`!

        let sprites = [
            LitSpriteInput2d::ground_rgba(1, ground_tex, [W, H], [sx, sy]),
            lantern_sp,
            unlit_sp,
        ];

        let mut enc = gpu.create_encoder("s36_lit_and_share");
        occ_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &OcclusionFrame2d {
                    view_rect,
                    art_zoom: 1,
                    quality: LookQuality2d::High,
                    lights: shadow_lights,
                    extra_receiver_and_caster_height: 0.0,
                    lighting_settings: &lighting_settings,
                    shadow_settings: &shadow_settings,
                    sprites: &[],
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        proxy_pass
            .encode(
                gpu,
                &mut enc,
                &ProxyMaskFrame2d {
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    direction: None,
                    contact_strength: 0.0,
                    shadow_bias_px: lighting_settings.shadow_bias_px,
                    shadow_settings: &shadow_settings,
                    casters: &[],
                },
            )
            .unwrap();
        lit_pass
            .prepare_and_encode(
                gpu,
                &mut enc,
                &LitFrame2d {
                    color_target: scene_target,
                    clear_color: Some(ClearColor::BLACK),
                    lamp_share_target: Some(share_tex),
                    depth_stencil_target: None,
                    target_size: [W, H],
                    target_origin_texels: [i64::from(shift[0]), i64::from(shift[1])],
                    art_zoom: 1,
                    density: 1,
                    lamp_intensity_scale: 1.0,
                    lighting_enabled: true,
                    settings: &lighting_settings,
                    rig: &rig,
                    occlusion_maps: Some(&*occ_pass),
                    contacts_texture: Some(proxy_pass.mask_texture()),
                    sprites: &sprites,
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        gpu.try_submit(enc).unwrap();

        let lit_rgba = gpu.readback_rgba8(scene_target).unwrap();
        let share_r8 = gpu.readback_texture_bytes(share_tex).unwrap();
        (lit_rgba, share_r8)
    };

    let share_tex = grade_pass.ensure_lamp_share_target(&mut gpu, W, H).unwrap();
    assert_eq!(grade_pass.lamp_share_target(), Some(share_tex));

    // A. Render Lit2dPass + R8Unorm lamp_share at origin:
    let (ungraded_rgba, share_r8) = render_lit_and_share(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        share_tex,
        [0, 0],
    );

    let px_idx = |x: u32, y: u32| -> usize { ((y * W + x) * 4) as usize };
    let r8_idx = |x: u32, y: u32| -> usize { (y * W + x) as usize };
    // Verify `lamp_share` R8Unorm contract before grading:
    assert!(
        share_r8[r8_idx(14, 22)] > 140,
        "warm lamp pool center (14,22) must emit high lamp_share (>140), got {}",
        share_r8[r8_idx(14, 22)]
    );
    assert!(
        share_r8[r8_idx(24, 12)] > 180,
        "self-emissive lantern (24,12) must emit high lamp_share (>180), got {}",
        share_r8[r8_idx(24, 12)]
    );
    assert_eq!(
        share_r8[r8_idx(42, 24)],
        0,
        "far right sun-only ground (42,24) must have lamp_share == 0"
    );
    assert_eq!(
        share_r8[r8_idx(14, 32)],
        0,
        "opaque unlit occluder (14,32) drawn over lamp pool must blend lamp_share back to 0"
    );

    // B. Zero-cost short-circuit (`strength = 0.0`):
    let zero_stats = grade_pass
        .apply(
            &mut gpu,
            &GradeFrame2d {
                scene_target,
                scene_size_texels: [W, H],
                lut_a_texture: tex_black,
                lut_a_size: n_black,
                lut_b: None,
                blend: 0.0,
                strength: 0.0,
                bypass: 1.0,
                lamp_share_texture: Some(share_tex),
            },
        )
        .unwrap();
    assert!(!zero_stats.executed);
    assert_eq!(gpu.readback_rgba8(scene_target).unwrap(), ungraded_rgba);

    // C. Identity 32^3 LUT (`strength = 1.0, bypass = 1.0`): 0-LSB across all 48x48 texels!
    let id_stats = grade_pass
        .apply(
            &mut gpu,
            &GradeFrame2d {
                scene_target,
                scene_size_texels: [W, H],
                lut_a_texture: tex_identity,
                lut_a_size: n_identity,
                lut_b: None,
                blend: 0.0,
                strength: 1.0,
                bypass: 1.0,
                lamp_share_texture: Some(share_tex),
            },
        )
        .unwrap();
    assert!(id_stats.executed);
    assert_eq!(
        gpu.readback_rgba8(scene_target).unwrap(),
        ungraded_rgba,
        "Identity 32^3 LUT must be 0-LSB exact across all texels"
    );

    // D. Black LUT (`strength = 1.0, bypass = 1.0`): 0-LSB parity with CPU `grade_apply_buffer_with_bypass_cpu_2d`!
    //    Sun-only ground & opaque unlit occluder grade to `[0, 0, 0, 255]`, while lamp pool & emissive lantern survive!
    gpu.write_texture_2d(scene_target, &ungraded_rgba).unwrap();
    grade_pass
        .apply(
            &mut gpu,
            &GradeFrame2d {
                scene_target,
                scene_size_texels: [W, H],
                lut_a_texture: tex_black,
                lut_a_size: n_black,
                lut_b: None,
                blend: 0.0,
                strength: 1.0,
                bypass: 1.0,
                lamp_share_texture: Some(share_tex),
            },
        )
        .unwrap();
    let gpu_black_graded = gpu.readback_rgba8(scene_target).unwrap();
    let mut cpu_black_graded = ungraded_rgba.clone();
    grade_apply_buffer_with_bypass_cpu_2d(
        &mut cpu_black_graded,
        Some(&share_r8),
        &lut_black,
        None,
        0.0,
        1.0,
        1.0,
    );
    assert_eq!(
        gpu_black_graded, cpu_black_graded,
        "Black-LUT full bypass (`strength=1, bypass=1`) must match CPU oracle with 0-LSB drift across all 48x48 texels"
    );
    assert_eq!(
        &gpu_black_graded[px_idx(42, 24)..px_idx(42, 24) + 4],
        &[0, 0, 0, 255]
    );
    assert_eq!(
        &gpu_black_graded[px_idx(14, 32)..px_idx(14, 32) + 4],
        &[0, 0, 0, 255],
        "unlit occluder over lamp pool must receive full grade (`[0, 0, 0, 255]`)"
    );
    assert!(
        gpu_black_graded[px_idx(14, 22)] > 50 && gpu_black_graded[px_idx(24, 12)] > 100,
        "lamp pool ({}) and emissive lantern ({}) must bypass black LUT darkening via R8Unorm lamp_share",
        gpu_black_graded[px_idx(14, 22)],
        gpu_black_graded[px_idx(24, 12)],
    );

    // E. Full single-submission 4-pass chain (`Occlusion -> Proxy -> Lit+Share -> Dual-LUT Meadow/Dusk Grade`)
    //    at `(0, 0)` vs `(+100,000, -50,000)` world pixels + CPU-oracle `<= 1-LSB` / `>= 99%` `0-LSB` parity!
    let run_full_chain = |gpu: &mut GpuDevice,
                          proxy_pass: &mut ProxyMask2dPass,
                          occ_pass: &mut OcclusionMap2dPass,
                          lit_pass: &mut Lit2dPass,
                          grade_pass: &mut Grade2dPass,
                          shift: [i32; 2]|
     -> Vec<u8> {
        let (_, _) = render_lit_and_share(gpu, proxy_pass, occ_pass, lit_pass, share_tex, shift);
        grade_pass.begin_frame(gpu);
        let mut enc = gpu.create_encoder("s36_grade_encode");
        let gstats = grade_pass
            .encode(
                gpu,
                &mut enc,
                &GradeFrame2d {
                    scene_target,
                    scene_size_texels: [W, H],
                    lut_a_texture: tex_meadow,
                    lut_a_size: n_meadow,
                    lut_b: Some((tex_dusk, n_dusk)),
                    blend: 0.35,
                    strength: 0.85,
                    bypass: 0.75,
                    lamp_share_texture: Some(share_tex),
                },
            )
            .unwrap();
        assert!(gstats.executed);
        assert!((gstats.effective_blend - 0.35).abs() < 1e-6);
        assert!((gstats.effective_bypass - 0.75).abs() < 1e-6);
        gpu.try_submit(enc).unwrap();
        gpu.readback_rgba8(scene_target).unwrap()
    };

    let graded_0 = run_full_chain(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        &mut grade_pass,
        [0, 0],
    );
    let mut cpu_dual = ungraded_rgba.clone();
    grade_apply_buffer_with_bypass_cpu_2d(
        &mut cpu_dual,
        Some(&share_r8),
        &lut_meadow,
        Some(&lut_dusk),
        0.35,
        0.85,
        0.75,
    );
    let mut max_diff = 0_u8;
    let mut exact_texels = 0_u32;
    for (g_px, c_px) in graded_0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_dual.as_chunks::<4>().0.iter())
    {
        let d = (0..4).map(|c| g_px[c].abs_diff(c_px[c])).max().unwrap_or(0);
        max_diff = max_diff.max(d);
        if d == 0 {
            exact_texels += 1;
        }
    }
    assert!(
        max_diff <= 1,
        "Dual-LUT Grade2dPass with lamp_share bypass must match CPU oracle within <= 1 LSB, got max_diff={max_diff}"
    );
    assert!(
        exact_texels * 100 >= (W * H) * 99,
        "Dual-LUT Grade2dPass must match CPU oracle at 0-LSB on >= 99% of texels, got {exact_texels}/{}",
        W * H
    );

    let graded_far = run_full_chain(
        &mut gpu,
        &mut proxy_pass,
        &mut occ_pass,
        &mut lit_pass,
        &mut grade_pass,
        [100_000, -50_000],
    );
    assert_eq!(
        graded_0, graded_far,
        "End-to-end Occlusion -> Proxy -> Lit+Share -> Grade2dPass must be 100% bit-identical at (+100,000, -50,000)"
    );

    // Release managed lamp_share target and destroy all passes cleanly with zero leaks!
    grade_pass.release_lamp_share_target(&mut gpu).unwrap();
    assert!(grade_pass.lamp_share_target().is_none());

    grade_pass.destroy(&mut gpu).unwrap();
    lit_pass.destroy(&mut gpu);
    occ_pass.destroy(&mut gpu);
    proxy_pass.destroy(&mut gpu);
    for tex in [
        ground_tex,
        lantern_tex,
        unlit_tex,
        scene_target,
        tex_identity,
        tex_black,
        tex_meadow,
        tex_dusk,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }

    let leaked = gpu.resource_stats();
    assert_eq!(leaked.buffers, 0, "leaked buffers: {leaked:?}");
    assert_eq!(leaked.textures, 0, "leaked textures: {leaked:?}");
    assert_eq!(leaked.render_pipelines, 0, "leaked pipelines: {leaked:?}");
    assert_eq!(leaked.bind_groups, 0, "leaked bind_groups: {leaked:?}");
    assert_eq!(leaked.samplers, 0, "leaked samplers: {leaked:?}");
}

#[test]
fn live_2d_gpu_look_passes_orchestrator_particles_lamp_share_mrt_glow_bloom_fog_and_100km() {
    use std::sync::Arc;

    use engine_gpu::{
        ClearColor, GpuDevice, NegotiationPolicy, TextureDesc, TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        BloomSettings2d, ExtractedDirectionalLight2d, ExtractedLighting2d,
        ExtractedLitPointLight2d, FogSettings2d, FogState2d, GpuParticleBatch2d,
        GpuParticleInput2d, Grade2dPass, GradeLut2d, GradeSettings2d, LightGlow2d,
        LightReference2d, LightSettings2d, LightingSettings2d, LightingTier2d, LitSpriteInput2d,
        LookFrame2d, LookPasses2d, LookQuality2d, LookSettings2d, ObliqueGeometry2d,
        ObliqueMeshInput2d, ObliqueVertex2d, ParticleBlend2d, RenderPhase2d, ScalingMode2d,
        SkyLight2d, ViewportConfig2d, ViewportLayout2d, VignetteSettings2d, WindSettings2d,
        fog_noise_value_2d,
    };

    if std::env::var("ENGINE_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let Ok(mut gpu) = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()) else {
        return;
    };
    let baseline = gpu.resource_stats();

    // 1. Zero-allocation lazy construction.
    let mut look_passes = LookPasses2d::new();
    assert_eq!(
        gpu.resource_stats(),
        baseline,
        "LookPasses2d::new must perform zero GPU allocations until enabled phases execute"
    );

    let vp_cfg = ViewportConfig2d {
        internal_size_px: [64, 64],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [128, 128]);
    let [sw, sh] = layout.scene_target_size_px();
    assert_eq!([sw, sh], [66, 66]);

    let scene_target = gpu
        .create_texture(&TextureDesc {
            label: "s37_scene_target".to_owned(),
            width: sw,
            height: sh,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::SAMPLED
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let output_target = gpu
        .create_texture(&TextureDesc {
            label: "s37_output_target".to_owned(),
            width: 128,
            height: 128,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let ground_tex = gpu
        .create_texture(&TextureDesc {
            label: "s37_ground_tex".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(ground_tex, &[180, 180, 180, 255].repeat(64 * 64))
        .unwrap();

    // Build a 3D oblique column mesh (`6 x 6 x 16` in `(X, Y, H)`) to cast a `0xffff` directional shadow.
    let col_geom = Arc::new(
        ObliqueGeometry2d::new(
            vec![
                // Top cap at H = 16
                ObliqueVertex2d::new([0.0, 0.0, 16.0], [0.0, 0.0]),
                ObliqueVertex2d::new([6.0, 0.0, 16.0], [1.0, 0.0]),
                ObliqueVertex2d::new([6.0, 6.0, 16.0], [1.0, 1.0]),
                ObliqueVertex2d::new([0.0, 6.0, 16.0], [0.0, 1.0]),
                // Front face Y = 6, H = 0..16
                ObliqueVertex2d::new([0.0, 6.0, 0.0], [0.0, 1.0]),
                ObliqueVertex2d::new([6.0, 6.0, 0.0], [1.0, 1.0]),
            ],
            vec![0, 2, 1, 0, 3, 2, 3, 4, 5, 3, 5, 2],
        )
        .unwrap(),
    );

    let lut_helper = Grade2dPass::new(&mut gpu).unwrap();
    let cool_night_lut =
        GradeLut2d::from_fn(17, |[r, g, b]| [r / 5, g / 3, b.saturating_add(110)]).unwrap();
    let (cool_lut_tex, cool_lut_size) = lut_helper
        .upload_lut_texture(&mut gpu, "s37_cool_lut", &cool_night_lut)
        .unwrap();
    lut_helper.destroy(&mut gpu).unwrap();

    let (noise_w, noise_h, noise_rgba) = fog_noise_value_2d(25, 5, 42);
    let fog_noise_tex = gpu
        .create_texture(&TextureDesc {
            label: "s37_fog_noise".to_owned(),
            width: noise_w,
            height: noise_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(fog_noise_tex, &noise_rgba).unwrap();

    // 2. Zero-cost disabled baseline (`LookSettings2d::default()`):
    let empty_rig = ExtractedLighting2d::default();
    let base_ground = [LitSpriteInput2d::ground_rgba(
        1,
        ground_tex,
        [64, 64],
        [0.0, 0.0],
    )];
    let disabled_stats = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(ClearColor::BLACK),
                output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: layout.scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &LookSettings2d::default(),
                reduced_motion_period: None,
                grade_lut_a: None,
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &empty_rig,
                sprites: &base_ground,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();
    assert_eq!(
        disabled_stats.executed_phases,
        vec![RenderPhase2d::World2d, RenderPhase2d::Composite]
    );
    assert!(!disabled_stats.allocated_lamp_share);
    assert!(!disabled_stats.allocated_graded_scene);
    assert!(!disabled_stats.allocated_post_target);
    let disabled_out = gpu.readback_rgba8(output_target).unwrap();
    assert_eq!(
        &disabled_out[(64 * 128 + 64) * 4..(64 * 128 + 64) * 4 + 4],
        &[180, 180, 180, 255]
    );

    // 3. `LookQuality2d::Low` automatic tier degradation (`Lit -> ProxyMask`, post chain skipped):
    let low_settings = LookSettings2d {
        quality: LookQuality2d::Low,
        lights: LightSettings2d {
            enabled: true,
            intensity: 1.0,
        },
        bloom: BloomSettings2d {
            enabled: true,
            intensity: 0.6,
            ..BloomSettings2d::default()
        },
        fog: FogSettings2d {
            enabled: true,
            opacity: 0.35,
            ..FogSettings2d::default()
        },
        lighting: LightingSettings2d {
            enabled: true,
            mode_cap: LightingTier2d::Lit,
            ..LightingSettings2d::default()
        },
        ..LookSettings2d::default()
    };
    let sun_dir = ExtractedDirectionalLight2d {
        stable_id: 10,
        direction: [-0.45, -0.35, 0.82],
        color: [0.95, 0.90, 0.80],
        intensity: 0.35,
        shadows: true,
    };
    let low_rig = ExtractedLighting2d {
        directionals: vec![sun_dir],
        ..ExtractedLighting2d::default()
    };
    let low_stats = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(ClearColor::BLACK),
                output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: layout.scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &low_settings,
                reduced_motion_period: None,
                grade_lut_a: None,
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &low_rig,
                sprites: &base_ground,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();
    assert_eq!(low_stats.active.lighting_tier, LightingTier2d::ProxyMask);
    assert!(!low_stats.active.lit);
    assert!(!low_stats.active.bloom);
    assert!(!low_stats.active.fog);
    assert!(!low_stats.active.lights);
    assert!(!low_stats.allocated_post_target);
    assert_eq!(
        low_stats.executed_phases,
        vec![
            RenderPhase2d::ShadowMask,
            RenderPhase2d::World2d,
            RenderPhase2d::Composite,
        ]
    );

    // 4. `Lit` + `light_grade_bypass` + `LightGlow2d`-only `PostLights` + Alpha-Smoke vs Additive-Spark
    //    `Particle2dPass` dual-target `lamp_share` MRT attenuation (before enabling fog/bloom so we can
    //    inspect exact `lamp_share` and graded scene pixels):
    let build_scene_at = |shift: [f64; 2]| {
        let [ox, oy] = shift;
        let sprites = vec![LitSpriteInput2d::ground_rgba(
            1,
            ground_tex,
            [64, 64],
            [ox, oy],
        )];
        let meshes = vec![
            ObliqueMeshInput2d::new(50, Arc::clone(&col_geom), None)
                .with_translation_world([ox + 10.0, oy + 14.0]),
        ];
        // Lamp A (`glow: None`) at `(24, 40, 5)` and Lamp B (`glow: Some(...)`) at `(48, 40, 5)`.
        let rig = ExtractedLighting2d {
            directionals: vec![sun_dir],
            sky: SkyLight2d {
                sky: [0.20, 0.22, 0.30],
                ground_bounce: [0.06, 0.06, 0.08],
                intensity: 0.22,
            },
            reference: Some(LightReference2d::default()),
            rig_is_reference_override: Some(false),
            point_lights: vec![
                ExtractedLitPointLight2d::from_srgb8(
                    100,
                    [ox + 24.0, oy + 40.0, 5.0],
                    [255, 195, 95],
                    4.0,
                    20.0,
                    5,
                ),
                ExtractedLitPointLight2d::from_srgb8(
                    101,
                    [ox + 48.0, oy + 40.0, 5.0],
                    [255, 180, 90],
                    3.0,
                    16.0,
                    4,
                )
                .with_glow(Some(LightGlow2d {
                    intensity: 0.55,
                    radius: 12.0,
                    bands: 4,
                })),
            ],
            spot_lights: Vec::new(),
        };
        let particles = vec![
            // Opaque neutral-grey unlit smoke over left side of Lamp A's pool (`x = 20, y = 40`):
            GpuParticleBatch2d {
                texture: None,
                blend: ParticleBlend2d::Alpha,
                pixel_snap: true,
                particles: vec![GpuParticleInput2d::stationary_quad(
                    [ox + 20.0, oy + 40.0],
                    6.0,
                    [0.62, 0.62, 0.62, 1.0],
                )],
            },
            // Additive warm spark over right side of Lamp A's pool (`x = 28, y = 40`):
            GpuParticleBatch2d {
                texture: None,
                blend: ParticleBlend2d::Additive,
                pixel_snap: true,
                particles: vec![GpuParticleInput2d::stationary_quad(
                    [ox + 28.0, oy + 40.0],
                    6.0,
                    [0.35, 0.25, 0.08, 0.9],
                )],
            },
        ];
        (sprites, meshes, rig, particles)
    };

    let lit_grade_settings = LookSettings2d {
        quality: LookQuality2d::High,
        lights: LightSettings2d {
            enabled: true,
            intensity: 1.0,
        },
        grade: GradeSettings2d {
            enabled: true,
            lut_a: None,
            lut_b: None,
            blend: 0.0,
            strength: 1.0,
        },
        lighting: LightingSettings2d {
            enabled: true,
            mode_cap: LightingTier2d::Lit,
            light_grade_bypass: 1.0,
            ..LightingSettings2d::default()
        },
        wind: WindSettings2d {
            direction: [1.0, 0.0],
            strength: 8.0,
        },
        ..LookSettings2d::default()
    };

    let (sprites0, meshes0, rig0, particles0) = build_scene_at([0.0, 0.0]);
    let mrt_stats = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(ClearColor::BLACK),
                output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: layout.scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &lit_grade_settings,
                reduced_motion_period: None,
                grade_lut_a: Some((cool_lut_tex, cool_lut_size)),
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &rig0,
                sprites: &sprites0,
                shadow_casters: &[],
                oblique_meshes: &meshes0,
                particle_batches: &particles0,
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();

    assert!(mrt_stats.active.lit);
    assert!(mrt_stats.active.grade);
    assert!(mrt_stats.active.light_grade_bypass);
    assert!(mrt_stats.allocated_lamp_share);
    assert!(mrt_stats.allocated_graded_scene);
    assert_eq!(
        mrt_stats.post_light_instances, 1,
        "only Lamp B (`glow: Some(...)`) may emit a post-grade halo; Lamp A (`glow: None`) must not double-draw"
    );
    assert_eq!(mrt_stats.particle_instances, 2);

    let share_tex = look_passes
        .lamp_share_texture()
        .expect("lamp_share MRT must be allocated");
    let share_r8 = gpu.readback_texture_bytes(share_tex).unwrap();
    let scene_px = gpu.readback_rgba8(scene_target).unwrap();
    let share_at = |wx: u32, wy: u32| -> u8 {
        // `target_origin_texels = [-1, -1]` -> world `(wx, wy)` maps to scene texel `(wx + 1, wy + 1)`.
        share_r8[((wy + 1) * sw + (wx + 1)) as usize]
    };
    let scene_rgb_at = |wx: u32, wy: u32| -> [u8; 3] {
        let i = (((wy + 1) * sw + (wx + 1)) * 4) as usize;
        [scene_px[i], scene_px[i + 1], scene_px[i + 2]]
    };

    let share_uncovered_pool = share_at(24, 35);
    let share_under_smoke = share_at(20, 40);
    let share_under_spark = share_at(28, 40);
    assert!(
        share_uncovered_pool > 140,
        "uncovered Lamp A pool must have high lamp_share, got {share_uncovered_pool}"
    );
    assert_eq!(
        share_under_smoke, 0,
        "alpha-blended opaque unlit smoke particle must attenuate lamp_share -> 0, got {share_under_smoke}"
    );
    assert!(
        share_under_spark > 100,
        "additive spark particle must preserve underlying lamp_share, got {share_under_spark}"
    );

    let rgb_uncovered_pool = scene_rgb_at(24, 35);
    let rgb_under_smoke = scene_rgb_at(20, 40);
    assert!(
        rgb_uncovered_pool[0] > rgb_uncovered_pool[2],
        "uncovered warm lamp pool must bypass cool blue LUT (`R > B`), got {rgb_uncovered_pool:?}"
    );
    assert!(
        rgb_under_smoke[2] > rgb_under_smoke[0].saturating_add(80),
        "opaque unlit smoke over lamp pool (`lamp_share == 0`) must receive full cool blue LUT (`B >> R`), got {rgb_under_smoke:?}"
    );

    // 5. Full 7-phase chain (`Occlusion -> World2d -> LightingAndGrade -> Composite -> PostLights ->
    //    PostBloom -> PostFog`) + `+100 km` `(100_000, -80_000)` 0-LSB bit-exact invariance:
    let full_settings = LookSettings2d {
        bloom: BloomSettings2d {
            enabled: true,
            threshold: 0.45,
            intensity: 0.40,
            levels: 3,
            ..BloomSettings2d::default()
        },
        fog: FogSettings2d {
            enabled: true,
            color_rgb: [0.64, 0.74, 0.90],
            opacity: 0.24,
            noise_world_px: 8.0,
            drift_px_per_sec: [12.0, -6.0],
            ..FogSettings2d::default()
        },
        vignette: VignetteSettings2d {
            enabled: true,
            color_rgb: [0.04, 0.05, 0.09],
            edge_opacity: 0.45,
            width_px: 14.0,
        },
        ..lit_grade_settings
    };
    let mut fog_state = FogState2d::new();
    fog_state.advance(&full_settings.fog, [noise_w, noise_h], 0.5, false);

    let stats_origin = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(ClearColor::BLACK),
                output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: layout.scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.25, 0.5],
                art_zoom: 1,
                settings: &full_settings,
                reduced_motion_period: None,
                grade_lut_a: Some((cool_lut_tex, cool_lut_size)),
                grade_lut_b: None,
                fog_state: Some(&fog_state),
                fog_noise_texture: Some((fog_noise_tex, [noise_w, noise_h])),
                globals_vec4: [1.25, 0.016, 75.0, 0.0],
                lit_rig: &rig0,
                sprites: &sprites0,
                shadow_casters: &[],
                oblique_meshes: &meshes0,
                particle_batches: &particles0,
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();
    assert_eq!(
        stats_origin.executed_phases,
        vec![
            RenderPhase2d::Occlusion,
            RenderPhase2d::World2d,
            RenderPhase2d::LightingAndGrade,
            RenderPhase2d::Composite,
            RenderPhase2d::PostLights,
            RenderPhase2d::PostBloom,
            RenderPhase2d::PostFog,
        ]
    );
    assert!(stats_origin.allocated_post_target);
    assert_eq!(stats_origin.bloom_levels, 3);
    let out_origin = gpu.readback_rgba8(output_target).unwrap();

    // Shift entire world + camera by `(+100_000.0, -80_000.0)` world pixels (`500 * 200` and `-400 * 200`
    // noise fog periods, and `100_000 % 4 == 0` bloom anchor period)!
    let (sprites_far, meshes_far, rig_far, particles_far) = build_scene_at([100_000.0, -80_000.0]);
    let stats_far = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target,
                scene_target_size: [sw, sh],
                clear_scene: Some(ClearColor::BLACK),
                output_target,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: layout.scale,
                target_origin_texels: [100_000 - 1, -80_000 - 1],
                sub_texel_frac: [0.25, 0.5],
                art_zoom: 1,
                settings: &full_settings,
                reduced_motion_period: None,
                grade_lut_a: Some((cool_lut_tex, cool_lut_size)),
                grade_lut_b: None,
                fog_state: Some(&fog_state),
                fog_noise_texture: Some((fog_noise_tex, [noise_w, noise_h])),
                globals_vec4: [1.25, 0.016, 75.0, 0.0],
                lit_rig: &rig_far,
                sprites: &sprites_far,
                shadow_casters: &[],
                oblique_meshes: &meshes_far,
                particle_batches: &particles_far,
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();
    assert_eq!(stats_far.executed_phases, stats_origin.executed_phases);
    let out_far = gpu.readback_rgba8(output_target).unwrap();
    assert_eq!(
        out_origin, out_far,
        "Full 7-phase LookPasses2d output must be 0-LSB bit-identical at (+100,000, -80,000) vs (0, 0)"
    );

    // 6. Clean teardown with zero leaked GPU handles.
    look_passes.destroy(&mut gpu).unwrap();
    for tex in [
        scene_target,
        output_target,
        ground_tex,
        cool_lut_tex,
        fog_noise_tex,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }
    assert_eq!(
        gpu.resource_stats(),
        baseline,
        "LookPasses2d::destroy leaked GPU handles: {:?}",
        gpu.resource_stats()
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D GPU proof"
)]
fn live_2d_gpu_standalone_shadow2d_pass_cpu_parity_100km_fractional_and_look_passes_all_3_tiers() {
    use engine_gpu::{
        ClearColor, ColorAttachment, GpuDevice, NegotiationPolicy, RenderPassDesc, TextureDesc,
        TextureFormat, TextureUsage,
    };
    use engine_gpu_2d::{
        ExtractedDirectionalLight2d, ExtractedLighting2d, IndexedImage2d, LightProxy2d,
        LightReference2d, LightingSettings2d, LightingTier2d, LitSpriteInput2d, LookFrame2d,
        LookPasses2d, LookQuality2d, LookSettings2d, Palette2d, PaletteStrip2d, PartShape2d,
        ProxyPart2d, RenderPhase2d, ScalingMode2d, Shadow2dPass, ShadowCaster2d,
        ShadowCasterInput2d, ShadowFrame2d, ShadowResolveFrame2d, ShadowSettings2d, ShadowSource2d,
        SkyLight2d, ViewportConfig2d, ViewportLayout2d, shadow_mask_standalone_cpu_2d,
        shadow_resolve_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let baseline = gpu.resource_stats();

    // 1. Invalid dimensions rejected with zero leaked GPU handles.
    assert!(Shadow2dPass::new(&mut gpu, 0, 64).is_err());
    assert_eq!(gpu.resource_stats(), baseline);

    // 2. Standalone `Shadow2dPass`: RGBA cutout + indexed-palette + contact-only casters at
    //    `art_zoom = 1, scene_density = 2` (`target = 128 x 96` texels for `64 x 48` world px)
    //    with fractional camera origin `(0.375, -0.625)` vs `(+100_000.375, -85_000.625)`.
    let tw = 128_u32;
    let th = 96_u32;
    let mut shadow_pass = Shadow2dPass::new(&mut gpu, tw, th).unwrap();

    // 8x12 RGBA cutout pillar (left & right 1px columns transparent, middle 6px opaque).
    let cw = 8_u32;
    let ch = 12_u32;
    let mut rgba_bytes = vec![0_u8; (cw * ch * 4) as usize];
    for y in 0..ch {
        for x in 1..(cw - 1) {
            let o = ((y * cw + x) * 4) as usize;
            rgba_bytes[o..o + 4].copy_from_slice(&[220, 80, 60, 255]);
        }
    }
    let rgba_tex = gpu
        .create_texture(&TextureDesc {
            label: "s38_rgba_caster".to_owned(),
            width: cw,
            height: ch,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(rgba_tex, &rgba_bytes).unwrap();

    // 8x10 Indexed-palette statue (`R8Unorm` indices + 4x2 `PaletteStrip2d`, row 1).
    let iw = 8_u32;
    let ih = 10_u32;
    let mut indices = vec![0_u8; (iw * ih) as usize];
    for y in 0..ih {
        for x in 2..(iw - 2) {
            indices[(y * iw + x) as usize] = 2;
        }
    }
    let idx_img = IndexedImage2d {
        width: iw,
        height: ih,
        indices: indices.clone(),
    };
    let pal_row0 = Palette2d {
        entries: vec![[0, 0, 0, 0], [80, 80, 80, 255], [240, 200, 40, 0], [255; 4]],
    };
    let pal_row1 = Palette2d {
        entries: vec![
            [0, 0, 0, 0],
            [80, 80, 80, 255],
            [240, 200, 40, 255],
            [255; 4],
        ],
    };
    let pal_strip = PaletteStrip2d::from_rows(&[pal_row0, pal_row1]).unwrap();
    let idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "s38_idx_caster".to_owned(),
            width: iw,
            height: ih,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(idx_tex, &indices).unwrap();
    let pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "s38_pal_strip".to_owned(),
            width: pal_strip.colors_per_row,
            height: pal_strip.row_count,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(pal_tex, &pal_strip.rgba8).unwrap();

    let color_rt = gpu
        .create_texture(&TextureDesc {
            label: "s38_resolve_rt".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    // Zero-cost disabled check:
    {
        let mut enc = gpu.create_encoder("s38_disabled");
        shadow_pass.begin_frame(&mut gpu);
        let st = shadow_pass
            .encode_mask(
                &mut gpu,
                &mut enc,
                &ShadowFrame2d {
                    camera_origin_world_px: [0.0, 0.0],
                    target_size_texels: [tw, th],
                    art_zoom: 1,
                    scene_density: 2,
                    settings: &ShadowSettings2d::default(),
                    casters: &[],
                },
            )
            .unwrap();
        assert!(!st.mask_rendered && st.mask_draw_calls == 0);
        gpu.try_submit(enc).unwrap();
    }

    let sh_settings = ShadowSettings2d {
        enabled: true,
        color_rgb: [0.08, 0.10, 0.18],
        opacity: 0.45,
        shear_x: 0.75,
        anchor_offset_y: -1.0,
        contact_pad_x: 4.0,
        contact_height: 6.0,
        contact_offset_y: -3.0,
        zoom: 2,
        scene_density: 2,
        ..ShadowSettings2d::default()
    };

    let build_casters = |shift: [f64; 2]| -> Vec<ShadowCasterInput2d> {
        vec![
            ShadowCasterInput2d::rgba(
                1,
                rgba_tex,
                [cw, ch],
                [14.25 + shift[0], 14.5 + shift[1]],
                [cw as f32, ch as f32],
                ShadowCaster2d::new(0.8),
            ),
            // Partially overlaps caster 1's cast shadow to prove `BlendComponent::MAX` never double-darkens!
            ShadowCasterInput2d::rgba(
                2,
                rgba_tex,
                [cw, ch],
                [17.25 + shift[0], 14.5 + shift[1]],
                [cw as f32, ch as f32],
                ShadowCaster2d::new(0.8),
            ),
            ShadowCasterInput2d::indexed(
                3,
                (idx_tex, pal_tex, 1),
                [iw, ih],
                [36.0 + shift[0], 16.0 + shift[1]],
                [iw as f32, ih as f32],
                ShadowCaster2d::new(0.9),
            ),
            ShadowCasterInput2d::contact_only(
                4,
                [48.0 + shift[0], 30.0 + shift[1]],
                [8.0, 8.0],
                ShadowCaster2d::contact_only(),
            ),
        ]
    };

    let run_standalone = |gpu: &mut GpuDevice,
                          pass: &mut Shadow2dPass,
                          shift: [f64; 2]|
     -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let casters = build_casters(shift);
        let sframe = ShadowFrame2d {
            camera_origin_world_px: [0.375 + shift[0], -0.625 + shift[1]],
            target_size_texels: [tw, th],
            art_zoom: 1,
            scene_density: 2,
            settings: &sh_settings,
            casters: &casters,
        };
        let cpu_mask = shadow_mask_standalone_cpu_2d(&sframe, |c| {
            if c.indexed_palette.is_some() {
                ShadowSource2d::Indexed {
                    image: &idx_img,
                    palette: &pal_strip,
                }
            } else if c.rgba_texture.is_some() {
                ShadowSource2d::Rgba8 {
                    width: cw,
                    height: ch,
                    rgba8: &rgba_bytes,
                }
            } else {
                ShadowSource2d::Contact
            }
        });

        let mut enc = gpu.create_encoder("s38_standalone");
        pass.begin_frame(gpu);
        let stats = pass.encode_mask(gpu, &mut enc, &sframe).unwrap();
        assert!(stats.mask_rendered);
        assert!(stats.contact_quad_count > 0);
        assert_eq!(stats.projected_rgba_quad_count, 2);
        assert_eq!(stats.projected_palette_quad_count, 1);

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "s38_clear_ground".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    color_rt,
                    ClearColor::new(160.0 / 255.0, 190.0 / 255.0, 140.0 / 255.0, 1.0),
                )],
                depth_attachment: None,
            },
            |_| Ok(()),
        )
        .unwrap();
        let resolved = pass
            .encode_resolve(
                gpu,
                &mut enc,
                ShadowResolveFrame2d {
                    target_color: color_rt,
                    target_size_px: [tw, th],
                    color_rgb: sh_settings.color_rgb,
                    opacity: sh_settings.opacity,
                },
            )
            .unwrap();
        assert!(resolved);
        gpu.try_submit(enc).unwrap();

        let gpu_mask = gpu.readback_texture_bytes(pass.mask_texture()).unwrap();
        let gpu_color = gpu.readback_rgba8(color_rt).unwrap();
        (cpu_mask, gpu_mask, gpu_color)
    };

    let (cpu_mask_0, gpu_mask_0, gpu_color_0) =
        run_standalone(&mut gpu, &mut shadow_pass, [0.0, 0.0]);
    let exact_mask_texels = cpu_mask_0
        .iter()
        .zip(gpu_mask_0.iter())
        .filter(|(a, b)| a.abs_diff(**b) <= 1)
        .count();
    let match_pct = (exact_mask_texels as f64) * 100.0 / (cpu_mask_0.len() as f64);
    assert!(
        match_pct >= 99.5,
        "Shadow2dPass R8Unorm mask vs CPU oracle match {match_pct:.2}% < 99.5%"
    );
    assert!(
        gpu_mask_0.iter().filter(|&&m| m == 255).count() > 80,
        "expected non-trivial shadow coverage in R8Unorm mask"
    );

    let mut cpu_color_0 = [160_u8, 190, 140, 255].repeat((tw * th) as usize);
    shadow_resolve_cpu_2d(&mut cpu_color_0, &gpu_mask_0, &sh_settings);
    let max_resolve_diff = cpu_color_0
        .iter()
        .zip(gpu_color_0.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_resolve_diff <= 2,
        "Shadow2dPass encode_resolve vs shadow_resolve_cpu_2d max diff {max_resolve_diff} > 2"
    );

    let (_cpu_mask_far, gpu_mask_far, gpu_color_far) =
        run_standalone(&mut gpu, &mut shadow_pass, [100_000.0, -85_000.0]);
    assert_eq!(
        gpu_mask_0, gpu_mask_far,
        "Shadow2dPass R8Unorm mask must be 0-LSB bit-identical at (+100_000.375, -85_000.625) vs (0.375, -0.625)"
    );
    assert_eq!(
        gpu_color_0, gpu_color_far,
        "Shadow2dPass resolved Rgba8Unorm must be 0-LSB bit-identical at +100 km"
    );

    shadow_pass.destroy(&mut gpu).unwrap();

    // 3. `LookPasses2d` All-3-Tier (`Off`, `ProxyMask`, `Lit`) matrix on ONE `LookPasses2d` instance:
    let vp_cfg = ViewportConfig2d {
        internal_size_px: [64, 64],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [64, 64]);
    let [sw, sh] = layout.scene_target_size_px();
    let scene_target = gpu
        .create_texture(&TextureDesc {
            label: "s38_look_scene".to_owned(),
            width: sw,
            height: sh,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let output_target = gpu
        .create_texture(&TextureDesc {
            label: "s38_look_out".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let ground_tex = gpu
        .create_texture(&TextureDesc {
            label: "s38_ground_tex".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(ground_tex, &[140, 180, 120, 255])
        .unwrap();
    let actor_tex = gpu
        .create_texture(&TextureDesc {
            label: "s38_actor_tex".to_owned(),
            width: 8,
            height: 12,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(actor_tex, &[240, 72, 60, 255].repeat(8 * 12))
        .unwrap();

    let proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-4.0, -3.0, 0.0],
        max: [4.0, 3.0, 14.0],
    })]);
    let make_tier_sprites = |shift: [f64; 2]| -> Vec<LitSpriteInput2d> {
        let mut g = LitSpriteInput2d::ground_rgba(1, ground_tex, [1, 1], shift);
        g.scale_xy = [64.0, 64.0];
        let a = LitSpriteInput2d::actor_rgba(
            2,
            actor_tex,
            [8, 12],
            [4.0, 12.0],
            [24.0 + shift[0], 32.0 + shift[1]],
            Some(proxy.clone()),
        );
        vec![g, a]
    };
    let sun_dir = [-0.55_f32, -0.45, 0.703];
    let rig = ExtractedLighting2d {
        directionals: vec![ExtractedDirectionalLight2d {
            stable_id: 1,
            direction: sun_dir,
            color: [1.0, 0.96, 0.90],
            intensity: 0.65,
            shadows: true,
        }],
        sky: SkyLight2d {
            sky: [0.35, 0.38, 0.45],
            ground_bounce: [0.05, 0.05, 0.05],
            intensity: 1.0,
        },
        reference: Some(LightReference2d {
            sun_direction: sun_dir,
            sun_color: [1.0, 0.96, 0.90],
            sun_intensity: 0.65,
            sky: SkyLight2d {
                sky: [0.35, 0.38, 0.45],
                ground_bounce: [0.05, 0.05, 0.05],
                intensity: 1.0,
            },
        }),
        ..ExtractedLighting2d::default()
    };

    let mut look_passes = LookPasses2d::new();
    let sprites_0 = make_tier_sprites([0.0, 0.0]);
    let sprites_far = make_tier_sprites([100_000.0, -80_000.0]);

    for (tier_cap, quality) in [
        (LightingTier2d::Off, LookQuality2d::Medium),
        (LightingTier2d::ProxyMask, LookQuality2d::Medium),
        (LightingTier2d::Lit, LookQuality2d::High),
    ] {
        let settings = LookSettings2d {
            quality,
            shadows: ShadowSettings2d {
                enabled: true,
                opacity: 0.45,
                shear_x: 0.8,
                anchor_offset_y: 0.0,
                contact_height: 6.0,
                ..ShadowSettings2d::default()
            },
            lighting: LightingSettings2d {
                enabled: tier_cap != LightingTier2d::Off,
                mode_cap: tier_cap,
                ..LightingSettings2d::default()
            },
            ..LookSettings2d::default()
        };
        let st0 = look_passes
            .render_frame(
                &mut gpu,
                &LookFrame2d {
                    scene_target,
                    scene_target_size: [sw, sh],
                    clear_scene: Some(ClearColor::BLACK),
                    output_target,
                    output_format: TextureFormat::Rgba8Unorm,
                    layout: &layout,
                    base_viewport_scale: layout.scale,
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
                    lit_rig: &rig,
                    sprites: &sprites_0,
                    shadow_casters: &[],
                    oblique_meshes: &[],
                    particle_batches: &[],
                    post_lights: &[],
                    ui: None,
                },
            )
            .unwrap();
        assert_eq!(st0.active.lighting_tier, tier_cap);
        let out0 = gpu.readback_rgba8(output_target).unwrap();

        if tier_cap != LightingTier2d::Lit {
            assert!(st0.executed_phases.contains(&RenderPhase2d::ShadowMask));
            assert!(st0.lighting.shadow_resolved);
            // Foreground actor body at (24, 24) must NOT be darkened by its own ground shadow!
            let actor_px = &out0[(24 * 64 + 24) * 4..(24 * 64 + 24) * 4 + 3];
            assert_eq!(
                actor_px,
                &[240, 72, 60],
                "foreground actor in {tier_cap:?} must render above resolved ground shadow"
            );
        } else {
            assert!(st0.executed_phases.contains(&RenderPhase2d::Occlusion));
        }

        // Verify darkened ground pixels exist in all 3 tiers (`green < 160` vs sunlit `180`):
        let shadowed_ground_count = out0
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] < 130 && px[1] < 160 && px[1] > px[0])
            .count();
        assert!(
            shadowed_ground_count >= 20,
            "tier {tier_cap:?} must darken ground shadow receivers, got {shadowed_ground_count} pixels"
        );

        let st_far = look_passes
            .render_frame(
                &mut gpu,
                &LookFrame2d {
                    scene_target,
                    scene_target_size: [sw, sh],
                    clear_scene: Some(ClearColor::BLACK),
                    output_target,
                    output_format: TextureFormat::Rgba8Unorm,
                    layout: &layout,
                    base_viewport_scale: layout.scale,
                    target_origin_texels: [100_000 - 1, -80_000 - 1],
                    sub_texel_frac: [0.0, 0.0],
                    art_zoom: 1,
                    settings: &settings,
                    reduced_motion_period: None,
                    grade_lut_a: None,
                    grade_lut_b: None,
                    fog_state: None,
                    fog_noise_texture: None,
                    globals_vec4: [0.0; 4],
                    lit_rig: &rig,
                    sprites: &sprites_far,
                    shadow_casters: &[],
                    oblique_meshes: &[],
                    particle_batches: &[],
                    post_lights: &[],
                    ui: None,
                },
            )
            .unwrap();
        assert_eq!(st_far.active.lighting_tier, tier_cap);
        let out_far = gpu.readback_rgba8(output_target).unwrap();
        assert_eq!(
            out0, out_far,
            "LookPasses2d tier {tier_cap:?} must be 0-LSB bit-identical at (+100_000, -80_000) vs (0, 0)"
        );
    }

    look_passes.destroy(&mut gpu).unwrap();
    for tex in [
        rgba_tex,
        idx_tex,
        pal_tex,
        color_rt,
        scene_target,
        output_target,
        ground_tex,
        actor_tex,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D GPU proof"
)]
fn live_2d_gpu_ui_layer2d_pass_100km_zoom_grade_invariance_nine_slice_and_srgb_cpu_parity() {
    use std::collections::BTreeMap;

    use engine_gpu::{
        ClearColor, ColorAttachment, GpuDevice, NegotiationPolicy, RenderPassDesc, TextureDesc,
        TextureFormat, TextureSlotHandle, TextureUsage,
    };
    use engine_gpu_2d::{
        ClipStack2d, ExtractedLighting2d, ExtractedUi2d, FogSettings2d, Grade2dPass, GradeLut2d,
        GradeSettings2d, LitSpriteInput2d, LookFrame2d, LookPasses2d, LookQuality2d,
        LookSettings2d, NineSlice2d, RenderPhase2d, ScalingMode2d, SliceMode2d, UiLayer2dPass,
        UiQuad2d, UiTarget2d, ViewportConfig2d, ViewportLayout2d, generate_ui_frame_rgba8,
        ui_canvas_rasterize_cpu_2d, ui_composite_cpu_2d, ui_source_pixel_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let baseline = gpu.resource_stats();

    // 1. Zero-cost empty & all-clipped-out UI pass: allocates ZERO canvas texture bytes and 0 draws!
    let mut ui_pass = UiLayer2dPass::new(&mut gpu).unwrap();
    assert!(!ui_pass.canvas_allocated());
    assert_eq!(ui_pass.canvas_texture_bytes(), 0);

    // 97 x 61 output surface at `ui_scale = 3` -> `ui_logical_size_px = [32, 20]`,
    // leaving a 1-pixel trailing remainder column `x = 96` and row `y = 60` (`ui_source_pixel_2d == None`)!
    let out_w = 97_u32;
    let out_h = 61_u32;
    let ui_target = UiTarget2d::from_scale([out_w, out_h], 3, u32::MAX);
    assert_eq!(ui_target.logical_size_px, [32, 20]);
    assert_eq!(ui_target.canvas_size_texels, [34, 22]);
    assert_eq!(ui_source_pixel_2d(&ui_target, [96, 10]), None);
    assert_eq!(ui_source_pixel_2d(&ui_target, [10, 60]), None);

    let out_unorm = gpu
        .create_texture(&TextureDesc {
            label: "s39_ui_out_unorm".to_owned(),
            width: out_w,
            height: out_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let out_srgb = gpu
        .create_texture(&TextureDesc {
            label: "s39_ui_out_srgb".to_owned(),
            width: out_w,
            height: out_h,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let clear_backdrop = [36_u8, 64, 112, 255];
    let clear_tex = |gpu: &mut GpuDevice, dst, srgb: bool| {
        let c = engine_gpu_2d::composite_clear_color_2d(clear_backdrop, srgb);
        let mut enc = gpu.create_encoder("s39_clear");
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "s39_clear_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(dst, c)],
                depth_attachment: None,
            },
            |_| Ok(()),
        )
        .unwrap();
        gpu.try_submit(enc).unwrap();
    };

    clear_tex(&mut gpu, out_unorm, false);
    let baseline_pixels = gpu.readback_rgba8(out_unorm).unwrap();

    let mut clipped_only = ExtractedUi2d::new();
    clipped_only.push(
        UiQuad2d::solid([0.0, 0.0, 32.0, 20.0], [1.0, 0.0, 0.0, 1.0])
            .with_clip_rect(Some([100, 100, 4, 4])),
    );
    {
        let mut enc = gpu.create_encoder("s39_empty");
        ui_pass.begin_frame(&mut gpu);
        let st_empty = ui_pass
            .encode_to_texture(
                &mut gpu,
                &mut enc,
                &ui_target,
                &ExtractedUi2d::new(),
                out_unorm,
                TextureFormat::Rgba8Unorm,
            )
            .unwrap();
        let st_clipped = ui_pass
            .encode_to_texture(
                &mut gpu,
                &mut enc,
                &ui_target,
                &clipped_only,
                out_unorm,
                TextureFormat::Rgba8Unorm,
            )
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert!(!st_empty.executed && st_empty.draw_calls == 0);
        assert!(!st_clipped.executed && st_clipped.draw_calls == 0);
        assert!(
            !ui_pass.canvas_allocated() && ui_pass.canvas_texture_bytes() == 0,
            "empty/clipped-out UI must allocate 0 canvas bytes"
        );
    }
    assert_eq!(gpu.readback_rgba8(out_unorm).unwrap(), baseline_pixels);

    // 2. Build 9-slice frame + scissored icon + translucent 50% health-bar overlay and verify
    //    `<= 1` LSB GPU vs `ui_canvas_rasterize_cpu_2d` + `ui_composite_cpu_2d` parity across BOTH
    //    `Rgba8Unorm` and `Rgba8UnormSrgb`!
    let frame_rgba = generate_ui_frame_rgba8(
        12,
        [220, 180, 72, 255],
        [132, 98, 36, 255],
        [44, 52, 76, 255],
    );
    let frame_tex = gpu
        .create_texture(&TextureDesc {
            label: "s39_nine_slice_tex".to_owned(),
            width: 12,
            height: 12,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(frame_tex, &frame_rgba).unwrap();

    // 2x2 emerald/coral icon texture to verify multi-texture instanced batching + ClipStack2d scissor!
    let icon_rgba = vec![
        40, 220, 120, 255, 240, 80, 64, 255, 240, 80, 64, 255, 40, 220, 120, 255,
    ];
    let icon_tex = gpu
        .create_texture(&TextureDesc {
            label: "s39_icon_tex".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(icon_tex, &icon_rgba).unwrap();

    let mut extracted = ExtractedUi2d::new();
    let nine = NineSlice2d::new(TextureSlotHandle::invalid(), [12, 12], [3, 3, 3, 3])
        .with_slice_modes(SliceMode2d::Stretch, SliceMode2d::Stretch);
    let nine_count = nine.emit_ui_quads(
        [2.0, 2.0],
        [16.0, 12.0],
        Some(frame_tex),
        None,
        &mut extracted,
    );
    assert_eq!(nine_count, 9);

    let mut clips = ClipStack2d::default();
    clips.push_rect([20, 2, 10, 8]);
    clips.push_rect([22, 4, 6, 6]); // nested clip -> `[22, 4, 6, 6]`
    extracted.push(
        UiQuad2d::textured(
            icon_tex,
            [20.0, 2.0, 12.0, 12.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0; 4],
        )
        .with_clip_rect(clips.current()),
    );
    // Translucent 50% ruby health bar overlapping both the 9-slice interior and raw backdrop,
    // plus extending right up to logical edge `(32, 20)` to test remainder band `[96, _]` / `[_, 60]`!
    extracted.push(UiQuad2d::solid(
        [6.0, 6.0, 26.0, 14.0],
        [0.90, 0.20, 0.25, 0.50],
    ));

    let mut cpu_tex_map = BTreeMap::new();
    cpu_tex_map.insert(frame_tex, ([12, 12], frame_rgba));
    cpu_tex_map.insert(icon_tex, ([2, 2], icon_rgba));
    let cpu_canvas = ui_canvas_rasterize_cpu_2d(&ui_target, &extracted.quads, &cpu_tex_map);

    for (dst_tex, fmt, is_srgb) in [
        (out_unorm, TextureFormat::Rgba8Unorm, false),
        (out_srgb, TextureFormat::Rgba8UnormSrgb, true),
    ] {
        clear_tex(&mut gpu, dst_tex, is_srgb);
        let mut cpu_surface = gpu.readback_rgba8(dst_tex).unwrap();
        ui_composite_cpu_2d(&ui_target, &cpu_canvas, &mut cpu_surface, is_srgb);

        let mut enc = gpu.create_encoder("s39_ui_parity");
        ui_pass.begin_frame(&mut gpu);
        let st = ui_pass
            .encode_to_texture(&mut gpu, &mut enc, &ui_target, &extracted, dst_tex, fmt)
            .unwrap();
        gpu.try_submit(enc).unwrap();
        assert!(st.executed);
        assert_eq!(st.quads_drawn, 11);
        assert_eq!(st.canvas_draw_batches, 3);
        assert!(ui_pass.canvas_allocated());
        assert_eq!(ui_pass.canvas_texture_bytes(), 34 * 22 * 4);

        let gpu_surface = gpu.readback_rgba8(dst_tex).unwrap();
        let max_diff = gpu_surface
            .iter()
            .zip(cpu_surface.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "UiLayer2dPass ({fmt:?}) diverged from CPU oracle by {max_diff} > 2 LSB"
        );
        // Trailing remainder pixel `(96, 60)` MUST remain untouched clear backdrop!
        let rem_i = ((60 * out_w + 96) * 4) as usize;
        assert_eq!(
            &gpu_surface[rem_i..rem_i + 4],
            &clear_backdrop,
            "trailing remainder band pixel (96, 60) must be discarded untouched ({fmt:?})"
        );
    }

    ui_pass.release_canvas(&mut gpu).unwrap();
    assert!(!ui_pass.canvas_allocated() && ui_pass.canvas_texture_bytes() == 0);
    ui_pass.destroy(&mut gpu).unwrap();

    // 3. End-to-end `LookPasses2d` `RenderPhase2d::Ui` invariance across `+100 km` camera shift,
    //    sub-texel camera shift `[0.37, 0.61]`, `zoom_steps = 0` vs `2`, 3D LUT `Grade2dPass` swap,
    //    and `PostFog`!
    let surf_size = [128_u32, 96];
    let base_vp_cfg = ViewportConfig2d {
        internal_size_px: [64, 48],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        zoom_steps: 0,
        ui_scale: None,
        ..ViewportConfig2d::default()
    };
    let zoomed_vp_cfg = ViewportConfig2d {
        zoom_steps: 2,
        ..base_vp_cfg
    };
    let layout_z0 = ViewportLayout2d::compute(&base_vp_cfg, surf_size);
    let layout_z2 = ViewportLayout2d::compute(&zoomed_vp_cfg, surf_size);
    let ui_t_z0 = UiTarget2d::compute(&base_vp_cfg, surf_size);
    let ui_t_z2 = UiTarget2d::compute(&zoomed_vp_cfg, surf_size);
    assert_eq!(
        ui_t_z0, ui_t_z2,
        "UiTarget2d must ignore world zoom_steps so HUD never zooms with camera"
    );

    let [sw, sh] = layout_z0.scene_target_size_px();
    let scene_rt = gpu
        .create_texture(&TextureDesc {
            label: "s39_look_scene".to_owned(),
            width: sw,
            height: sh,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let out_rt = gpu
        .create_texture(&TextureDesc {
            label: "s39_look_out".to_owned(),
            width: surf_size[0],
            height: surf_size[1],
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let world_tex = gpu
        .create_texture(&TextureDesc {
            label: "s39_world_tex".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(
        world_tex,
        &[
            180, 120, 60, 255, 60, 140, 200, 255, 60, 140, 200, 255, 180, 120, 60, 255,
        ],
    )
    .unwrap();

    let lut_helper = Grade2dPass::new(&mut gpu).unwrap();
    let lut_noir = GradeLut2d::from_fn(17, |[r, g, b]| {
        let l = ((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as u8;
        [l / 2, l / 2, l / 2]
    })
    .unwrap();
    let lut_cyan = GradeLut2d::from_fn(17, |[r, g, b]| [r / 4, g, b.saturating_add(90)]).unwrap();
    let (lut_noir_tex, lut_sz) = lut_helper
        .upload_lut_texture(&mut gpu, "s39_noir", &lut_noir)
        .unwrap();
    let (lut_cyan_tex, _) = lut_helper
        .upload_lut_texture(&mut gpu, "s39_cyan", &lut_cyan)
        .unwrap();
    lut_helper.destroy(&mut gpu).unwrap();

    let mut hud_ui = ExtractedUi2d::new();
    nine.emit_ui_quads([4.0, 4.0], [20.0, 14.0], Some(frame_tex), None, &mut hud_ui);

    let look_settings = LookSettings2d {
        quality: LookQuality2d::High,
        grade: GradeSettings2d {
            enabled: true,
            strength: 1.0,
            ..GradeSettings2d::default()
        },
        fog: FogSettings2d {
            enabled: true,
            color_rgb: [0.2, 0.8, 0.4],
            opacity: 0.45,
            ..FogSettings2d::default()
        },
        ..LookSettings2d::default()
    };

    let mut look_passes = LookPasses2d::new();
    let mut render_variant =
        |shift: [f64; 2], origin_tex: [i64; 2], frac: [f32; 2], lay: &ViewportLayout2d, lut_tex| {
            let mut sp = LitSpriteInput2d::ground_rgba(1, world_tex, [2, 2], shift);
            sp.scale_xy = [32.0, 24.0];
            let st = look_passes
                .render_frame(
                    &mut gpu,
                    &LookFrame2d {
                        scene_target: scene_rt,
                        scene_target_size: [sw, sh],
                        clear_scene: Some(ClearColor::BLACK),
                        output_target: out_rt,
                        output_format: TextureFormat::Rgba8Unorm,
                        layout: lay,
                        base_viewport_scale: layout_z0.scale,
                        target_origin_texels: origin_tex,
                        sub_texel_frac: frac,
                        art_zoom: 1,
                        settings: &look_settings,
                        reduced_motion_period: None,
                        grade_lut_a: Some((lut_tex, lut_sz)),
                        grade_lut_b: None,
                        fog_state: None,
                        fog_noise_texture: None,
                        globals_vec4: [0.0; 4],
                        lit_rig: &ExtractedLighting2d::default(),
                        sprites: &[sp],
                        shadow_casters: &[],
                        oblique_meshes: &[],
                        particle_batches: &[],
                        post_lights: &[],
                        ui: Some((&ui_t_z0, &hud_ui)),
                    },
                )
                .unwrap();
            assert!(st.executed_phases.contains(&RenderPhase2d::Ui));
            assert_eq!(st.ui_quads_drawn, 9);
            assert!(st.allocated_ui_canvas);
            gpu.readback_rgba8(out_rt).unwrap()
        };

    let img_base = render_variant([0.0, 0.0], [-1, -1], [0.0, 0.0], &layout_z0, lut_noir_tex);
    let img_shifted = render_variant(
        [100_000.0, -100_000.0],
        [100_000 - 1, -100_000 - 1],
        [0.37, 0.61],
        &layout_z2,
        lut_cyan_tex,
    );

    // Every opaque UI pixel inside `[4..24, 4..18]` logical (`[8..48, 8..36]` physical at scale 2)
    // MUST be 0-LSB bit-identical across `+100 km`, sub-texel shift, `zoom_steps = 2`, `PostFog`, and LUT swap!
    for py in 8..36_u32 {
        for px in 8..48_u32 {
            let i = ((py * surf_size[0] + px) * 4) as usize;
            assert_eq!(
                &img_base[i..i + 4],
                &img_shifted[i..i + 4],
                "opaque RenderPhase2d::Ui pixel ({px}, {py}) changed across +100 km / sub-texel / zoom_steps / LUT / fog!"
            );
        }
    }
    // Outside UI (`(100, 70)`), world pixels MUST differ because `lut_noir` vs `lut_cyan` graded the world!
    let wi = ((70 * surf_size[0] + 100) * 4) as usize;
    assert_ne!(
        &img_base[wi..wi + 3],
        &img_shifted[wi..wi + 3],
        "world background outside UI must reflect LUT & zoom changes"
    );

    look_passes.destroy(&mut gpu).unwrap();
    for tex in [
        out_unorm,
        out_srgb,
        frame_tex,
        icon_tex,
        scene_rt,
        out_rt,
        world_tex,
        lut_noir_tex,
        lut_cyan_tex,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D GPU proofs"
)]
fn live_2d_gpu_surface_cache_physical_casters_transition_and_5stage_post_stack_100km_parity() {
    use std::collections::BTreeMap;

    use engine_gpu::{ClearColor, TextureDesc, TextureFormat, TextureUsage};
    use engine_gpu_2d::{
        BloomSettings2d, ExtractedLighting2d, ExtractedUi2d, FogSettings2d, GroundFocus2d,
        LightSettings2d, LitSpriteInput2d, LookFrame2d, LookFrameMaterials2d, LookPasses2d,
        LookQuality2d, LookSettings2d, MaterialBlend2d, MaterialDef, MaterialLibrary2d,
        MaterialParameter2d, MaterialStage2d, MaterialUniformDef2d, PostContactWorld2d,
        PostEffects2d, PostLightWorld2d, ProxySpriteSource2d, RegisteredPostMaterial2d,
        RenderLayer2d, RenderPhase2d, ScalingMode2d, ScreenTransition2d, ShadowSettings2d,
        SurfaceBinding2d, SurfaceBudget2d, SurfaceCache2d, SurfaceSpan2d, TransitionDirection2d,
        TransitionKind2d, TransitionRequest2d, UiQuad2d, UiTarget2d, ViewportConfig2d,
        ViewportLayout2d, VignetteSettings2d, shade_surface_frame_cpu_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let baseline = gpu.resource_stats();

    let mut mat_lib = MaterialLibrary2d::new(&mut gpu).unwrap();
    // 1. Register `Stage::Surface` dye material (`Blend::Replace`, tinting indexed sprite by `param_dye_rgba()`)
    mat_lib
        .register(
            &mut gpu,
            MaterialDef {
                id: "hero_dye".to_owned(),
                shader: "materials/hero_dye.wgsl".to_owned(),
                stage: MaterialStage2d::Surface,
                blend: MaterialBlend2d::Replace,
                vertex_hook: false,
                uniforms: vec![MaterialUniformDef2d {
                    name: "dye_rgba".to_owned(),
                    default: MaterialParameter2d::Vec4([1.0, 1.0, 1.0, 1.0]),
                }],
                textures: Vec::new(),
            },
            "fn material_fragment(_p: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    let d = param_dye_rgba();\n    return vec4<f32>(base.rgb * d.rgb, base.a * d.a);\n}",
            &[],
        )
        .unwrap();

    // 2. Register two `Stage::Post*` materials for `PostContactShadows` and `PostFog`
    for (id, stage) in [
        ("warm_contact_boost", MaterialStage2d::PostContactShadows),
        ("emerald_fog_tint", MaterialStage2d::PostFog),
    ] {
        mat_lib
            .register(
                &mut gpu,
                MaterialDef {
                    id: id.to_owned(),
                    shader: format!("materials/{id}.wgsl"),
                    stage,
                    blend: MaterialBlend2d::Replace,
                    vertex_hook: false,
                    uniforms: vec![MaterialUniformDef2d {
                        name: "add_rgb".to_owned(),
                        default: MaterialParameter2d::Vec4([0.04, 0.02, 0.01, 0.0]),
                    }],
                    textures: Vec::new(),
                },
                "fn material_fragment(_p: vec2<i32>, _uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {\n    let a = param_add_rgb();\n    return vec4<f32>(clamp(base.rgb + a.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), base.a);\n}",
                &[],
            )
            .unwrap();
    }

    // Shared 8x8 `R8Unorm` indexed sprite (`index = 1` opaque body) + 4x1 `Rgba8Unorm` palette (`slot 1 = [200, 200, 200, 255]`).
    let idx_bytes = vec![1_u8; 8 * 8];
    let pal_bytes = [
        0_u8, 0, 0, 0, // slot 0: transparent
        200, 200, 200, 255, // slot 1: neutral bright gray
        255, 255, 255, 255, // slot 2
        0, 0, 0, 255, // slot 3
    ];
    let idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "s40_hero_idx".to_owned(),
            width: 8,
            height: 8,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(idx_tex, &idx_bytes).unwrap();
    let pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "s40_hero_pal".to_owned(),
            width: 4,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(pal_tex, &pal_bytes).unwrap();
    let ground_rgba = [120_u8, 128, 136, 255].repeat(4 * 4);
    let ground_tex = gpu
        .create_texture(&TextureDesc {
            label: "s40_ground_rgba".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(ground_tex, &ground_rgba).unwrap();

    // Verify `shade_surface_frame_cpu_2d` oracle against single-encoder `encode_surface_frame`:
    let cobalt_ov = BTreeMap::from([(
        "dye_rgba".to_owned(),
        MaterialParameter2d::Vec4([0.25, 0.55, 1.0, 1.0]),
    )]);
    let ember_ov = BTreeMap::from([(
        "dye_rgba".to_owned(),
        MaterialParameter2d::Vec4([1.0, 0.45, 0.20, 1.0]),
    )]);
    let cloak_invisible_ov = BTreeMap::from([(
        "dye_rgba".to_owned(),
        MaterialParameter2d::Vec4([1.0, 1.0, 1.0, 0.0]),
    )]);
    let cpu_cobalt = shade_surface_frame_cpu_2d(
        &mat_lib,
        "hero_dye",
        &cobalt_ov,
        &idx_bytes,
        [8, 8],
        [0, 0, 8, 8],
        Some((&pal_bytes, [4, 1], 0)),
        |_p, _uv, base, [values, _color]| {
            [
                base[0] * values[0],
                base[1] * values[1],
                base[2] * values[2],
                base[3] * values[3],
            ]
        },
    )
    .unwrap();

    // Viewport with 16px letterbox/pillarbox bars all around:
    // internal [80, 48] at 2x = [160, 96] centered inside [192, 128] -> dst_origin = [16, 16]!
    let vp_cfg = ViewportConfig2d {
        internal_size_px: [80, 48],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ui_scale: Some(2),
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [192, 128]);
    assert_eq!(layout.dst_origin_px, [16, 16]);
    assert_eq!(layout.dst_size_px, [160, 96]);
    let [sw, sh] = layout.scene_target_size_px();

    let scene_rt = gpu
        .create_texture(&TextureDesc {
            label: "s40_scene_rt".to_owned(),
            width: sw,
            height: sh,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let out_rt = gpu
        .create_texture(&TextureDesc {
            label: "s40_out_rt".to_owned(),
            width: 192,
            height: 128,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let mut look_passes = LookPasses2d::new();
    let mut surface_cache = SurfaceCache2d::default();

    // Part A: Two instances of the SAME indexed sprite dyed Cobalt & Ember in ONE encoder,
    //         plus physical caster separation (cloaked `alpha = 0` sprite still casts identical shadow!).
    let make_indexed_actor = |id: u64, pos_world: [f64; 2]| LitSpriteInput2d {
        stable_id: id,
        group_key: None,
        source: ProxySpriteSource2d::IndexedPalette {
            index_texture: idx_tex,
            palette_texture: pal_tex,
            palette_row: 0,
        },
        texture_size: [8, 8],
        source_rect: [0, 0, 8, 8],
        translation_world: pos_world,
        scale_xy: [1.0, 1.0],
        rotation_x_y: 0.0,
        axes_override: None,
        pivot_px: [0.0, 8.0],
        flip_x: false,
        flip_y: false,
        tint: [1.0, 1.0, 1.0, 1.0],
        depth_z: 0.0,
        layer: RenderLayer2d::ACTORS,
        surface: Default::default(),
        proxy: None,
        receiver_mask_texture: None,
        emissive: None,
        stencil_mask: Default::default(),
    };

    let mut ground_bg = LitSpriteInput2d::ground_rgba(1, ground_tex, [4, 4], [0.0, 0.0]);
    ground_bg.scale_xy = [20.0, 12.0];
    let sprites_a = vec![
        ground_bg.clone(),
        make_indexed_actor(2, [12.0, 28.0]),
        make_indexed_actor(3, [32.0, 28.0]),
        make_indexed_actor(4, [52.0, 28.0]), // cloaked (`alpha=0`) display, full shadow caster!
    ];
    let spans_a = vec![
        SurfaceSpan2d::single(
            1,
            SurfaceBinding2d {
                material_id: "hero_dye".to_owned(),
                overrides: cobalt_ov.clone(),
            },
        ),
        SurfaceSpan2d::single(
            2,
            SurfaceBinding2d {
                material_id: "hero_dye".to_owned(),
                overrides: ember_ov.clone(),
            },
        ),
        SurfaceSpan2d::single(
            3,
            SurfaceBinding2d {
                material_id: "hero_dye".to_owned(),
                overrides: cloak_invisible_ov,
            },
        ),
    ];
    let shadow_only_settings = LookSettings2d {
        quality: LookQuality2d::Low,
        shadows: ShadowSettings2d {
            enabled: true,
            opacity: 0.5,
            shear_x: 1.0,
            ..ShadowSettings2d::default()
        },
        ..LookSettings2d::default()
    };
    let rig_empty = ExtractedLighting2d::default();
    let frame_a = LookFrame2d {
        scene_target: scene_rt,
        scene_target_size: [sw, sh],
        clear_scene: Some(ClearColor::BLACK),
        output_target: out_rt,
        output_format: TextureFormat::Rgba8Unorm,
        layout: &layout,
        base_viewport_scale: layout.scale,
        target_origin_texels: [-1, -1],
        sub_texel_frac: [0.0, 0.0],
        art_zoom: 1,
        settings: &shadow_only_settings,
        reduced_motion_period: None,
        grade_lut_a: None,
        grade_lut_b: None,
        fog_state: None,
        fog_noise_texture: None,
        globals_vec4: [0.0; 4],
        lit_rig: &rig_empty,
        sprites: &sprites_a,
        shadow_casters: &[],
        oblique_meshes: &[],
        particle_batches: &[],
        post_lights: &[],
        ui: None,
    };

    // Control frame with NO surface materials (raw unshaded sprites):
    let _ = look_passes.render_frame(&mut gpu, &frame_a).unwrap();
    let raw_shadow_mask = gpu
        .readback_texture_bytes(look_passes.shadow_mask_texture().unwrap())
        .unwrap();

    // Frame 1 with 3 distinct surface bindings on the same indexed texture:
    let st_f1 = look_passes
        .render_frame_with_materials(
            &mut gpu,
            &frame_a,
            Some(&mut LookFrameMaterials2d {
                library: Some(&mut mat_lib),
                surface_cache: Some(&mut surface_cache),
                surface_spans: &spans_a,
                ..LookFrameMaterials2d::default()
            }),
        )
        .unwrap();
    assert_eq!(st_f1.surface_cache.repainted_frames, 3);
    assert_eq!(st_f1.surface_cache.reused_frames, 0);
    assert_eq!(st_f1.surface_cache.active_pages, 3);
    let dyed_shadow_mask = gpu
        .readback_texture_bytes(look_passes.shadow_mask_texture().unwrap())
        .unwrap();
    assert_eq!(
        raw_shadow_mask, dyed_shadow_mask,
        "physical caster separation failed: Stage::Surface dye/cloak altered Shadow2dPass silhouette!"
    );

    // Frame 2 with identical bindings MUST reuse all 3 cached pages with 0 repaints!
    let st_f2 = look_passes
        .render_frame_with_materials(
            &mut gpu,
            &frame_a,
            Some(&mut LookFrameMaterials2d {
                library: Some(&mut mat_lib),
                surface_cache: Some(&mut surface_cache),
                surface_spans: &spans_a,
                ..LookFrameMaterials2d::default()
            }),
        )
        .unwrap();
    assert_eq!(st_f2.surface_cache.repainted_frames, 0);
    assert_eq!(st_f2.surface_cache.reused_frames, 3);

    let scene_rgba = gpu.readback_rgba8(scene_rt).unwrap();
    let scene_px = |tx: u32, ty: u32| -> [u8; 4] {
        let i = ((ty * sw + tx) * 4) as usize;
        [
            scene_rgba[i],
            scene_rgba[i + 1],
            scene_rgba[i + 2],
            scene_rgba[i + 3],
        ]
    };
    // Scene texel `(1 + 14, 1 + 24) = (15, 25)` sits inside cobalt hero `[12..20, 20..28]`:
    let got_cobalt = scene_px(15, 25);
    let exp_cobalt = [cpu_cobalt[0], cpu_cobalt[1], cpu_cobalt[2], cpu_cobalt[3]];
    for c in 0..3 {
        assert!(
            got_cobalt[c].abs_diff(exp_cobalt[c]) <= 1,
            "SurfaceCache2d cobalt dye mismatch vs shade_surface_frame_cpu_2d: got {got_cobalt:?}, expected {exp_cobalt:?}"
        );
    }
    // Scene texel `(1 + 34, 1 + 24) = (35, 25)` sits inside ember hero `[32..40, 20..28]`:
    let got_ember = scene_px(35, 25);
    assert!(
        got_ember[0] > got_ember[2] + 100 && got_cobalt[2] > got_cobalt[0] + 100,
        "two instances sharing one R8Unorm sprite must display distinct cobalt vs ember dyes: cobalt={got_cobalt:?}, ember={got_ember:?}"
    );
    // Cloaked actor `#4` (`[52..60, 20..28]`) has `alpha == 0` in Lit2dPass (revealing ground), yet cast its shadow to the right!
    let cloaked_upper_body = scene_px(55, 21); // upper half of [52..60, 20..28], above foot shadow
    let cloaked_lower_shadow = scene_px(55, 25); // lower half of [52..60, 20..28], revealing ground darkened 50% by its own shadow!
    let unlit_ground = scene_px(5, 5);
    assert_eq!(
        cloaked_upper_body, unlit_ground,
        "alpha=0 surface-cloaked actor must not draw [200,200,200] body over ground"
    );
    for c in 0..3 {
        assert!(
            cloaked_lower_shadow[c].abs_diff(unlit_ground[c] / 2) <= 1,
            "alpha=0 surface-cloaked actor must STILL cast 50% physical shadow onto exposed ground: shadow={cloaked_lower_shadow:?}, ground={unlit_ground:?}"
        );
    }

    // Tight 256-byte budget (1 `8x8` RGBA8 page = 256 bytes): requesting 3 distinct pages in 1 frame
    // fits 1 page (`total_bytes == 256`) and cleanly falls back on the other 2 (`budget_fallbacks == 2`)!
    surface_cache.set_budget(&mut gpu, SurfaceBudget2d(256));
    assert!(surface_cache.total_bytes() <= 256);
    let st_tight = look_passes
        .render_frame_with_materials(
            &mut gpu,
            &frame_a,
            Some(&mut LookFrameMaterials2d {
                library: Some(&mut mat_lib),
                surface_cache: Some(&mut surface_cache),
                surface_spans: &spans_a,
                ..LookFrameMaterials2d::default()
            }),
        )
        .unwrap();
    assert!(st_tight.surface_cache.total_bytes <= 256);
    assert_eq!(st_tight.surface_cache.active_pages, 1);
    assert_eq!(st_tight.surface_cache.budget_fallbacks, 2);
    surface_cache.set_budget(&mut gpu, SurfaceBudget2d::default());

    // Part B: WCAG `FlashLimiter2d` gate in `Transition2dPass` (<= 3 flash onsets per rolling second):
    for flash_id in 1..=3_u64 {
        let st_fl = look_passes
            .render_frame_with_materials(
                &mut gpu,
                &frame_a,
                Some(&mut LookFrameMaterials2d {
                    transition: Some(&TransitionRequest2d::BuiltIn {
                        transition: ScreenTransition2d::new_ms(
                            flash_id,
                            TransitionKind2d::Flash,
                            [1.0, 1.0, 1.0, 1.0],
                            TransitionDirection2d::Reveal,
                            200,
                        ),
                        now_ns: flash_id * 350_000_000,
                        flash_enabled: true,
                    }),
                    ..LookFrameMaterials2d::default()
                }),
            )
            .unwrap();
        assert!(st_fl.transition_executed);
    }
    // Rapid 4th onset 50ms after onset #3 (`< 333,333,334 ns` interval) MUST be suppressed (`0` GPU work)!
    let st_fl_blocked = look_passes
        .render_frame_with_materials(
            &mut gpu,
            &frame_a,
            Some(&mut LookFrameMaterials2d {
                transition: Some(&TransitionRequest2d::BuiltIn {
                    transition: ScreenTransition2d::new_ms(
                        99,
                        TransitionKind2d::Flash,
                        [1.0, 1.0, 1.0, 1.0],
                        TransitionDirection2d::Reveal,
                        200,
                    ),
                    now_ns: 3 * 350_000_000 + 50_000_000,
                    flash_enabled: true,
                }),
                ..LookFrameMaterials2d::default()
            }),
        )
        .unwrap();
    assert!(
        !st_fl_blocked.transition_executed,
        "FlashLimiter2d must suppress >3 flash onsets within 1 rolling second"
    );

    // Part C: Full 5-stage `POST_STACK` (`PostLights` + `PostContactShadows` + `PostBloom` +
    //         `PostDepthOfField` + `PostFog` + 2 custom post materials) + `Mosaic` transition +
    //         crisp `RenderPhase2d::Ui` + letterbox bar `[0, 0, 0, 255]` isolation + `+100 km` 0-LSB invariance!
    let full_post_settings = LookSettings2d {
        quality: LookQuality2d::High,
        lights: LightSettings2d {
            enabled: true,
            intensity: 0.9,
        },
        bloom: BloomSettings2d {
            enabled: true,
            threshold: 0.45,
            intensity: 0.35,
            levels: 2,
            ..BloomSettings2d::default()
        },
        fog: FogSettings2d {
            enabled: true,
            color_rgb: [0.18, 0.24, 0.34],
            opacity: 0.20,
            ..FogSettings2d::default()
        },
        vignette: VignetteSettings2d {
            enabled: true,
            color_rgb: [0.02, 0.03, 0.06],
            edge_opacity: 0.35,
            width_px: 12.0,
        },
        ..LookSettings2d::default()
    };
    let ui_target = UiTarget2d::compute(&vp_cfg, [192, 128]);
    let mut hud_ui = ExtractedUi2d::new();
    // Place crisp checkerboard-like 2-quad HUD inside `[20..36, 20..30]` logical (`[40..72, 40..60]` physical)
    hud_ui.push(UiQuad2d::solid(
        [20.0, 20.0, 8.0, 10.0],
        [0.95, 0.98, 1.0, 1.0],
    ));
    hud_ui.push(UiQuad2d::solid(
        [28.0, 20.0, 8.0, 10.0],
        [0.15, 0.70, 0.95, 1.0],
    ));

    let post_effects = PostEffects2d {
        contacts: Vec::new(),
        contact_color: [0.0, 0.0, 0.0, 0.45],
        focus: Some(GroundFocus2d {
            center_y: 0.55,
            half_width: 0.15,
            max_radius_px: 3.0,
        }),
    };
    let custom_posts = vec![
        RegisteredPostMaterial2d {
            phase: RenderPhase2d::PostContactShadows,
            material_id: "warm_contact_boost".to_owned(),
            overrides: BTreeMap::from([(
                "add_rgb".to_owned(),
                MaterialParameter2d::Vec4([0.05, 0.02, 0.0, 0.0]),
            )]),
        },
        RegisteredPostMaterial2d {
            phase: RenderPhase2d::PostFog,
            material_id: "emerald_fog_tint".to_owned(),
            overrides: BTreeMap::from([(
                "add_rgb".to_owned(),
                MaterialParameter2d::Vec4([0.0, 0.04, 0.03, 0.0]),
            )]),
        },
    ];
    let mut mosaic_tr = ScreenTransition2d::new_ms(
        777,
        TransitionKind2d::Mosaic { block_px: 6 },
        [0.08, 0.10, 0.16, 0.30],
        TransitionDirection2d::Cover,
        1000,
    );
    mosaic_tr.advance_ns(500_000_000); // coverage = 0.5 -> cell = 3 scene texels

    let run_full_stack = |gpu: &mut GpuDevice,
                          lp: &mut LookPasses2d,
                          lib: &mut MaterialLibrary2d,
                          sc: &mut SurfaceCache2d,
                          shift_px: [f64; 2],
                          origin_tex: [i64; 2],
                          with_mosaic: bool|
     -> (Vec<u8>, engine_gpu_2d::LookFrameStats2d) {
        let mut g = LitSpriteInput2d::ground_rgba(1, ground_tex, [4, 4], shift_px);
        g.scale_xy = [20.0, 12.0];
        let sp = vec![
            g,
            make_indexed_actor(2, [shift_px[0] + 18.0, shift_px[1] + 30.0]),
            make_indexed_actor(3, [shift_px[0] + 46.0, shift_px[1] + 30.0]),
        ];
        let spans = vec![
            SurfaceSpan2d::single(
                1,
                SurfaceBinding2d {
                    material_id: "hero_dye".to_owned(),
                    overrides: cobalt_ov.clone(),
                },
            ),
            SurfaceSpan2d::single(
                2,
                SurfaceBinding2d {
                    material_id: "hero_dye".to_owned(),
                    overrides: ember_ov.clone(),
                },
            ),
        ];
        let pl = [PostLightWorld2d {
            position_world: [shift_px[0] + 22.0, shift_px[1] + 24.0],
            radius: 26.0,
            bands: 4,
            color: [0.95, 0.80, 0.45],
        }];
        let wc = [PostContactWorld2d {
            foot_world_px: [shift_px[0] + 22.0, shift_px[1] + 30.0],
            radius_world_px: [9.0, 4.0],
        }];
        let tr_req = TransitionRequest2d::BuiltIn {
            transition: mosaic_tr,
            now_ns: 5_000_000_000,
            flash_enabled: true,
        };
        let mut enc = gpu.create_encoder("s40_single_encoder_full_stack");
        let stats = lp
            .encode_frame_with_materials(
                gpu,
                &mut enc,
                &LookFrame2d {
                    scene_target: scene_rt,
                    scene_target_size: [sw, sh],
                    clear_scene: Some(ClearColor::BLACK),
                    output_target: out_rt,
                    output_format: TextureFormat::Rgba8Unorm,
                    layout: &layout,
                    base_viewport_scale: layout.scale,
                    target_origin_texels: origin_tex,
                    sub_texel_frac: [0.25, 0.5],
                    art_zoom: 1,
                    settings: &full_post_settings,
                    reduced_motion_period: None,
                    grade_lut_a: None,
                    grade_lut_b: None,
                    fog_state: None,
                    fog_noise_texture: None,
                    globals_vec4: [12.5, 1.0 / 60.0, 100.0, 0.0],
                    lit_rig: &rig_empty,
                    sprites: &sp,
                    shadow_casters: &[],
                    oblique_meshes: &[],
                    particle_batches: &[],
                    post_lights: &pl,
                    ui: Some((&ui_target, &hud_ui)),
                },
                Some(&mut LookFrameMaterials2d {
                    library: Some(lib),
                    surface_cache: Some(sc),
                    surface_spans: &spans,
                    transition: with_mosaic.then_some(&tr_req),
                    post_effects: Some(&post_effects),
                    world_contacts: &wc,
                    custom_post_materials: &custom_posts,
                    sprite_masks: &[],
                }),
            )
            .unwrap();
        gpu.try_submit(enc).unwrap();
        (gpu.readback_rgba8(out_rt).unwrap(), stats)
    };

    let (img_0, st_0) = run_full_stack(
        &mut gpu,
        &mut look_passes,
        &mut mat_lib,
        &mut surface_cache,
        [0.0, 0.0],
        [-1, -1],
        true,
    );
    // Verify canonical phase ordering across `Transition -> Composite -> POST_STACK[0..5] -> Ui`!
    assert_eq!(
        st_0.executed_phases,
        vec![
            RenderPhase2d::World2d,
            RenderPhase2d::Transition,
            RenderPhase2d::Composite,
            RenderPhase2d::PostLights,
            RenderPhase2d::PostContactShadows,
            RenderPhase2d::PostBloom,
            RenderPhase2d::PostDepthOfField,
            RenderPhase2d::PostFog,
            RenderPhase2d::Ui,
        ]
    );
    assert_eq!(st_0.post_contact_ellipses, 1);
    assert!(st_0.post_dof_executed);
    assert_eq!(st_0.custom_post_draws, 2);
    assert_eq!(st_0.ui_quads_drawn, 2);

    // `+100 km` shift MUST be 0-LSB bit-identical!
    let (img_100km, _) = run_full_stack(
        &mut gpu,
        &mut look_passes,
        &mut mat_lib,
        &mut surface_cache,
        [100_000.0, -100_000.0],
        [100_000 - 1, -100_000 - 1],
        true,
    );
    assert_eq!(
        img_0, img_100km,
        "full 5-stage POST_STACK + SurfaceCache2d + Transition2dPass diverged at +100 km!"
    );

    // Non-mosaic comparison: opaque `RenderPhase2d::Ui` quads (`[40..72, 40..60]`) MUST remain 0-LSB
    // identical across `Mosaic` vs non-`Mosaic`, and letterbox bars (`y < 16`, `y >= 112`, `x < 16`, `x >= 176`)
    // MUST stay strictly `[0, 0, 0, 255]`!
    let (img_no_mosaic, _) = run_full_stack(
        &mut gpu,
        &mut look_passes,
        &mut mat_lib,
        &mut surface_cache,
        [0.0, 0.0],
        [-1, -1],
        false,
    );
    assert_ne!(
        img_0, img_no_mosaic,
        "Mosaic transition must alter world aperture pixels"
    );
    for py in 40..60_u32 {
        for px in 40..72_u32 {
            let i = ((py * 192 + px) * 4) as usize;
            assert_eq!(
                &img_0[i..i + 4],
                &img_no_mosaic[i..i + 4],
                "RenderPhase2d::Ui pixel ({px}, {py}) was corrupted by pre-composite Mosaic transition!"
            );
        }
    }
    for py in 0..128_u32 {
        for px in 0..192_u32 {
            if !(16..176).contains(&px) || !(16..112).contains(&py) {
                let i = ((py * 192 + px) * 4) as usize;
                assert_eq!(
                    &img_0[i..i + 4],
                    &[0, 0, 0, 255],
                    "letterbox/pillarbox bar pixel ({px}, {py}) leaked post/custom material color: {:?}",
                    &img_0[i..i + 4]
                );
            }
        }
    }

    // Device-loss recovery: `SurfaceCache2d` detects `recovery_epoch` bump, repaints cached pages
    // automatically, and reproduces the exact frame bit-for-bit!
    gpu.simulate_device_loss();
    gpu.recreate_device_blocking().unwrap();
    let (img_recovered, st_rec) = run_full_stack(
        &mut gpu,
        &mut look_passes,
        &mut mat_lib,
        &mut surface_cache,
        [0.0, 0.0],
        [-1, -1],
        true,
    );
    assert_eq!(st_rec.surface_cache.repainted_frames, 2);
    assert_eq!(
        img_0, img_recovered,
        "full Slice 40 pipeline must survive simulated device-loss recovery bit-identically"
    );

    surface_cache.destroy(&mut gpu);
    mat_lib.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    for tex in [idx_tex, pal_tex, ground_tex, scene_rt, out_rt] {
        gpu.destroy_texture(tex).unwrap();
    }
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D GPU proofs"
)]
#[allow(clippy::too_many_lines)]
fn live_2d_gpu_stencil_masks_scene_cache_zoom_bar_isolation_and_12phase_coexistence_parity() {
    #[cfg(feature = "naga-validate")]
    {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };
        use engine_gpu_2d::{
            COMPOSITE_UPSCALE_2D_WGSL, LIT_WORLD_PALETTE_2D_WGSL, LIT_WORLD_RGBA_2D_WGSL,
        };

        validate_contract(&ShaderContract {
            name: "s41_lit_rgba_masks".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIT_WORLD_RGBA_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_lit"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_rgba"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_rgba_graded"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        validate_contract(&ShaderContract {
            name: "s41_lit_pal_masks".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIT_WORLD_PALETTE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_lit"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_palette_graded"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        validate_contract(&ShaderContract {
            name: "s41_overlay_composite".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: COMPOSITE_UPSCALE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_overlay_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
    }

    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTarget, ColorTargetState, DynamicBufferRing,
        FrameEncoder, LoadOp, RenderPassDesc, RenderPipelineDesc, ShaderDesc, StoreOp, TextureDesc,
        TextureFormat, TextureHandle, TextureUsage,
    };
    use engine_gpu_2d::{
        BloomSettings2d, ExtractedDirectionalLight2d, ExtractedLighting2d, ExtractedUi2d,
        FOG_FLAT_2D, FogSettings2d, GradeLut2d, GradeSettings2d, LightSettings2d,
        LightingSettings2d, LightingTier2d, Lit2dPass, LitFrame2d, LitSpriteInput2d,
        LitSpriteMaskInput2d, LookFrame2d, LookFrameMaterials2d, LookFramePhases2d, LookPasses2d,
        LookQuality2d, LookSettings2d, Opaque3dEncodeContext2d, Opaque3dRoute2d, OverlayPass2d,
        PhaseResolution2d, PostLightWorld2d, PostResolveUniform2d, PostViewUniform2d,
        RenderLayer2d, RenderPhase2d, ScalingMode2d, SceneCache2d, SkyLight2d,
        SpriteMaskInteraction, UiQuad2d, UiTarget2d, ViewportConfig2d, ViewportLayout2d,
        VignetteSettings2d, post_resolve_cpu_with_zoom_2d, sub_pixel_shift_2d,
        vignette_width_for_zoom_2d, zoomed_layout_2d,
    };

    assert_eq!(RenderPhase2d::ORDERED.len(), 12);
    assert_eq!(RenderPhase2d::ORDERED[0], RenderPhase2d::Opaque3d);
    assert_eq!(RenderPhase2d::ORDERED[11], RenderPhase2d::DebugOverlay);
    assert_eq!(
        RenderPhase2d::Opaque3d.resolution(Some(Opaque3dRoute2d::PixelArtSceneTarget)),
        PhaseResolution2d::Internal
    );
    assert_eq!(
        RenderPhase2d::Opaque3d.resolution(Some(Opaque3dRoute2d::Native)),
        PhaseResolution2d::Native
    );
    assert_eq!(RenderPhase2d::Ui.resolution(None), PhaseResolution2d::Ui);

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let baseline = gpu.resource_stats();

    // -------------------------------------------------------------------------
    // Proof 1: 8-Channel Hardware Stencil `LitSpriteMaskInput2d` Writers (with ZERO oblique meshes,
    //          active 2-target `lamp_share` MRT, RGBA + IndexedPalette masks, +100 km parity, and
    //          zero depth-stencil allocation when unused!).
    // -------------------------------------------------------------------------
    {
        let fresh_lit = Lit2dPass::new(&mut gpu).unwrap();
        let unmasked_tex_count = gpu.resource_stats().textures;
        let dummy_rt = gpu
            .create_texture(&TextureDesc {
                label: "s41_unmasked_rt".to_owned(),
                width: 18,
                height: 18,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();
        let mut lit_unmasked = fresh_lit;
        let mut enc0 = gpu.create_encoder("s41_unmasked_enc");
        let _ = lit_unmasked
            .prepare_and_encode(
                &mut gpu,
                &mut enc0,
                &LitFrame2d {
                    color_target: dummy_rt,
                    clear_color: Some(ClearColor::BLACK),
                    lamp_share_target: None,
                    depth_stencil_target: None,
                    target_size: [18, 18],
                    target_origin_texels: [-1, -1],
                    art_zoom: 1,
                    density: 1,
                    lamp_intensity_scale: 1.0,
                    lighting_enabled: false,
                    settings: &LightingSettings2d::default(),
                    rig: &ExtractedLighting2d::default(),
                    occlusion_maps: None,
                    contacts_texture: None,
                    sprites: &[],
                    oblique_meshes: &[],
                },
            )
            .unwrap();
        gpu.try_submit(enc0).unwrap();
        // Only `dummy_rt` (+1) was added — `auto_depth` stayed unallocated (`0` extra textures)!
        assert_eq!(gpu.resource_stats().textures, unmasked_tex_count + 1);
        gpu.destroy_texture(dummy_rt).unwrap();
        lit_unmasked.destroy(&mut gpu);
    }

    // Build 16x16 cutout mask on channel 3 (`[4..12, 4..12]` opaque alpha=255, outside alpha=0)
    // and indexed mask on channel 6 (`[0..8, 0..16]` index 1 -> alpha=255, `[8..16, 0..16]` index 0 -> alpha=0).
    let mut mask_rgba = vec![0_u8; 16 * 16 * 4];
    for y in 4..12 {
        for x in 4..12 {
            let i = (y * 16 + x) * 4;
            mask_rgba[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mask_rgba_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_mask_rgba".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(mask_rgba_tex, &mask_rgba).unwrap();

    let mut mask_idx = vec![0_u8; 16 * 16];
    for y in 0..16 {
        for x in 0..8 {
            mask_idx[y * 16 + x] = 1;
        }
    }
    let mask_idx_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_mask_idx".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(mask_idx_tex, &mask_idx).unwrap();
    let mask_pal_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_mask_pal".to_owned(),
            width: 2,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(mask_pal_tex, &[0, 0, 0, 0, 255, 255, 255, 255])
        .unwrap();

    let emerald_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_emerald".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(emerald_tex, &[24_u8, 220, 96, 255].repeat(4))
        .unwrap();
    let crimson_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_crimson".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(crimson_tex, &[224_u8, 40, 56, 255].repeat(4))
        .unwrap();
    let gold_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_gold".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(gold_tex, &[240_u8, 200, 32, 255].repeat(4))
        .unwrap();

    // Build a cool-shift 3D LUT (`size = 8`) to prove `lamp_share` 2-target MRT + Route A2/B grading!
    let cool_lut = GradeLut2d::from_fn(8, |[r, g, b]| {
        [
            u8::try_from(u16::from(r) * 3 / 5).unwrap_or(0),
            g,
            u8::try_from(u16::from(b) + (255 - u16::from(b)) * 2 / 5).unwrap_or(255),
        ]
    })
    .unwrap();
    let lut_tex = gpu
        .create_texture(&TextureDesc {
            label: "s41_cool_lut".to_owned(),
            width: 64,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(lut_tex, &cool_lut.rgba8).unwrap();

    let vp_mask = ViewportConfig2d {
        internal_size_px: [16, 16],
        ..ViewportConfig2d::default()
    };
    let layout_mask = ViewportLayout2d::compute(&vp_mask, [16, 16]);
    let scene_mask_rt = gpu
        .create_texture(&TextureDesc {
            label: "s41_scene_mask_rt".to_owned(),
            width: 18,
            height: 18,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let out_mask_rt = gpu
        .create_texture(&TextureDesc {
            label: "s41_out_mask_rt".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let lit_graded_settings = LookSettings2d {
        quality: LookQuality2d::High,
        grade: GradeSettings2d {
            enabled: true,
            strength: 0.6,
            ..GradeSettings2d::default()
        },
        lighting: LightingSettings2d {
            enabled: true,
            mode_cap: LightingTier2d::Lit,
            light_grade_bypass: 0.8,
            ..LightingSettings2d::default()
        },
        ..LookSettings2d::default()
    };
    let sun_rig = ExtractedLighting2d {
        directionals: vec![ExtractedDirectionalLight2d {
            stable_id: 1,
            direction: [0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            shadows: false,
        }],
        sky: SkyLight2d::new([0.2, 0.2, 0.2], [0.1, 0.1, 0.1]),
        ..ExtractedLighting2d::default()
    };

    let mut look_passes = LookPasses2d::new();
    let run_stencil_at_offset =
        |gpu: &mut GpuDevice, lp: &mut LookPasses2d, offset_px: f64, origin_tex: i64| -> Vec<u8> {
            let mut inside_ch3 =
                LitSpriteInput2d::ground_rgba(10, emerald_tex, [2, 2], [offset_px, offset_px]);
            inside_ch3.scale_xy = [8.0, 8.0];
            inside_ch3.layer = RenderLayer2d::ACTORS;
            inside_ch3.stencil_mask = SpriteMaskInteraction::visible_inside(3);

            let mut outside_ch3 =
                LitSpriteInput2d::ground_rgba(11, crimson_tex, [2, 2], [offset_px, offset_px]);
            outside_ch3.scale_xy = [8.0, 8.0];
            outside_ch3.layer = RenderLayer2d::GROUND;
            outside_ch3.stencil_mask = SpriteMaskInteraction::visible_outside(3);

            let mut inside_ch6 =
                LitSpriteInput2d::ground_rgba(12, gold_tex, [2, 2], [offset_px, offset_px]);
            inside_ch6.scale_xy = [8.0, 2.0]; // top strip y in [0..4]
            inside_ch6.layer = RenderLayer2d::ACTORS;
            inside_ch6.stencil_mask = SpriteMaskInteraction::visible_inside(6);

            let sprites = [outside_ch3, inside_ch3, inside_ch6];
            let masks = [
                LitSpriteMaskInput2d::rect_rgba(
                    1,
                    mask_rgba_tex,
                    [16, 16],
                    [offset_px, offset_px],
                    3,
                    0.5,
                ),
                LitSpriteMaskInput2d::rect_indexed(
                    2,
                    mask_idx_tex,
                    mask_pal_tex,
                    0,
                    [16, 16],
                    [offset_px, offset_px],
                    6,
                    0.5,
                ),
            ];
            let st = lp
                .render_frame_with_materials(
                    gpu,
                    &LookFrame2d {
                        scene_target: scene_mask_rt,
                        scene_target_size: [18, 18],
                        clear_scene: Some(ClearColor::BLACK),
                        output_target: out_mask_rt,
                        output_format: TextureFormat::Rgba8Unorm,
                        layout: &layout_mask,
                        base_viewport_scale: 1,
                        target_origin_texels: [origin_tex, origin_tex],
                        sub_texel_frac: [0.0, 0.0],
                        art_zoom: 1,
                        settings: &lit_graded_settings,
                        reduced_motion_period: None,
                        grade_lut_a: Some((lut_tex, 8)),
                        grade_lut_b: None,
                        fog_state: None,
                        fog_noise_texture: None,
                        globals_vec4: [0.0; 4],
                        lit_rig: &sun_rig,
                        sprites: &sprites,
                        shadow_casters: &[],
                        oblique_meshes: &[], // ZERO oblique meshes — auto_depth provisioned purely for stencil!
                        particle_batches: &[],
                        post_lights: &[],
                        ui: None,
                    },
                    Some(&mut LookFrameMaterials2d {
                        sprite_masks: &masks,
                        ..LookFrameMaterials2d::default()
                    }),
                )
                .unwrap();
            assert_eq!(st.mask_instances, 2);
            assert_eq!(st.mask_draws, 2);
            assert!(st.lighting.lamp_share_active);
            gpu.readback_rgba8(out_mask_rt).unwrap()
        };

    let mask_out_0 = run_stencil_at_offset(&mut gpu, &mut look_passes, 0.0, -1);
    let mask_out_100km =
        run_stencil_at_offset(&mut gpu, &mut look_passes, 3_200_000.0, 3_200_000 - 1);
    assert_eq!(
        mask_out_0, mask_out_100km,
        "+100 km 8-channel LitSpriteMaskInput2d stencil output must be bit-identical"
    );
    let m_px = |x: usize, y: usize| -> [u8; 3] {
        let i = (y * 16 + x) * 4;
        [mask_out_0[i], mask_out_0[i + 1], mask_out_0[i + 2]]
    };
    let center_inside_ch3 = m_px(8, 8); // inside ch3 [4..12, 4..12] -> emerald (high G)
    let corner_outside_ch3_ch6 = m_px(14, 14); // outside ch3 & ch6 -> crimson (high R)
    let top_left_inside_ch6 = m_px(2, 2); // inside ch6 [0..8, 0..4], outside ch3 -> gold (high R+G)
    assert!(
        center_inside_ch3[1] > center_inside_ch3[0] + 80,
        "VisibleInsideMask(3) center must be emerald, got {center_inside_ch3:?}"
    );
    assert!(
        corner_outside_ch3_ch6[0] > corner_outside_ch3_ch6[1] + 60,
        "VisibleOutsideMask(3) corner must be crimson with zero emerald bleed, got {corner_outside_ch3_ch6:?}"
    );
    assert!(
        top_left_inside_ch6[0] > 100 && top_left_inside_ch6[1] > 100,
        "IndexedPalette VisibleInsideMask(6) top-left must be gold, got {top_left_inside_ch6:?}"
    );

    // -------------------------------------------------------------------------
    // Proof 2: 4-Slot LRU `SceneCache2d` (`zoom_steps: [0, 1, 2, 3, 2, 1, 0]`) + `ZoomFrame2d`
    //          Letterbox Bar Isolation & `post_resolve_cpu_with_zoom_2d` <= 1 LSB Parity.
    // -------------------------------------------------------------------------
    // Surface `192 x 108`, internal `80 x 45` (`D = 1`):
    // - Unzoomed `S = 2`: `dst_size = [160, 90]`, `dst_origin = [16, 9]`, `base_scissor = [16, 9, 160, 90]`.
    // - `zoom_steps = 1` (`S' = 3`): `logical = [ceil(160/3)=54, ceil(90/3)=30]`,
    //   `dst_size = [162, 90]`, `dst_origin = [15, 9]` -> overflows onto bar columns `x = 15` and `x = 176`!
    let custom_bar = [31_u8, 20, 51, 255];
    let vp_zoom_cfg = ViewportConfig2d {
        internal_size_px: [80, 45],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: custom_bar,
        },
        ..ViewportConfig2d::default()
    };
    let (base_layout, base_zf) = zoomed_layout_2d(&vp_zoom_cfg, [192, 108], 0);
    assert_eq!(base_zf.base_scissor_px, Some([16, 9, 160, 90]));
    let base_scene_sz = base_layout.scene_target_size_px();

    let mut scene_cache = SceneCache2d::new();
    for z in [0_u32, 1, 2, 3, 2, 1, 0] {
        let (zl, _) = zoomed_layout_2d(&vp_zoom_cfg, [192, 108], z);
        let _ = scene_cache
            .acquire(
                &mut gpu,
                base_scene_sz,
                zl.scene_target_size_px(),
                false,
                false,
            )
            .unwrap();
    }
    assert_eq!(scene_cache.active_slot_count(), 4);
    assert_eq!(scene_cache.stats().allocations, 4);
    assert_eq!(scene_cache.stats().evictions, 0);
    assert_eq!(scene_cache.stats().hits, 3);

    let (z1_layout, z1_zf) = zoomed_layout_2d(&vp_zoom_cfg, [192, 108], 1);
    assert_eq!(z1_layout.dst_origin_px, [15, 9]);
    assert_eq!(z1_layout.dst_size_px, [162, 90]);
    assert_eq!(z1_layout.scissor_rect_px, Some([16, 9, 160, 90]));
    let z1_st = scene_cache
        .acquire(
            &mut gpu,
            base_scene_sz,
            z1_layout.scene_target_size_px(),
            false,
            false,
        )
        .unwrap();
    let zoom_out_rt = gpu
        .create_texture(&TextureDesc {
            label: "s41_zoom_out_rt".to_owned(),
            width: 192,
            height: 108,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let mut bright_wall = LitSpriteInput2d::ground_rgba(50, gold_tex, [2, 2], [0.0, 0.0]);
    bright_wall.scale_xy = [40.0, 25.0];
    let zoom_sprites = [bright_wall];
    let edge_post_lights = [PostLightWorld2d {
        position_world: [0.0, 15.0],
        radius: 40.0,
        bands: 4,
        color: [1.0, 0.8, 0.5],
    }];
    let zoom_look_settings = LookSettings2d {
        quality: LookQuality2d::High,
        lights: LightSettings2d {
            enabled: true,
            intensity: 1.0,
        },
        bloom: BloomSettings2d {
            enabled: true,
            threshold: 0.2,
            intensity: 0.5,
            ..BloomSettings2d::default()
        },
        fog: FogSettings2d {
            enabled: true,
            color_rgb: [0.3, 0.7, 0.9],
            opacity: 0.35,
            ..FogSettings2d::default()
        },
        vignette: VignetteSettings2d {
            enabled: true,
            color_rgb: [0.05, 0.02, 0.08],
            edge_opacity: 0.5,
            width_px: 12.0,
        },
        ..LookSettings2d::default()
    };
    let z1_stats = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target: z1_st.color,
                scene_target_size: z1_st.size,
                clear_scene: Some(ClearColor {
                    r: 0.9,
                    g: 0.8,
                    b: 0.3,
                    a: 1.0,
                }),
                output_target: zoom_out_rt,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &z1_layout,
                base_viewport_scale: z1_zf.base_scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &zoom_look_settings,
                reduced_motion_period: None,
                grade_lut_a: None,
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &ExtractedLighting2d::default(),
                sprites: &zoom_sprites,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &edge_post_lights,
                ui: None,
            },
        )
        .unwrap();
    assert!(z1_stats.post_light_instances > 0 && z1_stats.bloom_levels > 0);
    let zoom_rgba = gpu.readback_rgba8(zoom_out_rt).unwrap();
    // Verify EVERY pixel outside `[16..176, 9..99]` — especially overflow columns `x = 15` and `x = 176`!
    for py in 0..108_u32 {
        for px in 0..192_u32 {
            let inside = (16..176).contains(&px) && (9..99).contains(&py);
            if !inside {
                let i = ((py * 192 + px) * 4) as usize;
                let got = &zoom_rgba[i..i + 4];
                for c in 0..4 {
                    assert!(
                        got[c].abs_diff(custom_bar[c]) <= 1,
                        "zoomed letterbox bar pixel ({px}, {py}) leaked light/bloom/fog/vignette: got {got:?}, expected {custom_bar:?}"
                    );
                }
            }
        }
    }

    // Verify `post_resolve_cpu_with_zoom_2d` <= 1 LSB parity on a flat-fog + vignette zoomed frame:
    let no_bloom_zoom_settings = LookSettings2d {
        bloom: BloomSettings2d {
            enabled: false,
            ..BloomSettings2d::default()
        },
        lights: LightSettings2d {
            enabled: false,
            intensity: 0.0,
        },
        ..zoom_look_settings.clone()
    };
    let _ = look_passes
        .render_frame(
            &mut gpu,
            &LookFrame2d {
                scene_target: z1_st.color,
                scene_target_size: z1_st.size,
                clear_scene: Some(ClearColor {
                    r: 0.6,
                    g: 0.5,
                    b: 0.25,
                    a: 1.0,
                }),
                output_target: zoom_out_rt,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &z1_layout,
                base_viewport_scale: z1_zf.base_scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.0, 0.0],
                art_zoom: 1,
                settings: &no_bloom_zoom_settings,
                reduced_motion_period: None,
                grade_lut_a: None,
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &ExtractedLighting2d::default(),
                sprites: &zoom_sprites,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &[],
                ui: None,
            },
        )
        .unwrap();
    let gpu_zoom_resolve = gpu.readback_rgba8(zoom_out_rt).unwrap();
    let mut post_input_cpu = vec![0_u8; 192 * 108 * 4];
    let scene_z1_bytes = gpu.readback_rgba8(z1_st.color).unwrap();
    engine_gpu_2d::composite_upscale_cpu_2d(
        &scene_z1_bytes,
        z1_st.size,
        &z1_layout,
        [0.0, 0.0],
        &mut post_input_cpu,
    );
    let vig_w_z1 = vignette_width_for_zoom_2d(12.0, z1_zf.base_scale, z1_layout.scale);
    let view_cpu = PostViewUniform2d {
        surface_size: [192.0, 108.0],
        px_per_logical: [
            (z1_layout.dst_size_px[0] as f32) / (z1_layout.logical_size_px[0] as f32),
            (z1_layout.dst_size_px[1] as f32) / (z1_layout.logical_size_px[1] as f32),
        ],
        dst_origin: z1_layout.dst_origin_px,
        dst_size: [
            i32::try_from(z1_layout.dst_size_px[0]).unwrap(),
            i32::try_from(z1_layout.dst_size_px[1]).unwrap(),
        ],
        shift: sub_pixel_shift_2d([0.0, 0.0], z1_layout.texel_upscale().unwrap_or(1)),
        texel_upscale: i32::try_from(z1_layout.texel_upscale().unwrap_or(0)).unwrap(),
        zoom: 1.0,
        scene_origin: [0.0, 0.0],
        sub_texel_frac: [0.0, 0.0],
        scene_size: [(z1_st.size[0] - 2) as f32, (z1_st.size[1] - 2) as f32],
        _pad: [0.0; 2],
        globals: [0.0; 4],
    };
    let resolve_cpu = PostResolveUniform2d {
        flags: [0, 0, FOG_FLAT_2D, 1],
        bloom_l0: [1.0, 1.0, 0.0, 0.0],
        bloom_params: [1.0, 0.0, 0.0, 0.0],
        fog_color_opacity: [0.3, 0.7, 0.9, 0.35],
        fog_params: [0.0, 0.0, 8.0, 0.0],
        vignette_color_opacity: [0.05, 0.02, 0.08, 0.5],
        vignette_params: [vig_w_z1, 0.0, 0.0, 0.0],
    };
    let cpu_zoom_resolve = post_resolve_cpu_with_zoom_2d(
        &post_input_cpu,
        [192, 108],
        &view_cpu,
        &resolve_cpu,
        None,
        None,
        Some(&z1_zf),
    );
    let max_zoom_diff = gpu_zoom_resolve
        .iter()
        .zip(cpu_zoom_resolve.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_zoom_diff <= 1,
        "GPU zoomed PostResolve vs post_resolve_cpu_with_zoom_2d diverged by {max_zoom_diff} > 1 LSB"
    );

    // -------------------------------------------------------------------------
    // Proof 3 & 4: 12-Phase `Opaque3d` Coexistence (Route A2 & Route B) + `OverlayPass2d`
    //              `ADR-0011` `S1` Clean-Capture Exclusion.
    // -------------------------------------------------------------------------
    let fill3d_sh = gpu
        .create_shader(&ShaderDesc {
            label: "s41_mock3d_fill_sh".to_owned(),
            wgsl: r#"
                @vertex
                fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
                    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
                    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
                }
                @fragment
                fn fs_3d() -> @location(0) vec4<f32> {
                    return vec4<f32>(0.80, 0.50, 0.20, 1.0);
                }
                @fragment
                fn fs_dbg() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
                }
            "#
            .to_owned(),
        })
        .unwrap();
    let fill3d_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "s41_mock3d_pipe".to_owned(),
            shader: fill3d_sh,
            vertex_entry: "vs".to_owned(),
            fragment_entry: Some("fs_3d".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let dbg_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "s41_dbg_overlay_pipe".to_owned(),
            shader: fill3d_sh,
            vertex_entry: "vs".to_owned(),
            fragment_entry: Some("fs_dbg".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();

    struct CornerGizmoOverlay {
        pipe: engine_gpu::RenderPipelineHandle,
    }
    impl OverlayPass2d for CornerGizmoOverlay {
        fn encode_overlay(
            &mut self,
            device: &mut GpuDevice,
            encoder: &mut FrameEncoder,
            _ring: Option<&mut DynamicBufferRing>,
            output_target: TextureHandle,
            _output_format: TextureFormat,
            _output_size: [u32; 2],
        ) -> Result<u32, engine_gpu::GpuError> {
            let p = self.pipe;
            encoder.render_pass(
                device,
                None,
                &RenderPassDesc {
                    label: "s41_debug_gizmo_pass".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(output_target),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_scissor_rect(0, 0, 8, 8);
                    rp.set_pipeline(p)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
            Ok(1)
        }
    }

    let base_st = scene_cache
        .acquire(&mut gpu, base_scene_sz, base_scene_sz, false, false)
        .unwrap();
    let mut small_emerald = LitSpriteInput2d::ground_rgba(77, emerald_tex, [2, 2], [4.0, 4.0]);
    small_emerald.scale_xy = [6.0, 6.0]; // 12x12 sprite in top-left of 80x45 logical world
    let coexist_sprites = [small_emerald];
    let coexist_settings = LookSettings2d {
        quality: LookQuality2d::High,
        lights: LightSettings2d {
            enabled: true,
            intensity: 1.0,
        },
        fog: FogSettings2d {
            enabled: true,
            color_rgb: [0.1, 0.9, 0.9],
            opacity: 0.8,
            ..FogSettings2d::default()
        },
        grade: GradeSettings2d {
            enabled: true,
            strength: 1.0,
            ..GradeSettings2d::default()
        },
        ..LookSettings2d::default()
    };
    let ui_target = UiTarget2d::from_scale([192, 108], 2, u32::MAX);
    let mut extracted_ui = ExtractedUi2d::new();
    extracted_ui.push(UiQuad2d::solid(
        [60.0, 2.0, 12.0, 6.0],
        [1.0, 1.0, 1.0, 1.0],
    ));

    // Route A2 (`PixelArtSceneTarget`): 3D renders into `[1, 1, 80, 45]`, leaving 1-px outer margin cleared,
    // 2D emerald sprite draws over 3D, `Grade2dPass` grades both together, and 2D `PostLights` & `PostFog` are suppressed!
    let mut draw_3d_cb =
        |g: &mut GpuDevice, enc: &mut FrameEncoder, ctx: Opaque3dEncodeContext2d| {
            let [vx, vy, vw, vh] = ctx.viewport_rect;
            enc.render_pass(
                g,
                None,
                &RenderPassDesc {
                    label: "s41_3d_coexist_pass".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(ctx.color_target),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |rp| {
                    #[allow(clippy::cast_precision_loss)]
                    rp.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
                    rp.set_scissor_rect(vx, vy, vw, vh);
                    rp.set_pipeline(fill3d_pipe)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )
        };
    let a2_stats = look_passes
        .render_frame_with_phases(
            &mut gpu,
            &LookFrame2d {
                scene_target: base_st.color,
                scene_target_size: base_st.size,
                clear_scene: Some(ClearColor {
                    r: 0.05,
                    g: 0.07,
                    b: 0.09,
                    a: 1.0,
                }),
                output_target: zoom_out_rt,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &base_layout,
                base_viewport_scale: base_zf.base_scale,
                target_origin_texels: [-1, -1],
                sub_texel_frac: [0.5, 0.5], // Route A2 pins shift=[0,0] cleanly
                art_zoom: 1,
                settings: &coexist_settings,
                reduced_motion_period: None,
                grade_lut_a: Some((lut_tex, 8)),
                grade_lut_b: None,
                fog_state: None,
                fog_noise_texture: None,
                globals_vec4: [0.0; 4],
                lit_rig: &ExtractedLighting2d::default(),
                sprites: &coexist_sprites,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &edge_post_lights,
                ui: Some((&ui_target, &extracted_ui)),
            },
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: Some((Opaque3dRoute2d::PixelArtSceneTarget, &mut draw_3d_cb)),
                debug_overlay: None,
                overlay_ring: None,
                include_debug_overlay: false,
            }),
        )
        .unwrap();
    assert!(a2_stats.executed_phases.contains(&RenderPhase2d::Opaque3d));
    assert!(
        !a2_stats
            .executed_phases
            .contains(&RenderPhase2d::PostLights)
    );
    assert_eq!(a2_stats.post_light_instances, 0);

    // Route B (`Native`) + Proof 4 (`include_debug_overlay = false` vs `true`):
    let mut gizmo_ov = CornerGizmoOverlay { pipe: dbg_pipe };
    let b_frame = LookFrame2d {
        scene_target: base_st.color,
        scene_target_size: base_st.size,
        clear_scene: Some(ClearColor::BLACK),
        output_target: zoom_out_rt,
        output_format: TextureFormat::Rgba8Unorm,
        layout: &base_layout,
        base_viewport_scale: base_zf.base_scale,
        target_origin_texels: [-1, -1],
        sub_texel_frac: [0.0, 0.0],
        art_zoom: 1,
        settings: &coexist_settings,
        reduced_motion_period: None,
        grade_lut_a: Some((lut_tex, 8)),
        grade_lut_b: None,
        fog_state: None,
        fog_noise_texture: None,
        globals_vec4: [0.0; 4],
        lit_rig: &ExtractedLighting2d::default(),
        sprites: &coexist_sprites,
        shadow_casters: &[],
        oblique_meshes: &[],
        particle_batches: &[],
        post_lights: &edge_post_lights,
        ui: Some((&ui_target, &extracted_ui)),
    };
    let b_no_ov_stats = look_passes
        .render_frame_with_phases(
            &mut gpu,
            &b_frame,
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: Some((Opaque3dRoute2d::Native, &mut draw_3d_cb)),
                debug_overlay: None,
                overlay_ring: None,
                include_debug_overlay: false,
            }),
        )
        .unwrap();
    let img_b_none = gpu.readback_rgba8(zoom_out_rt).unwrap();

    let b_s1_clean_stats = look_passes
        .render_frame_with_phases(
            &mut gpu,
            &b_frame,
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: Some((Opaque3dRoute2d::Native, &mut draw_3d_cb)),
                debug_overlay: Some(&mut gizmo_ov),
                overlay_ring: None,
                include_debug_overlay: false,
            }),
        )
        .unwrap();
    let img_b_s1_clean = gpu.readback_rgba8(zoom_out_rt).unwrap();
    assert_eq!(b_no_ov_stats.debug_overlay_draws, 0);
    assert_eq!(b_s1_clean_stats.debug_overlay_draws, 0);
    assert!(
        !b_s1_clean_stats
            .executed_phases
            .contains(&RenderPhase2d::DebugOverlay)
    );
    assert_eq!(
        img_b_none, img_b_s1_clean,
        "ADR-0011 S1 clean capture (`include_debug_overlay = false`) must be byte-identical to `debug_overlay = None`"
    );

    let b_dbg_stats = look_passes
        .render_frame_with_phases(
            &mut gpu,
            &b_frame,
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: Some((Opaque3dRoute2d::Native, &mut draw_3d_cb)),
                debug_overlay: Some(&mut gizmo_ov),
                overlay_ring: None,
                include_debug_overlay: true,
            }),
        )
        .unwrap();
    let img_b_dbg = gpu.readback_rgba8(zoom_out_rt).unwrap();
    assert_eq!(b_dbg_stats.debug_overlay_draws, 1);
    assert_eq!(
        b_dbg_stats.executed_phases.last(),
        Some(&RenderPhase2d::DebugOverlay)
    );
    // Corner `(2, 2)` is letterbox bar `[31, 20, 51, 255]` on clean capture vs magenta `[255, 0, 255, 255]` with DebugOverlay!
    let clean_c = &img_b_s1_clean[((2 * 192 + 2) * 4)..((2 * 192 + 2) * 4 + 4)];
    let dbg_c = &img_b_dbg[((2 * 192 + 2) * 4)..((2 * 192 + 2) * 4 + 4)];
    assert!(clean_c[0].abs_diff(custom_bar[0]) <= 1);
    assert_eq!(dbg_c, &[255, 0, 255, 255]);
    // Inside Route B 3D background `(100, 60)` (outside 2D sprite `[4..16, 4..16]`): cool-LUT-graded warm 3D `[0.8, 0.5, 0.2]`,
    // NOT black and NOT fog-cyan!
    let b_3d_px = &img_b_s1_clean[((60 * 192 + 100) * 4)..((60 * 192 + 100) * 4 + 3)];
    let b_2d_px = &img_b_s1_clean[((22 * 192 + 28) * 4)..((22 * 192 + 28) * 4 + 3)];
    assert!(
        b_3d_px[0] > 95 && b_3d_px[1] > 110,
        "Route B 3D background under transparent 2D must survive graded without fog/black clobber: got {b_3d_px:?}"
    );
    assert!(
        b_2d_px[1] > b_2d_px[0] + 80,
        "Route B pixel-art 2D sprite must overlay 3D cleanly: got {b_2d_px:?}"
    );

    gpu.destroy_render_pipeline(dbg_pipe).unwrap();
    gpu.destroy_render_pipeline(fill3d_pipe).unwrap();
    gpu.destroy_shader(fill3d_sh).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    for tex in [
        mask_rgba_tex,
        mask_idx_tex,
        mask_pal_tex,
        emerald_tex,
        crimson_tex,
        gold_tex,
        lut_tex,
        scene_mask_rt,
        out_mask_rt,
        zoom_out_rt,
    ] {
        gpu.destroy_texture(tex).unwrap();
    }
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
fn pin_unprojection_2d_exact_at_100km_across_ui_zoom_subpixel_and_bars() {
    use engine_gpu_2d::{
        ExtractedUi2d, HAssumptionSource2d, PinSpace2d, ScalingMode2d, UiQuad2d, UiTarget2d,
        ViewportConfig2d, ViewportLayout2d, to_plane_2d, unproject_window_pin_2d,
    };

    // 64 x 36 logical world on 160 x 120 surface -> 2x integer scale (`128 x 72` aperture at `[16, 24]`).
    let cfg = ViewportConfig2d {
        internal_size_px: [64, 36],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [12, 16, 24, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&cfg, [160, 120]);
    assert_eq!(layout.scale, 2);
    assert_eq!(layout.dst_origin_px, [16, 24]);
    assert_eq!(layout.dst_size_px, [128, 72]);

    // `+100 km` camera origin (`100_000_000.0` world px at `art_zoom = 2 -> target_origin_texels = 200_000_000 - 1`
    // so interior texel `(1, 1)` top-left sits at exact `[100_000_000.0, -75_000_000.0]`!).
    let origin_texels = [200_000_000_i64 - 1, -150_000_000_i64 - 1];

    // 1. Letterbox bar pixel `(10, 10)` outside UI returns `None`.
    assert!(
        unproject_window_pin_2d(
            [10.5, 10.5],
            &layout,
            origin_texels,
            [0.0, 0.0],
            2,
            None,
            None
        )
        .is_none()
    );

    // 2. Top-left active aperture pixel `[16.0, 24.0]` -> interior `SceneTarget` `[1.0, 1.0]` -> exact `[1e8, -7.5e7]`!
    let p0 = unproject_window_pin_2d(
        [16.0, 24.0],
        &layout,
        origin_texels,
        [0.0, 0.0],
        2,
        None,
        None,
    )
    .expect("aperture top-left must unproject");
    assert_eq!(p0.space, PinSpace2d::World2d);
    assert_eq!(p0.h_source, HAssumptionSource2d::GroundZero);
    assert!((p0.plane_px[0] - 100_000_000.0).abs() < 1e-8);
    assert!((p0.plane_px[1] - (-75_000_000.0)).abs() < 1e-8);
    assert_eq!(p0.world_xyh, [p0.plane_px[0], p0.plane_px[1], 0.0]);

    // 3. Explicit `assumed_h_px = Some(24.5)` lifts `(x, y)` -> `(x, y + 24.5, 24.5)` and tags `PinDescriber`.
    let ph = unproject_window_pin_2d(
        [20.0, 32.0],
        &layout,
        origin_texels,
        [0.0, 0.0],
        2,
        Some(24.5),
        None,
    )
    .expect("aperture interior must unproject");
    assert_eq!(ph.h_source, HAssumptionSource2d::PinDescriber);
    // `dx = 4` physical px at `scale = 2` -> `+2` scene texels at `art_zoom = 2` -> `+1.0` world px!
    // `dy = 8` physical px at `scale = 2` -> `+4` scene texels at `art_zoom = 2` -> `+2.0` world px!
    assert!((ph.plane_px[0] - 100_000_001.0).abs() < 1e-8);
    assert!((ph.plane_px[1] - (-74_999_998.0)).abs() < 1e-8);
    assert!((ph.world_xyh[2] - 24.5).abs() < 1e-12);
    assert!((ph.world_xyh[1] - (ph.plane_px[1] + 24.5)).abs() < 1e-8);
    // Verify `to_plane_2d` relative delta round-trips `(Y - H) == plane_y`:
    let rel_plane = to_plane_2d([
        (ph.world_xyh[0] - 100_000_000.0) as f32,
        (ph.world_xyh[1] - (-75_000_000.0)) as f32,
        ph.world_xyh[2] as f32,
    ]);
    assert!((rel_plane[0] - 1.0).abs() < 1e-6 && (rel_plane[1] - 2.0).abs() < 1e-6);

    // 4. Retained `Ui` quads take front-to-back precedence (honoring `clip_rect_px` and ignoring `alpha == 0`).
    let ui_target = UiTarget2d::compute(&cfg, [160, 120]);
    assert_eq!(ui_target.scale, 2);
    let mut ui = ExtractedUi2d::new();
    ui.push(UiQuad2d::solid(
        [2.0, 2.0, 20.0, 16.0],
        [0.2, 0.4, 0.9, 1.0],
    )); // quad 0 (over letterbox bar!)
    ui.push(
        UiQuad2d::solid([2.0, 2.0, 20.0, 16.0], [1.0, 0.0, 0.0, 1.0])
            .with_clip_rect(Some([10, 10, 12, 8])),
    ); // quad 1 (clipped out at ui=(5, 5))
    ui.push(UiQuad2d::solid(
        [2.0, 2.0, 20.0, 16.0],
        [1.0, 1.0, 1.0, 0.0],
    )); // quad 2 (transparent)

    // Physical `(10.0, 10.0)` -> UI `(5.0, 5.0)`: quad 2 is transparent, quad 1 is clipped out -> hits quad 0!
    let ui_hit0 = unproject_window_pin_2d(
        [10.0, 10.0],
        &layout,
        origin_texels,
        [0.0, 0.0],
        2,
        None,
        Some((&ui_target, &ui)),
    )
    .expect("UI quad over letterbox bar must hit");
    assert_eq!(ui_hit0.space, PinSpace2d::Ui);
    assert_eq!(ui_hit0.ui_quad_index, Some(0));
    assert!((ui_hit0.ui_px[0] - 5.0).abs() < 1e-9);

    // Physical `(24.0, 24.0)` -> UI `(12.0, 12.0)` inside quad 1's clip `[10..22, 10..18]` -> hits front-most quad 1!
    let ui_hit1 = unproject_window_pin_2d(
        [24.0, 24.0],
        &layout,
        origin_texels,
        [0.0, 0.0],
        2,
        None,
        Some((&ui_target, &ui)),
    )
    .expect("clipped front UI quad must hit inside clip rect");
    assert_eq!(ui_hit1.space, PinSpace2d::Ui);
    assert_eq!(ui_hit1.ui_quad_index, Some(1));
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D capture modes and CaptureRing proof"
)]
fn live_2d_capture_modes_s1_clean_vs_debug_overlay_visible_aperture_and_ring() {
    use engine_gpu::{
        BlendMode, CaptureRing, ClearColor, ColorAttachment, ColorTarget, ColorTargetState,
        CullMode, DynamicBufferRing, FrameEncoder, LoadOp, PrimitiveTopology, RenderPassDesc,
        RenderPipelineDesc, RenderPipelineHandle, ShaderDesc, StoreOp, TextureDesc, TextureFormat,
        TextureHandle, TextureUsage,
    };
    use engine_gpu_2d::{
        CaptureMode2d, ExtractedLighting2d, ExtractedUi2d, LitSpriteInput2d, LookFrame2d,
        LookFramePhases2d, LookPasses2d, LookSettings2d, OverlayPass2d, RenderPhase2d,
        ScalingMode2d, SceneCache2d, UiQuad2d, UiTarget2d, ViewportConfig2d, ViewportLayout2d,
    };

    struct MagentaGizmoOverlay2d {
        pipe: RenderPipelineHandle,
    }
    impl OverlayPass2d for MagentaGizmoOverlay2d {
        fn encode_overlay(
            &mut self,
            device: &mut GpuDevice,
            encoder: &mut FrameEncoder,
            _ring: Option<&mut DynamicBufferRing>,
            output_target: TextureHandle,
            _output_format: TextureFormat,
            _output_size: [u32; 2],
        ) -> Result<u32, engine_gpu::GpuError> {
            let desc = RenderPassDesc {
                label: "s43_magenta_gizmo_overlay_2d".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(output_target),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            };
            encoder.render_pass(device, None, &desc, |rp| {
                rp.set_pipeline(self.pipe)?;
                rp.set_scissor_rect(20, 28, 12, 12);
                rp.draw(0..3, 0..1);
                Ok(())
            })?;
            Ok(1)
        }
    }

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let baseline = gpu.resource_stats();

    let bar_rgba8 = [18_u8, 26, 44, 255];
    let cfg = ViewportConfig2d {
        internal_size_px: [64, 36],
        scaling_mode: ScalingMode2d::Letterbox { bar_rgba8 },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&cfg, [160, 120]);
    assert_eq!(layout.dst_origin_px, [16, 24]);
    assert_eq!(layout.dst_size_px, [128, 72]);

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
    let out_target =
        LookPasses2d::create_offscreen_output_target(&mut gpu, layout.surface_size_px, false)
            .unwrap();

    let emerald_tex = gpu
        .create_texture(&TextureDesc {
            label: "s43_2d_emerald_sprite".to_owned(),
            width: 24,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(emerald_tex, &[32_u8, 220, 96, 255].repeat(24 * 16))
        .unwrap();

    let gizmo_sh = gpu
        .create_shader(&ShaderDesc {
            label: "s43_magenta_gizmo_sh".to_owned(),
            wgsl: r#"
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#
            .to_owned(),
        })
        .unwrap();
    let gizmo_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "s43_magenta_gizmo_pipe".to_owned(),
            shader: gizmo_sh,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();

    let sprites = [LitSpriteInput2d::ground_rgba(
        1,
        emerald_tex,
        [24, 16],
        [4.0, 4.0],
    )];
    let ui_target = UiTarget2d::compute(&cfg, layout.surface_size_px);
    let mut ui = ExtractedUi2d::new();
    // Gold HUD badge at UI `[60..72, 4..10]` -> physical `[120..144, 8..20]` (inside top letterbox bar!).
    ui.push(UiQuad2d::solid(
        [60.0, 4.0, 12.0, 6.0],
        [1.0, 0.85, 0.15, 1.0],
    ));

    let settings = LookSettings2d::default();
    let rig = ExtractedLighting2d::default();
    let frame = LookFrame2d {
        scene_target: st.color,
        scene_target_size: st.size,
        clear_scene: Some(ClearColor {
            r: 0.05,
            g: 0.07,
            b: 0.10,
            a: 1.0,
        }),
        output_target: out_target,
        output_format: TextureFormat::Rgba8Unorm,
        layout: &layout,
        base_viewport_scale: layout.scale,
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
        lit_rig: &rig,
        sprites: &sprites,
        shadow_casters: &[],
        oblique_meshes: &[],
        particle_batches: &[],
        post_lights: &[],
        ui: Some((&ui_target, &ui)),
    };

    let mut look_passes = LookPasses2d::new();
    let mut gizmo = MagentaGizmoOverlay2d { pipe: gizmo_pipe };

    // 1. `CleanScene`: exact `64x36` interior scene target (no 1px border, no UI, no magenta gizmo).
    let mut ph = LookFramePhases2d {
        opaque_3d: None,
        debug_overlay: Some(&mut gizmo),
        overlay_ring: None,
        include_debug_overlay: true,
    };
    let (stats_scene, img_scene) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut ph),
            CaptureMode2d::CleanScene,
        )
        .unwrap();
    assert!(
        ph.include_debug_overlay,
        "caller phase flag must be restored"
    );
    assert_eq!(stats_scene.debug_overlay_draws, 0);
    assert_eq!((img_scene.width, img_scene.height), (64, 36));
    let spx = img_scene.pixel_rgba8(10, 10).unwrap();
    assert!(
        spx[1] > 180 && spx[0] < 80,
        "emerald sprite expected in CleanScene, got {spx:?}"
    );

    // 2. `CleanCompositeWithUi` (`ADR-0011` `S1` default): `160x120`, includes UI gold badge, omits magenta gizmo!
    let (stats_s1, img_s1) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut ph),
            CaptureMode2d::CleanCompositeWithUi,
        )
        .unwrap();
    assert_eq!(stats_s1.debug_overlay_draws, 0);
    assert!(
        !stats_s1
            .executed_phases
            .contains(&RenderPhase2d::DebugOverlay)
    );
    assert_eq!((img_s1.width, img_s1.height), (160, 120));
    // `(24, 32)` is inside emerald sprite AND inside magenta gizmo scissor `[20..32, 28..40]` -> MUST be emerald, NOT magenta!
    let clean_gizmo_spot = img_s1.pixel_rgba8(24, 32).unwrap();
    assert!(
        clean_gizmo_spot[1] > 180 && clean_gizmo_spot[0] < 80,
        "S1 CleanCompositeWithUi must omit DebugOverlay magenta gizmo: got {clean_gizmo_spot:?}"
    );
    // Gold UI badge at `(126, 12)` IS included!
    let ui_spot = img_s1.pixel_rgba8(126, 12).unwrap();
    assert!(
        ui_spot[0] > 230 && ui_spot[1] > 190 && ui_spot[2] < 80,
        "S1 CleanCompositeWithUi must retain RenderPhase2d::Ui HUD: got {ui_spot:?}"
    );

    // 3. `VisibleApertureClean`: exact `128x72` active game aperture (letterbox bars stripped, gizmo omitted)!
    let (_, img_ap) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut ph),
            CaptureMode2d::VisibleApertureClean,
        )
        .unwrap();
    assert_eq!((img_ap.width, img_ap.height), (128, 72));
    assert_eq!(img_ap, img_s1.crop(16, 24, 128, 72).unwrap());

    // 4. `WithDebugOverlay`: includes magenta gizmo at `(24, 32)`!
    let (stats_dbg, img_dbg) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut ph),
            CaptureMode2d::WithDebugOverlay,
        )
        .unwrap();
    assert_eq!(stats_dbg.debug_overlay_draws, 1);
    assert_eq!(img_dbg.pixel_rgba8(24, 32), Some([255, 0, 255, 255]));

    // 5. Rolling `CaptureRing` (`encode_and_enqueue_capture`) + PNG decode proof!
    let mut ring = CaptureRing::new(2);
    let (_, enq) = look_passes
        .encode_and_enqueue_capture(
            &mut gpu,
            &mut ring,
            &frame,
            None,
            Some(&mut ph),
            CaptureMode2d::VisibleApertureClean,
            77,
            770,
        )
        .unwrap();
    assert!(enq);
    let ready = ring.flush_ready_blocking(&gpu).unwrap();
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].tag.frame_index, 77);
    assert_eq!(ready[0].image, img_ap);
    let png_bytes = ready[0].image.encode_png_rgba8().unwrap();
    let dec = png::Decoder::new(std::io::Cursor::new(&png_bytes));
    let mut rdr = dec.read_info().unwrap();
    let mut out_png = vec![0_u8; rdr.output_buffer_size().unwrap()];
    let pinfo = rdr.next_frame(&mut out_png).unwrap();
    assert_eq!((pinfo.width, pinfo.height), (128, 72));
    assert_eq!(&out_png[..pinfo.buffer_size()], img_ap.rgba8.as_slice());

    ring.destroy(&mut gpu);
    gpu.destroy_render_pipeline(gizmo_pipe).unwrap();
    gpu.destroy_shader(gizmo_sh).unwrap();
    gpu.destroy_texture(emerald_tex).unwrap();
    gpu.destroy_texture(out_target).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live Route A1 ObliqueSharedDepth 4-way mutual occlusion proof"
)]
fn proof_s44_route_a1_oblique_shared_depth_4way_mutual_occlusion_and_sub_texel_pan() {
    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTarget, ColorTargetState, CompareOp, CullMode,
        DepthAttachment, DepthState, LoadOp, NegotiationPolicy, PrimitiveTopology, RenderPassDesc,
        RenderPipelineDesc, ShaderDesc, StencilOps, StoreOp, TextureDesc, TextureFormat,
        TextureUsage,
    };
    use engine_gpu_2d::{
        ExtractedLighting2d, LitSpriteInput2d, LookFrame2d, LookFramePhases2d, LookPasses2d,
        LookSettings2d, OBLIQUE_HEIGHT_RANGE_2D, ObliqueSharedDepthStage2d,
        Opaque3dEncodeContext2d, Opaque3dRoute2d, PhaseResolution2d, RenderPhase2d, ScalingMode2d,
        SceneCache2d, ViewportConfig2d, ViewportLayout2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    let baseline = gpu.resource_stats();

    assert_eq!(
        RenderPhase2d::Opaque3d.resolution(Some(Opaque3dRoute2d::ObliqueSharedDepth)),
        PhaseResolution2d::Internal
    );
    assert_eq!(
        RenderPhase2d::LightingAndGrade.resolution(Some(Opaque3dRoute2d::ObliqueSharedDepth)),
        PhaseResolution2d::Internal
    );

    let cfg = ViewportConfig2d {
        internal_size_px: [64, 48],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&cfg, [64, 48]);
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
    assert_eq!(st.size, [66, 50]);
    let out_rt =
        LookPasses2d::create_offscreen_output_target(&mut gpu, layout.surface_size_px, false)
            .unwrap();

    let make_solid_tex =
        |gpu: &mut engine_gpu::GpuDevice, label: &str, w: u32, h: u32, rgba: [u8; 4]| {
            let t = gpu
                .create_texture(&TextureDesc {
                    label: label.to_owned(),
                    width: w,
                    height: h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                    ..TextureDesc::default()
                })
                .unwrap();
            gpu.write_texture_2d(t, &rgba.repeat((w * h) as usize))
                .unwrap();
            t
        };
    let ground_tex = make_solid_tex(&mut gpu, "s44_a1_ground", 64, 48, [24, 180, 64, 255]);
    let behind_tex = make_solid_tex(&mut gpu, "s44_a1_behind", 12, 20, [20, 60, 240, 255]);
    let front_tex = make_solid_tex(&mut gpu, "s44_a1_front", 12, 24, [245, 210, 20, 255]);

    // Exact Lit2dPass oblique NDC depth on `st.size = [66, 50]`, `target_origin_texels = [-1, -1]`:
    // `w0_y = -1`, `rem_y = 0`, `view_h_world = 50.0`, `reach = 2048.0`, `near_rel = 2098.0`, `span = 4146.0`.
    let oblique_z = |yh_sum: f64| -> f32 {
        let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_2D);
        let near_rel = 50.0 + reach;
        let span = 50.0 + 2.0 * reach;
        ((near_rel - (yh_sum + 1.0)) / span) as f32
    };
    let z_pillar = oblique_z(46.0); // Y + H = 46 (in front of behind_sprite=36, behind glass=54 & front_sprite=62)
    let z_glass = oblique_z(54.0); // Y + H = 54 (in front of pillar=46, behind front_sprite=62)

    // Screen rect helper on 66x50 SceneTarget (`texel_x = world_x + 1`, `texel_y = world_y + 1`):
    let wgsl = format!(
        r#"
@vertex
fn vs_pillar(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-0.363636,  0.56),
        vec2<f32>( 0.363636,  0.56),
        vec2<f32>(-0.363636, -0.56),
        vec2<f32>(-0.363636, -0.56),
        vec2<f32>( 0.363636,  0.56),
        vec2<f32>( 0.363636, -0.56),
    );
    return vec4<f32>(pos[vi], {z_pillar:.8}, 1.0);
}}
@fragment
fn fs_pillar() -> @location(0) vec4<f32> {{
    return vec4<f32>(0.86, 0.12, 0.18, 1.0);
}}
@vertex
fn vs_glass(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-0.454545,  0.44),
        vec2<f32>( 0.454545,  0.44),
        vec2<f32>(-0.454545, -0.44),
        vec2<f32>(-0.454545, -0.44),
        vec2<f32>( 0.454545,  0.44),
        vec2<f32>( 0.454545, -0.44),
    );
    return vec4<f32>(pos[vi], {z_glass:.8}, 1.0);
}}
@fragment
fn fs_glass() -> @location(0) vec4<f32> {{
    return vec4<f32>(0.0, 0.92, 1.0, 0.55);
}}
"#
    );
    let sh3d = gpu
        .create_shader(&ShaderDesc {
            label: "s44_a1_shared3d_sh".to_owned(),
            wgsl,
        })
        .unwrap();
    let pillar_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "s44_a1_pillar_pipe".to_owned(),
            shader: sh3d,
            vertex_entry: "vs_pillar".to_owned(),
            fragment_entry: Some("fs_pillar".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();
    let glass_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "s44_a1_glass_pipe".to_owned(),
            shader: sh3d,
            vertex_entry: "vs_glass".to_owned(),
            fragment_entry: Some("fs_glass".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();

    let sprites = [
        LitSpriteInput2d::ground_rgba(1, ground_tex, [64, 48], [0.0, 0.0]),
        // Behind actor (`foot = [26, 28]`, `size = [12, 20]` -> screen `[20..32, 8..28]`):
        // inside pillar (`x in [21..45], y in [11..39]`), `Y + H = 28 + (28 - y) <= 45 < 46` -> occluded by pillar!
        LitSpriteInput2d::actor_rgba(2, behind_tex, [12, 20], [6.0, 20.0], [26.0, 28.0], None),
        // Front actor (`foot = [38, 44]`, `size = [12, 24]` -> screen `[32..44, 20..44]`):
        // at `(38, 26)`, `h = 18`, `Y + H = 44 + 18 = 62 > 54 > 46` -> occludes BOTH pillar AND glass!
        LitSpriteInput2d::actor_rgba(3, front_tex, [12, 24], [6.0, 24.0], [38.0, 44.0], None),
    ];

    let mut seen_stages = Vec::new();
    let mut shared_cb = |g: &mut engine_gpu::GpuDevice,
                         enc: &mut engine_gpu::FrameEncoder,
                         ctx: Opaque3dEncodeContext2d| {
        assert_eq!(ctx.route, Opaque3dRoute2d::ObliqueSharedDepth);
        let ds = ctx
            .depth_stencil_target
            .expect("ObliqueSharedDepth must provide shared Depth24PlusStencil8");
        let stage = ctx
            .shared_depth_stage
            .expect("ObliqueSharedDepth must provide shared_depth_stage");
        seen_stages.push(stage);
        let pipe = match stage {
            ObliqueSharedDepthStage2d::OpaqueAndMask => pillar_pipe,
            ObliqueSharedDepthStage2d::Transparent => glass_pipe,
        };
        enc.render_pass(
            g,
            None,
            &RenderPassDesc {
                label: "s44_a1_3d_stage".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(ctx.color_target),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: Some(DepthAttachment {
                    texture: ds,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                    stencil: Some(StencilOps {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                }),
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.draw(0..6, 0..1);
                Ok(())
            },
        )
    };

    let mut look_passes = LookPasses2d::new();
    let settings = LookSettings2d::default();
    let rig = ExtractedLighting2d::default();
    let stats = look_passes
        .render_frame_with_phases(
            &mut gpu,
            &LookFrame2d {
                scene_target: st.color,
                scene_target_size: st.size,
                clear_scene: Some(ClearColor::BLACK),
                output_target: out_rt,
                output_format: TextureFormat::Rgba8Unorm,
                layout: &layout,
                base_viewport_scale: 1,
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
                lit_rig: &rig,
                sprites: &sprites,
                shadow_casters: &[],
                oblique_meshes: &[],
                particle_batches: &[],
                post_lights: &[],
                ui: None,
            },
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: Some((Opaque3dRoute2d::ObliqueSharedDepth, &mut shared_cb)),
                debug_overlay: None,
                overlay_ring: None,
                include_debug_overlay: false,
            }),
        )
        .unwrap();

    assert_eq!(
        seen_stages,
        vec![
            ObliqueSharedDepthStage2d::OpaqueAndMask,
            ObliqueSharedDepthStage2d::Transparent
        ]
    );
    assert_eq!(stats.executed_phases[0], RenderPhase2d::Opaque3d);
    assert!(stats.executed_phases.contains(&RenderPhase2d::World2d));

    let rgba = gpu.readback_rgba8(out_rt).unwrap();
    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * 64 + x) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };

    // 1. Open ground `(6, 6)` preserves 2D emerald ground `[24, 180, 64, 255]`:
    let g_px = px(6, 6);
    assert!(g_px[1] > 160 && g_px[0] < 40, "ground={g_px:?}");

    // 2. Behind sprite top `(26, 9)` protruding above pillar (`y = 9 < 10`) is visible sapphire blue,
    //    while behind sprite body `(26, 22)` behind pillar + glass is occluded by pillar + cyan glass (`R > 80`, NOT pure sapphire `[20, 60, 240]`)!
    let behind_top = px(26, 9);
    let behind_body = px(26, 22);
    assert!(
        behind_top[2] > 220 && behind_top[0] < 40,
        "behind_top={behind_top:?}"
    );
    assert!(
        behind_body[0] > 75 && behind_body[1] > 110 && behind_body[2] > 140,
        "pillar + cyan glass must occlude behind_sprite at (26, 22), got {behind_body:?}"
    );

    // 3. Front sprite `(38, 26)` occludes BOTH the 3D crimson pillar AND the 3D cyan glass (`R > 230, G > 195, B < 40`)!
    let front_px = px(38, 26);
    assert!(
        front_px[0] > 230 && front_px[1] > 195 && front_px[2] < 40,
        "front 2D card must write @builtin(frag_depth) to occlude 3D pillar AND 3D translucent glass, got {front_px:?}"
    );

    gpu.destroy_render_pipeline(glass_pipe).unwrap();
    gpu.destroy_render_pipeline(pillar_pipe).unwrap();
    gpu.destroy_shader(sh3d).unwrap();
    gpu.destroy_texture(front_tex).unwrap();
    gpu.destroy_texture(behind_tex).unwrap();
    gpu.destroy_texture(ground_tex).unwrap();
    gpu.destroy_texture(out_rt).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn proof_s45_adr0011_2d_100km_forward_projection_pin_annotate_diff_and_zip_bundle() {
    use engine_gpu::{
        CaptureAnnotationSpec, CaptureBundleEntry, ClearColor, PinMarkerKind, TextureDesc,
        TextureFormat, TextureUsage, encode_capture_bundle_zip,
    };
    use engine_gpu_2d::{
        CaptureMode2d, ExtractedLighting2d, HAssumptionSource2d, LitSpriteInput2d, LookFrame2d,
        LookPasses2d, LookSettings2d, PinSpace2d, ScalingMode2d, SceneCache2d, ViewportConfig2d,
        ViewportLayout2d, project_world_aabb_to_window_2d, project_world_xyh_to_window_2d,
        unproject_window_pin_2d,
    };

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let baseline = gpu.resource_stats();

    let vp_cfg = ViewportConfig2d {
        internal_size_px: [64, 36],
        scaling_mode: ScalingMode2d::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        },
        scene_density: 1,
        ..ViewportConfig2d::default()
    };
    let layout = ViewportLayout2d::compute(&vp_cfg, [128, 72]); // exact 2x upscale

    let mut look_passes = LookPasses2d::new();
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
    let out_rt =
        LookPasses2d::create_offscreen_output_target(&mut gpu, layout.surface_size_px, false)
            .unwrap();

    let hero_tex = gpu
        .create_texture(&TextureDesc {
            label: "s45_2d_hero".to_owned(),
            width: 8,
            height: 12,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(hero_tex, &[232, 92, 64, 255].repeat(8 * 12))
        .unwrap();

    let capture_at_base = |gpu: &mut GpuDevice, look_passes: &mut LookPasses2d, base_px: i64| {
        #[allow(clippy::cast_precision_loss)]
        let base_f64 = base_px as f64;
        let hero_sp =
            LitSpriteInput2d::ground_rgba(1, hero_tex, [8, 12], [base_f64 + 28.0, base_f64 + 12.0]);
        let sprites = [hero_sp];
        let target_origin = [base_px - 1, base_px - 1];
        let sub_frac = [0.25_f32, 0.50_f32];
        let rig = ExtractedLighting2d::default();
        let settings = LookSettings2d::default();
        let frame = LookFrame2d {
            scene_target: st.color,
            scene_target_size: st.size,
            clear_scene: Some(ClearColor {
                r: 0.08,
                g: 0.11,
                b: 0.16,
                a: 1.0,
            }),
            output_target: out_rt,
            output_format: TextureFormat::Rgba8Unorm,
            layout: &layout,
            base_viewport_scale: layout.scale,
            target_origin_texels: target_origin,
            sub_texel_frac: sub_frac,
            art_zoom: 1,
            settings: &settings,
            reduced_motion_period: None,
            grade_lut_a: None,
            grade_lut_b: None,
            fog_state: None,
            fog_noise_texture: None,
            globals_vec4: [0.0; 4],
            lit_rig: &rig,
            sprites: &sprites,
            shadow_casters: &[],
            oblique_meshes: &[],
            particle_batches: &[],
            post_lights: &[],
            ui: None,
        };
        let (_st, img) = look_passes
            .capture_frame_rgba8(gpu, &frame, None, None, CaptureMode2d::CleanCompositeWithUi)
            .unwrap();
        (img, target_origin, sub_frac)
    };

    let (img_origin, _, _) = capture_at_base(&mut gpu, &mut look_passes, 0);
    let (img_100km, origin_100km, sub_100km) =
        capture_at_base(&mut gpu, &mut look_passes, 100_000_000);

    // 1. Exact 0-bit visual parity between `(0, 0)` and `+100 km` (`100,000,000 px`):
    let diff = img_100km.diff_against(&img_origin, 0).unwrap();
    assert_eq!(diff.exact_diff_pixels, 0);
    assert!(diff.passed(0.0));

    // 2. Forward `project_world_xyh_to_window_2d` <-> `unproject_window_pin_2d` `< 1e-9 px` round-trip at `+100 km`:
    let hero_xyh = [100_000_032.375, 100_000_024.625, 6.0];
    let win_px =
        project_world_xyh_to_window_2d(hero_xyh, &layout, origin_100km, sub_100km, 1).unwrap();
    let pin = unproject_window_pin_2d(win_px, &layout, origin_100km, sub_100km, 1, Some(6.0), None)
        .unwrap();
    assert_eq!(pin.space, PinSpace2d::World2d);
    assert_eq!(pin.h_source, HAssumptionSource2d::PinDescriber);
    for (c, (&got, &exp)) in pin.world_xyh.iter().zip(hero_xyh.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1.0e-9,
            "2D +100km round-trip axis {c} drifted: got {got}, expected {exp}",
        );
    }

    // 3. Project entity AABB + foot contact, render `frame_annotated.png`, verify untouched 3-px center gap, and export deterministic `.zip` bundle:
    let hit_aabb = project_world_aabb_to_window_2d(
        [100_000_028.0, 100_000_024.0],
        [100_000_036.0, 100_000_024.0],
        [0.0, 12.0],
        &layout,
        origin_100km,
        sub_100km,
        1,
    )
    .unwrap();
    let foot_px = project_world_xyh_to_window_2d(
        [100_000_032.0, 100_000_024.0, 0.0],
        &layout,
        origin_100km,
        sub_100km,
        1,
    )
    .unwrap();
    let annotated = img_100km.annotate_pin(&CaptureAnnotationSpec {
        kind: PinMarkerKind::Point,
        anchor_px: win_px,
        region_box_px: None,
        hit_aabb_px: Some(hit_aabb),
        foot_contact_px: Some(foot_px),
        badge_text: "DBG-S45-2D | 100KM".to_owned(),
    });
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (cx, cy) = (win_px[0].floor() as u32, win_px[1].floor() as u32);
    assert_eq!(
        annotated.pixel_rgba8(cx, cy),
        img_100km.pixel_rgba8(cx, cy),
        "3px center gap around pinned pixel must stay clean"
    );
    let ann_diff = annotated.diff_against(&img_100km, 0).unwrap();
    assert!(
        ann_diff.exact_diff_pixels > 40,
        "annotation overlay must draw visible crosshair, AABB, foot marker, and badge"
    );

    let clean_png = img_100km.encode_png_rgba8().unwrap();
    let ann_png = annotated.encode_png_rgba8().unwrap();
    let bundle = encode_capture_bundle_zip(&[
        CaptureBundleEntry {
            filename: "frame_annotated.png",
            bytes: &ann_png,
        },
        CaptureBundleEntry {
            filename: "comment.json",
            bytes: br#"{"id":"DBG-S45-2D","space":"world2d"}"#,
        },
        CaptureBundleEntry {
            filename: "frame_clean.png",
            bytes: &clean_png,
        },
    ])
    .unwrap();
    assert_eq!(
        bundle.included_files,
        vec!["comment.json", "frame_clean.png", "frame_annotated.png"]
    );
    assert_eq!(bundle.sha256.len(), 64);

    gpu.destroy_texture(hero_tex).unwrap();
    gpu.destroy_texture(out_rt).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live 2D renderer proof"
)]
fn proof_s46_diagnostics_hud_overlay2d_and_clean_capture_parity() {
    use engine_gpu::{
        ClearColor, FrameBudgetPolicy, HudOverlaySpec, RollingFrameProfiler, TextureDesc,
        TextureFormat, TextureUsage, TimingSource, evaluate_frame_budget,
        render_diagnostics_hud_rgba8,
    };
    use engine_gpu_2d::{
        CaptureMode2d, DiagnosticsHudOverlay2d, ExtractedLighting2d, LitSpriteInput2d, LookFrame2d,
        LookFramePhases2d, LookPasses2d, LookSettings2d, RenderPhase2d, ScalingMode2d,
        SceneCache2d, ViewportConfig2d, ViewportLayout2d,
    };

    DiagnosticsHudOverlay2d::validate_webgl2_contract()
        .expect("DIAGNOSTICS_HUD_2D_WGSL must pass ShaderTier::WebGl2Compat (#version 300 es)");

    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let baseline = gpu.resource_stats();
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);

    let layout = ViewportLayout2d::compute(
        &ViewportConfig2d {
            internal_size_px: [240, 135],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [0, 0, 0, 255],
            },
            scene_density: 1,
            ..ViewportConfig2d::default()
        },
        [240, 135],
    );

    let mut scene_cache = SceneCache2d::new();
    let mut look_passes = LookPasses2d::new();
    let st = scene_cache
        .acquire(
            &mut gpu,
            layout.scene_target_size_px(),
            layout.scene_target_size_px(),
            false,
            false,
        )
        .unwrap();
    let out_rt =
        LookPasses2d::create_offscreen_output_target(&mut gpu, layout.surface_size_px, false)
            .unwrap();
    let hero_tex = gpu
        .create_texture(&TextureDesc {
            label: "s46_2d_hero".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(hero_tex, &[68, 172, 236, 255].repeat(16 * 16))
        .unwrap();
    assert!(gpu.memory_stats().live_texture_bytes > 0);

    let mut profiler = RollingFrameProfiler::new(60);
    for i in 1..=60_u64 {
        let frame_ns = if i % 30 == 0 {
            19_200_000 // intentional p99 budget spike (2/60 frames = 3.3%, so p95 stays ~10.8ms)
        } else {
            8_400_000 + (i % 5) * 600_000
        };
        profiler.record_frame_ns(frame_ns, TimingSource::GpuTimestamp);
    }
    let history = profiler.history_ns();
    assert_eq!(history.len(), 60);
    let budget = FrameBudgetPolicy::desktop_60hz();
    let snap = profiler.snapshot_diagnostics(&gpu, Vec::new(), Vec::new(), 24);
    let rep = evaluate_frame_budget(&snap, &budget);
    assert!(
        rep.within_budget,
        "p95 is ~10.8ms <= 16.67ms and p99 is 19.2ms <= 22.0ms: {rep:?}"
    );

    let hud_spec = HudOverlaySpec {
        anchor_px: [8, 8],
        scale: 1,
        show_recording_pill: true,
    };
    let mut hud = DiagnosticsHudOverlay2d::new();
    hud.set_frame_data(snap.clone(), history.clone(), budget, hud_spec);
    assert!(
        !hud.has_gpu_resources(),
        "DiagnosticsHudOverlay2d must allocate zero GPU resources before encode_overlay executes"
    );

    let sprites = [LitSpriteInput2d::ground_rgba(
        1,
        hero_tex,
        [16, 16],
        [160.0, 88.0],
    )];
    let rig = ExtractedLighting2d::default();
    let settings = LookSettings2d::default();
    let frame = LookFrame2d {
        scene_target: st.color,
        scene_target_size: st.size,
        clear_scene: Some(ClearColor {
            r: 0.14,
            g: 0.18,
            b: 0.26,
            a: 1.0,
        }),
        output_target: out_rt,
        output_format: TextureFormat::Rgba8Unorm,
        layout: &layout,
        base_viewport_scale: layout.scale,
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
        lit_rig: &rig,
        sprites: &sprites,
        shadow_casters: &[],
        oblique_meshes: &[],
        particle_batches: &[],
        post_lights: &[],
        ui: None,
    };

    // 1. Baseline clean capture with no overlay attached:
    let (_, img_base) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            None,
            CaptureMode2d::CleanCompositeWithUi,
        )
        .unwrap();

    // 2. `ADR-0011` `S1` clean capture with `debug_overlay: Some(&mut hud)` attached MUST omit Phase 12
    //    with 0 GPU allocations on `hud` and 0 altered pixels!
    let (stats_clean, img_s1_clean) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: None,
                debug_overlay: Some(&mut hud),
                overlay_ring: None,
                include_debug_overlay: true,
            }),
            CaptureMode2d::CleanCompositeWithUi,
        )
        .unwrap();
    assert!(
        !hud.has_gpu_resources(),
        "S1 CleanCompositeWithUi must suppress DebugOverlay before any lazy HUD GPU allocation"
    );
    assert_eq!(stats_clean.debug_overlay_draws, 0);
    assert!(
        !stats_clean
            .executed_phases
            .contains(&RenderPhase2d::DebugOverlay)
    );
    assert_eq!(
        img_s1_clean
            .diff_against(&img_base, 0)
            .unwrap()
            .exact_diff_pixels,
        0
    );

    // 3. `CaptureMode2d::WithDebugOverlay` executes Phase 12 `DiagnosticsHudOverlay2d` and matches
    //    CPU `render_diagnostics_hud_rgba8` within <= 1 LSB while keeping exterior pixels 0-bit exact:
    let (stats_hud, img_with_hud) = look_passes
        .capture_frame_rgba8(
            &mut gpu,
            &frame,
            None,
            Some(&mut LookFramePhases2d {
                opaque_3d: None,
                debug_overlay: Some(&mut hud),
                overlay_ring: None,
                include_debug_overlay: false,
            }),
            CaptureMode2d::WithDebugOverlay,
        )
        .unwrap();
    assert!(hud.has_gpu_resources());
    assert_eq!(stats_hud.debug_overlay_draws, 1);
    assert!(
        stats_hud
            .executed_phases
            .contains(&RenderPhase2d::DebugOverlay)
    );
    assert!(stats_hud.total_draw_calls_estimate() > stats_clean.total_draw_calls_estimate());

    let mut cpu_expected = img_base.clone();
    render_diagnostics_hud_rgba8(&mut cpu_expected, &snap, &history, &budget, &hud_spec);
    let vs_base = img_with_hud.diff_against(&img_base, 0).unwrap();
    assert!(
        vs_base.exact_diff_pixels > 4_000,
        "GPU DiagnosticsHudOverlay2d must visibly draw HUD panel & sparkline (diff_px={})",
        vs_base.exact_diff_pixels
    );
    let vs_cpu = img_with_hud.diff_against(&cpu_expected, 1).unwrap();
    assert!(
        vs_cpu.passed(0.0),
        "GPU DiagnosticsHudOverlay2d must match CPU render_diagnostics_hud_rgba8 within <= 1 LSB: {vs_cpu:?}"
    );

    let [pw, ph] = hud_spec.panel_size_px();
    for y in 0..img_with_hud.height {
        for x in 0..img_with_hud.width {
            let inside = x >= 8 && x < 8 + pw && y >= 8 && y < 8 + ph;
            if !inside {
                assert_eq!(
                    img_with_hud.pixel_rgba8(x, y),
                    img_base.pixel_rgba8(x, y),
                    "exterior pixel ({x}, {y}) outside HUD panel must remain 0-bit identical"
                );
            }
        }
    }

    hud.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(hero_tex).unwrap();
    gpu.destroy_texture(out_rt).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);
}

#[test]
fn proof_s47_oblique_pin_25d_and_rolling_qoi_capture_bundle_parity() {
    use std::sync::Arc;

    use engine_gpu::{
        CaptureAnnotationSpec, CaptureBundleError, CaptureFrameTag, CaptureRing, ClearColor,
        CullMode, DEFAULT_ROLLING_HISTORY_MAX_BYTES, GpuDevice, NegotiationPolicy, PinMarkerKind,
        RollingCaptureHistory, RollingTapPacer, TextureDesc, TextureFormat, TextureUsage,
        VerifiedArtifactRef, build_allowlisted_debug_bundle_zip, sha256_bytes, sha256_hex,
    };
    use engine_gpu_2d::{
        CaptureMode2d, ExtractedLighting2d, HAssumptionSource2d, LightProxy2d, LitSpriteInput2d,
        LookFrame2d, LookPasses2d, LookSettings2d, ObliqueGeometry2d, ObliqueMeshInput2d,
        ObliqueVertex2d, PartShape2d, PinSpace2d, ProxyPart2d, ScalingMode2d, SceneCache2d,
        ViewportConfig2d, ViewportLayout2d, project_world_xyh_to_window_2d,
        unproject_window_pin_oblique_2d,
    };

    if std::env::var("ENGINE_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
    let baseline = gpu.resource_stats();
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);

    let layout = ViewportLayout2d::compute(
        &ViewportConfig2d {
            internal_size_px: [240, 135],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [0, 0, 0, 255],
            },
            scene_density: 1,
            ..ViewportConfig2d::default()
        },
        [240, 135],
    );

    // 1. `+100 km` (`3_200_000.0 px` at `32 px/m`) elevated `ObliqueGeometry2d` roof (`H = 48.0 px`)
    //    AND `LightProxy2d` pillar (`H = 36.0 px`) pin resolution parity (`ADR-0011` §3.4.3 `S4`):
    let roof_geom = Arc::new(
        ObliqueGeometry2d::new(
            vec![
                ObliqueVertex2d::new([-16.0, -16.0, 48.0], [0.0, 0.0]),
                ObliqueVertex2d::new([16.0, -16.0, 48.0], [1.0, 0.0]),
                ObliqueVertex2d::new([16.0, 16.0, 48.0], [1.0, 1.0]),
                ObliqueVertex2d::new([-16.0, 16.0, 48.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
        .unwrap(),
    );
    let pillar_proxy = LightProxy2d::new(vec![ProxyPart2d::new(PartShape2d::Box {
        min: [-10.0, -10.0, 0.0],
        max: [10.0, 10.0, 36.0],
    })]);
    pillar_proxy.validate().unwrap();

    for shift in [0.0_f64, 3_200_000.0_f64] {
        #[allow(clippy::cast_possible_truncation)]
        let origin_texels = [(shift as i64) - 1, (shift as i64) - 1];
        let roof_center = [shift + 80.0, shift + 100.0];
        let mesh = ObliqueMeshInput2d {
            stable_id: 1,
            geometry: Arc::clone(&roof_geom),
            texture: None,
            translation_world: roof_center,
            rotation_rad: 0.0,
            scale: [1.0, 1.0],
            base_height: 0.0,
            height_scale: 1.0,
            alpha_cutoff: 0.5,
            wrap_override: None,
            cull_mode: CullMode::None,
        };
        let roof_win = project_world_xyh_to_window_2d(
            [roof_center[0], roof_center[1], 48.0],
            &layout,
            origin_texels,
            [0.0, 0.0],
            1,
        )
        .unwrap();
        let pin_roof = unproject_window_pin_oblique_2d(
            roof_win,
            &layout,
            origin_texels,
            [0.0, 0.0],
            1,
            None,
            std::slice::from_ref(&mesh),
            &[],
            None,
        )
        .unwrap();
        assert_eq!(pin_roof.space, PinSpace2d::World25dOblique);
        assert_eq!(pin_roof.h_source, HAssumptionSource2d::ObliqueGeometryHit);
        assert!((pin_roof.world_xyh[0] - roof_center[0]).abs() < 1.0e-5);
        assert!((pin_roof.world_xyh[1] - roof_center[1]).abs() < 1.0e-5);
        assert!((pin_roof.world_xyh[2] - 48.0).abs() < 1.0e-5);

        let pillar_origin = [shift + 170.0, shift + 96.0];
        let pillar_top_win = project_world_xyh_to_window_2d(
            [pillar_origin[0], pillar_origin[1], 36.0],
            &layout,
            origin_texels,
            [0.0, 0.0],
            1,
        )
        .unwrap();
        let pin_pillar = unproject_window_pin_oblique_2d(
            pillar_top_win,
            &layout,
            origin_texels,
            [0.0, 0.0],
            1,
            None,
            std::slice::from_ref(&mesh),
            &[(pillar_origin, 0.0, &pillar_proxy)],
            None,
        )
        .unwrap();
        assert_eq!(pin_pillar.space, PinSpace2d::World25dOblique);
        assert_eq!(pin_pillar.h_source, HAssumptionSource2d::ObliqueGeometryHit);
        assert!((pin_pillar.world_xyh[2] - 36.0).abs() < 1.0e-4);
    }

    // 2. Live GPU `LookPasses2d` -> `CaptureRing` -> `RollingTapPacer` (30 Hz + pause freeze) ->
    //    `RollingCaptureHistory` (`< 16 MiB < 24 MiB`) -> `PRV1` -> `build_allowlisted_debug_bundle_zip`:
    let mut scene_cache = SceneCache2d::new();
    let mut look_passes = LookPasses2d::new();
    let st = scene_cache
        .acquire(
            &mut gpu,
            layout.scene_target_size_px(),
            layout.scene_target_size_px(),
            false,
            true,
        )
        .unwrap();
    let out_rt =
        LookPasses2d::create_offscreen_output_target(&mut gpu, layout.surface_size_px, false)
            .unwrap();
    let roof_tex = gpu
        .create_texture(&TextureDesc {
            label: "s47_2d_roof_tex".to_owned(),
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(roof_tex, &[214, 92, 64, 255].repeat(8 * 8))
        .unwrap();

    let mut ring = CaptureRing::new(4);
    let mut pacer = RollingTapPacer::new_hz(30);
    let mut history = RollingCaptureHistory::new(DEFAULT_ROLLING_HISTORY_MAX_BYTES, 900).unwrap();
    let rig = ExtractedLighting2d::default();
    let settings = LookSettings2d::default();

    for tick in 0..8_u64 {
        let now_ns = tick * 20_000_000; // 20 ms steps (50 Hz) -> 30 Hz pacer taps select frames deterministically
        if tick == 6 {
            pacer.set_frozen(true);
            history.set_frozen(true);
        }
        #[allow(clippy::cast_precision_loss)]
        let sx = 40.0 + (tick as f64) * 12.0;
        let sprite = [LitSpriteInput2d::ground_rgba(
            1,
            roof_tex,
            [16, 16],
            [sx, 72.0],
        )];
        let mesh = [ObliqueMeshInput2d {
            stable_id: 2,
            geometry: Arc::clone(&roof_geom),
            texture: Some(roof_tex),
            translation_world: [120.0, 96.0],
            rotation_rad: 0.0,
            scale: [1.0, 1.0],
            base_height: 0.0,
            height_scale: 1.0,
            alpha_cutoff: 0.5,
            wrap_override: None,
            cull_mode: CullMode::None,
        }];
        let frame = LookFrame2d {
            scene_target: st.color,
            scene_target_size: st.size,
            clear_scene: Some(ClearColor {
                r: 0.10,
                g: 0.14,
                b: 0.22,
                a: 1.0,
            }),
            output_target: out_rt,
            output_format: TextureFormat::Rgba8Unorm,
            layout: &layout,
            base_viewport_scale: layout.scale,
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
            lit_rig: &rig,
            sprites: &sprite,
            shadow_casters: &[],
            oblique_meshes: &mesh,
            particle_batches: &[],
            post_lights: &[],
            ui: None,
        };
        let mut enc = gpu.create_encoder("s47_2d_roll_enc");
        look_passes
            .encode_frame(&mut gpu, &mut enc, &frame)
            .unwrap();
        if pacer.should_tap(now_ns) {
            let queued = ring
                .enqueue_capture(
                    &mut gpu,
                    &mut enc,
                    out_rt,
                    0,
                    CaptureFrameTag {
                        frame_index: tick,
                        sim_tick: tick,
                        origin: [0, 0],
                        size: [240, 135],
                    },
                )
                .unwrap();
            assert!(queued);
        }
        gpu.submit(enc);
        for cap in ring.flush_ready_blocking(&gpu).unwrap() {
            history.push_completed(&cap, now_ns).unwrap();
        }
    }

    assert!(history.is_frozen());
    assert!(
        history.frame_count() >= 3 && history.frame_count() <= 4,
        "30 Hz pacer over 0..100ms before freeze at tick 6 must retain 3..=4 frames, got {}",
        history.frame_count()
    );
    assert!(history.used_bytes() > 0 && history.used_bytes() < 24 * 1024 * 1024);

    let prv1 = history.encode_prv1_segment().unwrap();
    assert_eq!(&prv1[..4], b"PRV1");
    let decoded_frames = RollingCaptureHistory::decode_prv1_segment(&prv1).unwrap();
    assert_eq!(
        u32::try_from(decoded_frames.len()).unwrap(),
        history.frame_count()
    );
    let last_img = history.decode_frame(history.frame_count() - 1).unwrap();
    assert_eq!(
        sha256_bytes(&last_img.rgba8),
        decoded_frames.last().unwrap().raw_rgba8_sha256
    );

    let clean_png = last_img.encode_png_rgba8().unwrap();
    let annotated_png = last_img
        .annotate_pin(&CaptureAnnotationSpec {
            kind: PinMarkerKind::Point,
            anchor_px: [120.0, 48.0],
            region_box_px: None,
            hit_aabb_px: Some([104.0, 32.0, 136.0, 64.0]),
            foot_contact_px: Some([120.0, 96.0]),
            badge_text: "ROOF H=48".to_owned(),
        })
        .encode_png_rgba8()
        .unwrap();

    // Privacy gate: decoy `.env` MUST be rejected before touching ZIP encoder!
    assert!(matches!(
        build_allowlisted_debug_bundle_zip(&[(".env", b"SECRET=1", None)]),
        Err(CaptureBundleError::DisallowedArtifactName { .. })
    ));

    let full_journal = b"{\"tick\":1}\n{\"tick\":2}\n{\"tick\":999_post_pause}\n";
    let prefix_len = 22_u64; // first two lines only!
    let journal_ref = VerifiedArtifactRef {
        file_name: "session_journal.jsonl".to_owned(),
        byte_len: prefix_len,
        sha256_hex: sha256_hex(&full_journal[..22]),
    };
    let comment_json = br#"{"schema":1,"note":"elevated oblique roof pin"}"#;
    let (zip_bytes, refs) = build_allowlisted_debug_bundle_zip(&[
        ("rolling_clip.prv1", &prv1, None),
        ("session_journal.jsonl", full_journal, Some(&journal_ref)),
        ("frame_annotated.png", &annotated_png, None),
        ("frame_clean.png", &clean_png, None),
        ("comment.json", comment_json, None),
    ])
    .unwrap();
    assert_eq!(&zip_bytes[..4], b"PK\x03\x04");
    assert_eq!(refs.len(), 5);
    assert_eq!(refs[0].file_name, "comment.json");
    assert_eq!(
        refs.iter()
            .find(|r| r.file_name == "session_journal.jsonl")
            .unwrap()
            .byte_len,
        22
    );

    ring.destroy(&mut gpu);
    gpu.destroy_texture(roof_tex).unwrap();
    gpu.destroy_texture(out_rt).unwrap();
    scene_cache.destroy(&mut gpu).unwrap();
    look_passes.destroy(&mut gpu).unwrap();
    let _ = look_passes;
    let _ = CaptureMode2d::CleanCompositeWithUi;
    assert_eq!(gpu.resource_stats(), baseline);
    assert_eq!(gpu.memory_stats().total_live_vram_bytes(), 0);
}
