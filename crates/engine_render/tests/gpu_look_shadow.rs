//! GPU readback suite for `World2d` cast shadows and contact ellipses (`T-135` M2).
#![cfg(not(target_family = "wasm"))]

use engine_assets::{AssetServer, Handle, ImageAsset, PaletteAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::palette::encode_test_png;
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedLook, ExtractedShadowCaster, ExtractedShadowCasters,
    ExtractedSprite, ExtractedSprites, ExtractedView, FrameGlobals, GpuContext, LookQuality,
    LookSettings, RenderTarget, Renderer, SceneView, ShadowCaster, ShadowResolveUniform,
    ShadowSettings, SpritePalette, SpriteRect, SpriteSortKey, caster_shadow, decode_indexed_png,
    opaque_bounds, read_texture_r8, read_texture_rgba8, shadow_mask_cpu, shadow_resolve_cpu,
};
use glam::{Mat2, UVec2, Vec2, Vec3};

const LOGICAL: UVec2 = UVec2::new(64, 36);
const CAMERA: Vec2 = Vec2::new(32.0, 18.0);

mod common;

fn gpu() -> GpuContext {
    common::gpu()
}

fn output_texture(gpu: &GpuContext, size: UVec2, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_shadow_output"),
        size: wgpu::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn assert_same(actual: &[u8], expected: &[u8], width: u32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (a, e)) in actual.chunks(4).zip(expected.chunks(4)).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        assert_eq!(a, e, "{label}: pixel ({x}, {y})");
    }
}

fn shadow_settings() -> ShadowSettings {
    ShadowSettings {
        enabled: true,
        color: Color::from_rgba8(22, 36, 60, 255),
        opacity: 88.0 / 255.0,
        shear_x: 0.9,
        anchor_offset_y: -3.0,
        contact_pad_x: 8.0,
        contact_height: 10.0,
        contact_offset_y: -6.0,
        receivers_below: RenderLayer::ACTORS,
    }
}

fn viewport(density: u32) -> ViewportConfig {
    ViewportConfig {
        internal_size: LOGICAL,
        scaling_mode: ScalingMode::Letterbox,
        scene_density: density,
        clear_color: Color::from_rgba8(10, 14, 20, 255),
        ..ViewportConfig::default()
    }
}

/// 17x25 tree with 2 px padding: disc `(x - 8)^2 + (y - 8)^2 <= 36` + trunk `x 7..10, y 14..23`.
/// Opaque bounds `(2, 2)..(15, 23)`, `R = 21`, `h = 7` at `k = 0.35`, pivot `(8, 23)`.
fn tree_image() -> ImageAsset {
    let (w, h) = (17i32, 25i32);
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let in_disc = (x - 8) * (x - 8) + (y - 8) * (y - 8) <= 36;
            let in_trunk = (7..10).contains(&x) && (14..23).contains(&y);
            if in_disc || in_trunk {
                let i = ((y * w + x) * 4) as usize;
                rgba8[i..i + 4].copy_from_slice(&[200, 40, 160, 255]);
            }
        }
    }
    ImageAsset {
        width: w as u32,
        height: h as u32,
        rgba8,
    }
}

struct Fixture {
    assets: AssetServer,
    tree_asset: ImageAsset,
    sprites: Vec<ExtractedSprite>,
    casters: Vec<ExtractedShadowCaster>,
}

fn build_fixture(include_actors: bool, scale: f32) -> Fixture {
    let mut assets = AssetServer::new("");
    let ground_img = assets.insert(ImageAsset::solid(70, 42, [100, 150, 60, 255]));
    let decal_img = assets.insert(ImageAsset::solid(4, 4, [255, 0, 255, 255]));
    let tree_asset = tree_image();
    let tree_h: Handle<ImageAsset> = assets.insert(tree_asset.clone());

    let mut sprites = vec![
        ExtractedSprite {
            image: ground_img,
            source_rect: None,
            flip_x: false,
            flip_y: false,
            tint: Color::WHITE,
            pivot: Vec2::ZERO,
            palette: None,
            translation: Vec3::new(-2.0, -2.0, 0.0),
            linear: Mat2::IDENTITY,
            sort_key: SpriteSortKey::from_parts(RenderLayer::GROUND.0, 0.0, 0.0, 0),
            stable_id: 1,
            mask_interaction: Default::default(),
        },
        // 4x4 magenta GROUND decal inside caster A's shadow (`x = 8..12, y = 20..24`), clear of actor texels.
        ExtractedSprite {
            image: decal_img,
            source_rect: None,
            flip_x: false,
            flip_y: false,
            tint: Color::WHITE,
            pivot: Vec2::ZERO,
            palette: None,
            translation: Vec3::new(8.0, 20.0, 0.0),
            linear: Mat2::IDENTITY,
            sort_key: SpriteSortKey::from_parts(RenderLayer::GROUND.0, 0.0, 1.0, 1),
            stable_id: 2,
            mask_interaction: Default::default(),
        },
    ];

    let mut casters = Vec::new();
    if include_actors {
        let specs = [
            (Vec2::new(14.0, 24.0), false, ShadowCaster::new(0.35), 10u64),
            (Vec2::new(20.0, 25.0), false, ShadowCaster::new(0.35), 11u64),
            (Vec2::new(44.0, 22.0), true, ShadowCaster::new(0.35), 12u64),
            (
                Vec2::new(-10.0, 20.0),
                false,
                ShadowCaster::new(0.35).without_contact(),
                13u64,
            ),
        ];
        for (pos, flip_x, caster, sid) in specs {
            let idx = sprites.len() as u32;
            sprites.push(ExtractedSprite {
                image: tree_h.clone(),
                source_rect: None,
                flip_x,
                flip_y: false,
                tint: Color::WHITE,
                pivot: Vec2::new(8.0, 23.0),
                palette: None,
                translation: Vec3::new(pos.x, pos.y, 0.0),
                linear: Mat2::from_diagonal(Vec2::splat(scale)),
                sort_key: SpriteSortKey::new(RenderLayer::ACTORS, None, pos.y),
                stable_id: sid,
                mask_interaction: Default::default(),
            });
            casters.push(ExtractedShadowCaster {
                sprite: idx,
                caster,
            });
        }
    }

    Fixture {
        assets,
        tree_asset,
        sprites,
        casters,
    }
}

fn cpu_expected_mask_at(fix: &Fixture, s: &ShadowSettings, density: u32, cam: Vec2) -> Vec<u8> {
    let view = SceneView::new(cam, density, LOGICAL * density);
    let art_zoom = (view.zoom / density.max(1)).max(1);
    let mut quads = Vec::new();
    for c in &fix.casters {
        let spr = &fix.sprites[c.sprite as usize];
        let img = fix.assets.get(&spr.image).expect("caster image");
        let bounds = opaque_bounds(
            img,
            SpriteRect::new(0, 0, img.width, img.height),
            c.caster.alpha_cutoff,
            |t| t[3],
        )
        .unwrap();
        let cs = caster_shadow(
            spr,
            UVec2::new(img.width, img.height),
            bounds,
            &c.caster,
            s,
            art_zoom,
        );
        if let Some(sil) = cs.silhouette {
            quads.push((sil, Some(img)));
        }
        for q in cs.contact {
            quads.push((q, None));
        }
    }
    shadow_mask_cpu(&view, density, &quads)
}

fn cpu_expected_mask(fix: &Fixture, s: &ShadowSettings, density: u32) -> Vec<u8> {
    cpu_expected_mask_at(fix, s, density, CAMERA)
}

fn render_fixture(
    renderer: &mut Renderer,
    fix: Fixture,
    look: Option<ExtractedLook>,
    density: u32,
    out_size: UVec2,
    out_format: wgpu::TextureFormat,
) -> (engine_render::RenderFrameStats, Vec<u8>, Vec<u8>) {
    let mut res = Resources::new();
    res.insert(fix.assets);
    let mut rw = Resources::new();
    rw.insert(ExtractedSprites {
        sprites: fix.sprites,
    });
    rw.insert(ExtractedShadowCasters {
        casters: fix.casters,
    });
    rw.insert(ExtractedView {
        camera: ExtractedCamera {
            position: CAMERA,
            zoom: 1,
        },
        viewport: viewport(density),
    });
    if let Some(l) = look {
        rw.insert(l);
    }

    let out_tex = output_texture(renderer.gpu(), out_size, out_format);
    let target = RenderTarget::External(ExternalTarget {
        view: out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: out_size,
        format: out_format,
    });
    let stats = renderer.render_frame(&rw, &res, &target);
    let scene_rgba = read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture())
        .expect("scene readback");
    let out_rgba = read_texture_rgba8(renderer.gpu(), &out_tex).expect("output readback");
    (stats, scene_rgba, out_rgba)
}

fn enabled_look() -> ExtractedLook {
    ExtractedLook {
        settings: LookSettings {
            shadows: shadow_settings(),
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn shadow_mask_matches_cpu_mirror() {
    let gpu = gpu();
    let fix = build_fixture(true, 1.0);
    let expected = cpu_expected_mask(&fix, &shadow_settings(), 1);
    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (stats, _, _) = render_fixture(
        &mut renderer,
        fix,
        Some(enabled_look()),
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    // Caster E at (-10, 20) has sprite AABB ending at x = -1 -> culled, yet casts onto col 0!
    assert_eq!(stats.sprites.culled, 1);
    let size = renderer.scene_target().size();
    let col0_hit = (0..size.y).any(|y| expected[(y * size.x) as usize] != 0);
    assert!(col0_hit, "off-screen caster E must hit mask column 0");

    let mask_tex = renderer.shadow_mask().expect("shadow mask allocated");
    // Hosted Mesa GL reads R8 back too (gpu_proxy_lighting and gpu_look_post unwrap it), so a
    // failed readback fails on every backend.
    let actual = read_texture_r8(renderer.gpu(), mask_tex).unwrap_or_else(|e| {
        panic!(
            "R8 shadow-mask readback failed on {:?}: {e}",
            renderer.gpu().backend()
        )
    });
    assert_eq!(
        actual, expected,
        "R8 shadow mask must match shadow_mask_cpu"
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn shadow_resolve_darkens_receivers_once_and_never_actors() {
    let gpu = gpu();
    let s = shadow_settings();
    let u = ShadowResolveUniform::new(&s);
    assert_eq!(
        shadow_resolve_cpu([100, 150, 60, 255], &u),
        [73, 111, 60, 255]
    );

    let fix_on = build_fixture(true, 1.0);
    let expected_mask = cpu_expected_mask(&fix_on, &s, 1);

    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (_, s0, _) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        None,
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let (_, g, _) = render_fixture(
        &mut renderer,
        build_fixture(false, 1.0),
        None,
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let (_, s1, _) = render_fixture(
        &mut renderer,
        fix_on,
        Some(enabled_look()),
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );

    let size = renderer.scene_target().size();
    let mut darkened_ground = 0usize;
    let mut darkened_decal = 0usize;
    for (i, &m) in expected_mask.iter().enumerate() {
        let p0 = [s0[i * 4], s0[i * 4 + 1], s0[i * 4 + 2], s0[i * 4 + 3]];
        let pg = [g[i * 4], g[i * 4 + 1], g[i * 4 + 2], g[i * 4 + 3]];
        let p1 = [s1[i * 4], s1[i * 4 + 1], s1[i * 4 + 2], s1[i * 4 + 3]];
        let (x, y) = (i as u32 % size.x, i as u32 / size.x);
        if p0 != pg {
            assert_eq!(p1, p0, "actor pixel ({x}, {y}) must never be darkened");
        } else if m != 0 {
            let want = shadow_resolve_cpu(pg, &u);
            for c in 0..4 {
                assert!(
                    (i16::from(p1[c]) - i16::from(want[c])).abs() <= 1,
                    "shadowed receiver ({x}, {y}) ch {c}: got {:?}, want {:?}",
                    p1,
                    want
                );
            }
            if pg == [100, 150, 60, 255] {
                darkened_ground += 1;
            } else if pg == [255, 0, 255, 255] {
                darkened_decal += 1;
            }
        } else {
            assert_eq!(p1, p0, "unmasked pixel ({x}, {y}) changed");
        }
    }
    assert!(darkened_ground > 50, "expected shadowed ground texels");
    assert_eq!(
        darkened_decal, 16,
        "all 16 decal texels must be darkened once"
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn palette_casters_match_rgba_casters() {
    let gpu = gpu();
    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (_, rgba_scene, _) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        Some(enabled_look()),
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );

    // Build an identical scene where every tree uses an indexed PNG-8 + palette strip!
    let mut fix_pal = build_fixture(true, 1.0);
    let indices: Vec<u8> = fix_pal
        .tree_asset
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| u8::from(px[3] > 0))
        .collect();
    let png = encode_test_png(
        fix_pal.tree_asset.width,
        fix_pal.tree_asset.height,
        3,
        8,
        &indices,
        Some(&[[0, 0, 0], [200, 40, 160]]),
        None,
    );
    let idx_img = fix_pal
        .assets
        .insert(decode_indexed_png(&png).unwrap().image);
    let strip = fix_pal.assets.insert(PaletteAsset {
        colors_per_row: 2,
        row_count: 1,
        rgba8: vec![0, 0, 0, 0, 200, 40, 160, 255],
    });
    for c in &fix_pal.casters {
        let spr = &mut fix_pal.sprites[c.sprite as usize];
        spr.image = idx_img.clone();
        spr.palette = Some(SpritePalette::new(strip.clone(), 0));
    }

    let (_, pal_scene, _) = render_fixture(
        &mut renderer,
        fix_pal,
        Some(enabled_look()),
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    assert_same(
        &pal_scene,
        &rgba_scene,
        renderer.scene_target().size().x,
        "palette casters must match RGBA casters",
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn shadows_off_is_byte_identical_to_no_look() {
    let gpu = gpu();
    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (base_stats, base_scene, base_out) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        None,
        1,
        LOGICAL * 2,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );

    let mut disabled = enabled_look();
    disabled.settings.shadows.enabled = false;
    let mut quality_off = enabled_look();
    quality_off.settings.quality = LookQuality::Off;

    for (label, look, clear_casters) in [
        ("enabled: false", Some(disabled), false),
        ("LookQuality::Off", Some(quality_off), false),
        ("empty casters", Some(enabled_look()), true),
    ] {
        let mut fix = build_fixture(true, 1.0);
        if clear_casters {
            fix.casters.clear();
        }
        let (stats, scene, out) = render_fixture(
            &mut renderer,
            fix,
            look,
            1,
            LOGICAL * 2,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        assert_eq!(
            stats.draw_calls, base_stats.draw_calls,
            "{label}: draw_calls"
        );
        assert_eq!(
            renderer.look_stats().extra_passes,
            0,
            "{label}: extra_passes"
        );
        assert_eq!(
            renderer.look_stats().shadow_draws,
            0,
            "{label}: shadow_draws"
        );
        assert_same(&scene, &base_scene, renderer.scene_target().size().x, label);
        assert_same(&out, &base_out, LOGICAL.x * 2, label);
    }
}

/// 34x50 2x-HD version of `tree_image` (bounds `(4, 4)..(30, 46)`, drawn at `scale = 0.5` -> 13x21 art px).
fn hd_tree_image() -> ImageAsset {
    let base = tree_image();
    let (w, h) = (base.width * 2, base.height * 2);
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let si = (((y / 2) * base.width + (x / 2)) * 4) as usize;
            let di = ((y * w + x) * 4) as usize;
            rgba8[di..di + 4].copy_from_slice(&base.rgba8[si..si + 4]);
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
fn shadow_mask_matches_cpu_mirror_at_scene_density_2() {
    let gpu = gpu();
    let fix = build_fixture(true, 1.0);
    let expected = cpu_expected_mask(&fix, &shadow_settings(), 2);
    let mut renderer = Renderer::new(gpu, None, &viewport(2));
    let _ = render_fixture(
        &mut renderer,
        fix,
        Some(enabled_look()),
        2,
        LOGICAL * 2,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    assert_eq!(renderer.scene_target().size(), UVec2::new(130, 74));
    let actual =
        read_texture_r8(renderer.gpu(), renderer.shadow_mask().unwrap()).unwrap_or_else(|e| {
            panic!(
                "density 2 R8 shadow-mask readback failed on {:?}: {e}",
                renderer.gpu().backend()
            )
        });
    assert_eq!(
        actual, expected,
        "density 2 shadow mask must match CPU mirror"
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn shadow_mask_and_resolved_ground_are_uniform_art_blocks_at_density_2_and_3() {
    for density in [2u32, 3] {
        let mut renderer = Renderer::new(gpu(), None, &viewport(density));
        for cam in [CAMERA, Vec2::new(32.4, 18.7)] {
            let build_fractional = |include_actors: bool| -> Fixture {
                let mut assets = AssetServer::new("");
                let ground_img = assets.insert(ImageAsset::solid(80, 50, [100, 150, 60, 255]));
                let decal_img = assets.insert(ImageAsset::solid(4, 4, [255, 0, 255, 255]));
                let tree_asset = tree_image();
                let tree_1x = assets.insert(tree_asset.clone());
                let tree_2x = assets.insert(hd_tree_image());

                let mut sprites = vec![
                    ExtractedSprite {
                        image: ground_img,
                        source_rect: None,
                        flip_x: false,
                        flip_y: false,
                        tint: Color::WHITE,
                        pivot: Vec2::ZERO,
                        palette: None,
                        translation: Vec3::new(-8.0, -8.0, 0.0),
                        linear: Mat2::IDENTITY,
                        sort_key: SpriteSortKey::from_parts(RenderLayer::GROUND.0, 0.0, 0.0, 0),
                        stable_id: 1,
                        mask_interaction: Default::default(),
                    },
                    ExtractedSprite {
                        image: decal_img,
                        source_rect: None,
                        flip_x: false,
                        flip_y: false,
                        tint: Color::WHITE,
                        pivot: Vec2::ZERO,
                        palette: None,
                        translation: Vec3::new(8.0, 20.0, 0.0),
                        linear: Mat2::IDENTITY,
                        sort_key: SpriteSortKey::from_parts(RenderLayer::GROUND.0, 0.0, 1.0, 1),
                        stable_id: 2,
                        mask_interaction: Default::default(),
                    },
                ];
                let mut casters = Vec::new();
                if include_actors {
                    let specs = [
                        (
                            tree_1x.clone(),
                            Vec2::new(8.0, 23.0),
                            1.0f32,
                            Vec2::new(14.35, 24.6),
                            false,
                            10u64,
                        ),
                        (
                            tree_2x.clone(),
                            Vec2::new(16.0, 46.0),
                            0.5f32,
                            Vec2::new(26.7, 25.2),
                            false,
                            11u64,
                        ),
                        (
                            tree_2x,
                            Vec2::new(16.0, 46.0),
                            0.5f32,
                            Vec2::new(45.15, 22.85),
                            true,
                            12u64,
                        ),
                    ];
                    for (img, pivot, scale, pos, flip_x, sid) in specs {
                        let idx = sprites.len() as u32;
                        sprites.push(ExtractedSprite {
                            image: img,
                            source_rect: None,
                            flip_x,
                            flip_y: false,
                            tint: Color::WHITE,
                            pivot,
                            palette: None,
                            translation: Vec3::new(pos.x, pos.y, 0.0),
                            linear: Mat2::from_diagonal(Vec2::splat(scale)),
                            sort_key: SpriteSortKey::new(RenderLayer::ACTORS, None, pos.y),
                            stable_id: sid,
                            mask_interaction: Default::default(),
                        });
                        casters.push(ExtractedShadowCaster {
                            sprite: idx,
                            caster: ShadowCaster::new(0.35),
                        });
                    }
                }
                Fixture {
                    assets,
                    tree_asset,
                    sprites,
                    casters,
                }
            };

            let render_at_cam =
                |renderer: &mut Renderer, fix: Fixture, look: Option<ExtractedLook>| {
                    let mut res = Resources::new();
                    res.insert(fix.assets);
                    let mut rw = Resources::new();
                    rw.insert(ExtractedSprites {
                        sprites: fix.sprites,
                    });
                    rw.insert(ExtractedShadowCasters {
                        casters: fix.casters,
                    });
                    rw.insert(ExtractedView {
                        camera: ExtractedCamera {
                            position: cam,
                            zoom: 1,
                        },
                        viewport: viewport(density),
                    });
                    if let Some(l) = look {
                        rw.insert(l);
                    }
                    let out_size = LOGICAL * density;
                    let out_tex =
                        output_texture(renderer.gpu(), out_size, wgpu::TextureFormat::Rgba8Unorm);
                    let target = RenderTarget::External(ExternalTarget {
                        view: out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                        size: out_size,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                    });
                    renderer.render_frame(&rw, &res, &target);
                    read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture())
                        .expect("scene readback")
                };

            let s0 = render_at_cam(&mut renderer, build_fractional(true), None);
            let g = render_at_cam(&mut renderer, build_fractional(false), None);
            let fix_on = build_fractional(true);
            let expected_mask = cpu_expected_mask_at(&fix_on, &shadow_settings(), density, cam);
            let s1 = render_at_cam(&mut renderer, fix_on, Some(enabled_look()));

            let size = renderer.scene_target().size();
            let view = SceneView::new(cam, density, LOGICAL * density);
            let target_origin = view.target_origin_texels();
            let d = density as i32;

            let actual_mask = read_texture_r8(renderer.gpu(), renderer.shadow_mask().unwrap())
                .unwrap_or_else(|e| {
                    panic!(
                        "density={density} cam={cam:?} R8 shadow-mask readback failed on {:?}: {e}",
                        renderer.gpu().backend()
                    )
                });
            assert_eq!(
                actual_mask, expected_mask,
                "density={density} cam={cam:?} R8 mask must match CPU mirror"
            );
            // Every D x D art block inside the R8 shadow mask must have 0 within-block differences!
            let mut mask_blocks: std::collections::HashMap<(i32, i32), u8> =
                std::collections::HashMap::new();
            // The casts below are lossless: the scene target is a few hundred texels a side.
            assert!(
                size.x <= 4096 && size.y <= 4096,
                "unexpected target size {size:?}"
            );
            for y in 0..size.y as i32 {
                for x in 0..size.x as i32 {
                    let wt = target_origin + glam::IVec2::new(x, y);
                    let art = (wt.x.div_euclid(d), wt.y.div_euclid(d));
                    let m = actual_mask[(y as u32 * size.x + x as u32) as usize];
                    if let Some(&prev) = mask_blocks.get(&art) {
                        assert_eq!(
                            m, prev,
                            "density={density} cam={cam:?} non-uniform mask block {art:?}"
                        );
                    } else {
                        mask_blocks.insert(art, m);
                    }
                }
            }

            // Every pure-receiver D x D art block (where no sub-texel in the block was covered by an actor)
            // must be 100% uniform in the resolved SceneTarget (`0` within-block differences)!
            let mut actor_touched: std::collections::HashSet<(i32, i32)> =
                std::collections::HashSet::new();
            for y in 0..size.y as i32 {
                for x in 0..size.x as i32 {
                    let i = ((y as u32 * size.x + x as u32) * 4) as usize;
                    if s0[i..i + 4] != g[i..i + 4] {
                        let wt = target_origin + glam::IVec2::new(x, y);
                        actor_touched.insert((wt.x.div_euclid(d), wt.y.div_euclid(d)));
                    }
                }
            }

            let mut ground_blocks: std::collections::HashMap<(i32, i32), ([u8; 4], usize)> =
                std::collections::HashMap::new();
            let mut shadowed_blocks = 0usize;
            for y in 0..size.y as i32 {
                for x in 0..size.x as i32 {
                    let wt = target_origin + glam::IVec2::new(x, y);
                    let art = (wt.x.div_euclid(d), wt.y.div_euclid(d));
                    if actor_touched.contains(&art) {
                        continue;
                    }
                    let idx = (y as u32 * size.x + x as u32) as usize;
                    let p1 = [
                        s1[idx * 4],
                        s1[idx * 4 + 1],
                        s1[idx * 4 + 2],
                        s1[idx * 4 + 3],
                    ];
                    let pg = [g[idx * 4], g[idx * 4 + 1], g[idx * 4 + 2], g[idx * 4 + 3]];
                    let entry = ground_blocks.entry(art).or_insert((p1, 0));
                    assert_eq!(
                        p1, entry.0,
                        "density={density} cam={cam:?} non-uniform resolved ground block {art:?} at ({x},{y})"
                    );
                    entry.1 += 1;
                    if p1 != pg && entry.1 == (density * density) as usize {
                        shadowed_blocks += 1;
                    }
                }
            }
            assert!(
                shadowed_blocks >= 40,
                "density={density} cam={cam:?}: expected >=40 uniform shadowed D x D blocks, got {shadowed_blocks}"
            );
        }
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn shadowed_scene_is_identical_across_output_formats() {
    let gpu = gpu();
    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (_, scene_unorm, _) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        Some(enabled_look()),
        1,
        LOGICAL * 2,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let (_, scene_srgb, _) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        Some(enabled_look()),
        1,
        LOGICAL * 2,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_same(
        &scene_unorm,
        &scene_srgb,
        renderer.scene_target().size().x,
        "SceneTarget must be identical across Rgba8Unorm and Rgba8UnormSrgb outputs",
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn draw_accounting() {
    let gpu = gpu();
    let mut renderer = Renderer::new(gpu, None, &viewport(1));
    let (frame_stats, _, _) = render_fixture(
        &mut renderer,
        build_fixture(true, 1.0),
        Some(enabled_look()),
        1,
        LOGICAL,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let ls = renderer.look_stats();
    // 1 shared tree silhouette batch + 1 contact draw + 1 resolve draw == 3 shadow_draws!
    assert_eq!(ls.shadow_casters, 4);
    assert_eq!(ls.shadow_draws, 3);
    assert_eq!(ls.extra_passes, 1);
    // Receiver batches (2: ground + decal) + 1 resolve + 1 actor batch + 2 shadow mask draws + 1 composite == 7!
    assert_eq!(frame_stats.draw_calls, 7);
}
