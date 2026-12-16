//! Precision at the boundary between world coordinates and local shadow geometry.
use engine_gpu_2d::{
    ShadowCaster2d, ShadowCasterInput2d, ShadowFrame2d, ShadowSettings2d, ShadowSource2d,
    shadow_mask_standalone_cpu_2d,
};

const FAR: f64 = 100_000_000.0;

#[test]
fn shadow2d_standalone_snaps_before_narrowing_at_100km() {
    let settings = ShadowSettings2d::enabled_default();
    let mask = |base: f64, x: f64| {
        let caster = ShadowCasterInput2d::contact_only(
            1,
            [base + x, base + 8.0],
            [16.0, 16.0],
            ShadowCaster2d::contact_only(),
        );
        shadow_mask_standalone_cpu_2d(
            &ShadowFrame2d {
                camera_origin_world_px: [base; 2],
                target_size_texels: [64; 2],
                art_zoom: 1,
                scene_density: 1,
                settings: &settings,
                casters: &[caster],
            },
            |_| ShadowSource2d::Contact,
        )
    };
    // This distance below the tie survives f64 addition at both signs of
    // 100 km, but rounds to exactly 16.5 if narrowed before grid snapping.
    let below = 16.5 - 1.0 / 2_097_152.0;
    let left = mask(0.0, 16.0);
    let right = mask(0.0, 17.0);
    assert!(left.contains(&255));
    assert_ne!(left, right);
    for base in [FAR, -FAR, 0.0] {
        assert_eq!((base + below) - base, below);
        assert!(
            mask(base, below) == left,
            "rounded up below the half-texel at {base}"
        );
        assert!(
            mask(base, 16.5) == right,
            "missed the exact half-texel at {base}"
        );
    }
}

#[cfg(not(target_family = "wasm"))]
mod gpu {
    use super::*;
    use engine_gpu::{GpuDevice, NegotiationPolicy, ResourceTableMode};
    use engine_gpu_2d::{
        Camera2d, IndexedImage2d, IndexedShadowCaster2d, IndexedSprite2d, Palette2d,
        PaletteStrip2d, Renderer2d, Renderer2dConfig, Shadow2dPass, Sprite2d, SpriteShadowCaster2d,
    };

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 for shadow mask readback"
    )]
    fn shadow2d_standalone_gpu_preserves_the_half_texel_boundary_at_100km() {
        let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
        let settings = ShadowSettings2d::enabled_default();
        let mut pass = Shadow2dPass::new(&mut gpu, 64, 64).unwrap();
        let mut draw = |base: f64, x: f64| {
            let caster = ShadowCasterInput2d::contact_only(
                1,
                [base + x, base + 8.0],
                [16.0; 2],
                ShadowCaster2d::contact_only(),
            );
            let frame = ShadowFrame2d {
                camera_origin_world_px: [base; 2],
                target_size_texels: [64; 2],
                art_zoom: 1,
                scene_density: 1,
                settings: &settings,
                casters: &[caster],
            };
            let mut enc = gpu.create_encoder("contact snap");
            pass.begin_frame(&mut gpu);
            let stats = pass.encode_mask(&mut gpu, &mut enc, &frame).unwrap();
            assert!(stats.mask_rendered && stats.contact_quad_count > 0);
            gpu.try_submit(enc).unwrap();
            gpu.readback_texture_bytes(pass.mask_texture()).unwrap()
        };
        let left = draw(0.0, 16.0);
        let right = draw(0.0, 17.0);
        assert!(left.contains(&255) && left != right);
        for base in [FAR, -FAR] {
            assert!(
                draw(base, 16.5 - 1.0 / 2_097_152.0) == left,
                "rounded up below the tie at {base}"
            );
            assert!(draw(base, 16.5) == right);
        }
        pass.destroy(&mut gpu).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 for shadow pass readback"
    )]
    fn shadow2d_integrated_masks_and_resolve_are_translation_invariant_at_100km() {
        let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default()).unwrap();
        let mut modes = vec![gpu.capabilities().resource_table_mode];
        if modes[0] == ResourceTableMode::NativeBindingArray {
            modes.push(ResourceTableMode::WebGpuBounded);
        }
        let mut reference = None;
        for mode in modes {
            let mut r = Renderer2d::new(
                &mut gpu,
                Renderer2dConfig {
                    width: 64,
                    height: 64,
                    clear_rgba8: [255; 4],
                    include_lighting_feature: false,
                    force_table_mode: Some(mode),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(r.table_mode(), mode);
            let rgba = r
                .register_rgba8_texture(&mut gpu, "cutout", 2, 1, &[255, 255, 255, 255, 0, 0, 0, 0])
                .unwrap();
            let index = r
                .register_index_texture(
                    &mut gpu,
                    "indices",
                    &IndexedImage2d {
                        width: 2,
                        height: 1,
                        indices: vec![1, 0],
                    },
                )
                .unwrap();
            let strip = PaletteStrip2d::from_rows(&[Palette2d {
                entries: vec![[0; 4], [255; 4]],
            }])
            .unwrap();
            let palette = r
                .register_palette_strip(&mut gpu, "palette", &strip)
                .unwrap();
            let settings = ShadowSettings2d::enabled_default();
            let mut images = Vec::new();
            for (label, profile, indexed) in [
                ("contact", ShadowCaster2d::contact_only(), false),
                ("rgba", ShadowCaster2d::new(0.5).with_contact(false), false),
                (
                    "indexed",
                    ShadowCaster2d::new(0.5).with_contact(false),
                    true,
                ),
            ] {
                // World-space inputs are exact multiples of 8. Once the renderer
                // rebases them, even the one-pixel ellipse rows must survive.
                let mut draw = |base: f32| {
                    let cam = Camera2d {
                        center: [base + 32.0; 2],
                        viewport_px: [64; 2],
                        snap_to_texels: true,
                    };
                    let pos = [base + 24.0, base + 16.0];
                    let sprite = Sprite2d::new(rgba, pos, [16.0; 2]).with_pivot_uv([0.5, 1.0]);
                    let idx = IndexedSprite2d::new(index, palette, 0, pos, [16.0; 2])
                        .with_pivot_uv([0.5, 1.0]);
                    let a = [SpriteShadowCaster2d::new(sprite, [2, 1], profile)];
                    let b = [IndexedShadowCaster2d::new(idx, [2, 1], profile)];
                    let (tex, stats) = r
                        .render_indexed_with_shadows(
                            &mut gpu,
                            &cam,
                            &[],
                            &[],
                            &[],
                            &[],
                            if indexed { &[] } else { &a },
                            if indexed { &b } else { &[] },
                            Some(&settings),
                            None,
                            None,
                        )
                        .unwrap();
                    assert!(stats.shadow_active && stats.shadow_draw_calls == 1);
                    let mask = gpu
                        .readback_texture_bytes(r.shadow_mask_texture().unwrap())
                        .unwrap();
                    let frame = gpu.readback_rgba8(tex).unwrap();
                    assert!(mask.contains(&255) && mask.contains(&0), "{label} mask");
                    assert!(
                        frame.as_chunks::<4>().0.iter().any(|px| px[0] < 255),
                        "{label} resolve"
                    );
                    (mask, frame)
                };
                let near = draw(0.0);
                for base in [100_000_000.0, -100_000_000.0] {
                    let far = draw(base);
                    assert!(near.0 == far.0, "{mode:?} {label} mask at {base}");
                    assert!(near.1 == far.1, "{mode:?} {label} frame at {base}");
                }
                println!(
                    "{:?} {mode:?} {label} identical at +/-100 km, {} mask texels",
                    gpu.capabilities().backend,
                    near.0.iter().filter(|&&v| v == 255).count()
                );
                images.push(near);
            }
            assert!(images[1] == images[2], "RGBA and indexed cutouts differ");
            if let Some(previous) = &reference {
                assert!(&images == previous, "shadow table modes differ");
            }
            reference = Some(images);
            r.destroy(&mut gpu).unwrap();
        }
    }
}
