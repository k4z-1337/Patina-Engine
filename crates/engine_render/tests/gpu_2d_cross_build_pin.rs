//! Two-frame cross-build 2D `SHA-256` byte-identity and conformant-rasterizer texel pin
//! (`ADR-0010` §6):
//!
//! 1. **Frame 1 (Canonical Integer Camera, `scene_density: 1`):** `Camera2d(32.0, 18.0)`,
//!    `SceneTarget` `66×38`, `2×` `Output` `128×72` (`shift = (0, 0)`).
//! 2. **Frame 2 (Fractional Camera, `scene_density: 2`):** `Camera2d(32.25, 18.375)` ->
//!    `frac = (0.5, 0.75)` across `SceneTarget` `130×74`, exercising **both** `shift = (1, 2)`
//!    (`256×144` `2×` integer texel upscale) and `sub_texel_frac = (0.5, 0.75)` (`192×108` `1.5×`
//!    sharp-bilinear composite) across the `#[cfg]`-split `renderer.rs` 2D path.
#![cfg(not(target_family = "wasm"))]

mod common;

use common::{
    AZURE_RGBA, CANONICAL_CLEAR_RGBA, CANONICAL_OUTPUT_SIZE, CORAL_RGBA,
    EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256, EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
    EXPECTED_2D_FRAC_D2_SCENE_SHA256, EXPECTED_2D_OUTPUT_SHA256, EXPECTED_2D_SCENE_SHA256,
    EXPECTED_3D_M4_SHADOW_GL_SHA256, EXPECTED_3D_M4_SHADOW_VULKAN_SHA256, EXPECTED_3D_M5_GL_SHA256,
    EXPECTED_3D_M5_VULKAN_SHA256, EXPECTED_3D_M6_GL_SHA256, EXPECTED_3D_M6_VULKAN_SHA256,
    FRAC_D2_EXPECTED_SHIFT, FRAC_D2_FILT_OUTPUT_SIZE, FRAC_D2_INT_OUTPUT_SIZE, GOLD_RGBA,
    PINNED_LLVM_TOKEN, PINNED_REFERENCE, assert_conformant_canonical_2d_frame,
    assert_conformant_fractional_density2_2d_frame, build_2d_fixture_with_camera_and_density,
    build_canonical_2d_fixture, build_fractional_density2_2d_fixture, canonical_ground_texel,
    check_conformant_canonical_2d_frame, check_conformant_fractional_density2_2d_frame,
    check_expected_backend, enforce_pinned_sha256_policy, enforce_pinned_sha256_policy_with_sim,
    format_unpinned_2d_frac_d2_sha256_skip_banner, format_unpinned_2d_sha256_skip_banner,
    format_unpinned_3d_m4_shadow_sha256_skip_banner, format_unpinned_3d_m5_sha256_skip_banner,
    format_unpinned_3d_m6_sha256_skip_banner, gpu_with_info, has_exact_version_token,
    is_pinned_reference_llvmpipe, parse_require_pinned_sha256, parse_simulate_unpinned_for_test,
    resolve_expected_backend, resolve_pinned_sha256_policy_from_env, sample_adapter_info,
    sha256_hex, synthesize_canonical_2d_buffers, synthesize_fractional_density2_2d_buffers,
};
use engine_core::Resources;
use engine_render::{
    ExternalTarget, RenderTarget, Renderer, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom, read_texture_rgba8, wgpu,
};
use glam::{IVec2, Vec2};

fn make_valid_synthetic_filt_192x108() -> Vec<u8> {
    let mut buf = vec![0u8; (192 * 108 * 4) as usize];
    for px in buf.as_chunks_mut::<4>().0 {
        *px = CANONICAL_CLEAR_RGBA;
    }
    let set_px = |b: &mut [u8], x: u32, y: u32, c: [u8; 4]| {
        let i = ((y * 192 + x) * 4) as usize;
        b[i..i + 4].copy_from_slice(&c);
    };
    set_px(&mut buf, 55, 27, canonical_ground_texel(10, 3));
    set_px(&mut buf, 55, 29, CORAL_RGBA);
    set_px(&mut buf, 70, 52, GOLD_RGBA);
    set_px(&mut buf, 130, 52, AZURE_RGBA);
    buf
}

#[test]
fn cpu_backend_fail_closed_real_homebase_driver_and_two_frame_mutation_self_test() {
    // 1. FIPS 180-4 SHA-256 & analytical baselines for BOTH pinned 2D frames.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let (base_scene, base_out) = synthesize_canonical_2d_buffers(IVec2::ZERO, false);
    assert_conformant_canonical_2d_frame(&base_scene, &base_out);
    assert_eq!(sha256_hex(&base_scene), EXPECTED_2D_SCENE_SHA256);
    assert_eq!(sha256_hex(&base_out), EXPECTED_2D_OUTPUT_SHA256);

    let (d2_scene, d2_int_out) =
        synthesize_fractional_density2_2d_buffers(IVec2::ZERO, FRAC_D2_EXPECTED_SHIFT, false);
    let d2_filt_out = make_valid_synthetic_filt_192x108();
    assert_conformant_fractional_density2_2d_frame(&d2_scene, &d2_int_out, &d2_filt_out);
    assert_eq!(sha256_hex(&d2_scene), EXPECTED_2D_FRAC_D2_SCENE_SHA256);
    assert_eq!(sha256_hex(&d2_int_out), EXPECTED_2D_FRAC_D2_OUTPUT_SHA256);

    // 2. Frame 1 & Frame 2 mutation pins: every 1 px shift, dropped `shift = (0, 0)`, dropped
    //    `sub_texel_frac = (0, 0)`, reversed Y-sort, or dirty 1 px margin ring MUST fail!
    for shift in [
        IVec2::new(1, 0),
        IVec2::new(-1, 0),
        IVec2::new(0, 1),
        IVec2::new(0, -1),
    ] {
        let (shifted_scene, shifted_out) = synthesize_canonical_2d_buffers(shift, false);
        assert!(
            check_conformant_canonical_2d_frame(&shifted_scene, &shifted_out).is_err(),
            "Frame 1: 1 px actor shift {shift:?} must fail conformant-rasterizer assertions"
        );
        let (_, bad_comp_shift_out) = synthesize_fractional_density2_2d_buffers(
            IVec2::ZERO,
            FRAC_D2_EXPECTED_SHIFT + shift,
            false,
        );
        assert!(
            check_conformant_fractional_density2_2d_frame(
                &d2_scene,
                &bad_comp_shift_out,
                &d2_filt_out
            )
            .is_err(),
            "Frame 2: 1 px composite shift delta {shift:?} from (1, 2) must fail"
        );
    }
    let (_, unshifted_d2_out) =
        synthesize_fractional_density2_2d_buffers(IVec2::ZERO, IVec2::ZERO, false);
    assert!(
        check_conformant_fractional_density2_2d_frame(&d2_scene, &unshifted_d2_out, &d2_filt_out)
            .is_err(),
        "Frame 2: dropped shift=(0,0) must fail 256x144 conformant assertions"
    );
    let mut unshifted_filt = d2_filt_out.clone();
    // Simulate `sub_texel_frac = (0, 0)` where (55, 29) samples ground(10, 3) instead of CORAL_RGBA.
    let idx_55_29 = ((29 * 192 + 55) * 4) as usize;
    unshifted_filt[idx_55_29..idx_55_29 + 4].copy_from_slice(&canonical_ground_texel(10, 3));
    assert!(
        check_conformant_fractional_density2_2d_frame(&d2_scene, &d2_int_out, &unshifted_filt)
            .is_err(),
        "Frame 2: dropped sub_texel_frac=(0,0) must fail 192x108 conformant assertions"
    );

    // Coral right (26, 11) and bottom (19, 22) exterior 1 px expansion check:
    let mut bloated_coral_scene = base_scene.clone();
    let idx_coral_right_ext = (((11 + 1) * 66 + (26 + 1)) * 4) as usize;
    bloated_coral_scene[idx_coral_right_ext..idx_coral_right_ext + 4].copy_from_slice(&CORAL_RGBA);
    assert!(
        check_conformant_canonical_2d_frame(&bloated_coral_scene, &base_out).is_err(),
        "coral right exterior bleed at (26, 11) must fail"
    );
    let mut bloated_coral_bot = base_scene.clone();
    let idx_coral_bot_ext = (((22 + 1) * 66 + (19 + 1)) * 4) as usize;
    bloated_coral_bot[idx_coral_bot_ext..idx_coral_bot_ext + 4].copy_from_slice(&CORAL_RGBA);
    assert!(
        check_conformant_canonical_2d_frame(&bloated_coral_bot, &base_out).is_err(),
        "coral bottom exterior bleed at (19, 22) must fail"
    );

    let (bad_ysort_scene, bad_ysort_out) = synthesize_canonical_2d_buffers(IVec2::ZERO, true);
    assert!(check_conformant_canonical_2d_frame(&bad_ysort_scene, &bad_ysort_out).is_err());

    let mut dirty_margin_scene = base_scene.clone();
    dirty_margin_scene[0] = 0;
    assert!(check_conformant_canonical_2d_frame(&dirty_margin_scene, &base_out).is_err());

    let mut broken_out = base_out.clone();
    let out_idx = ((18 * 2 * 128 + 23 * 2) * 4) as usize;
    broken_out[out_idx] = 0;
    assert!(check_conformant_canonical_2d_frame(&base_scene, &broken_out).is_err());

    // 3. Fail-closed backend resolution, adapter-mismatch errors, aliases, `"dx12"`, `"vulkan,gl"`.
    assert!(check_expected_backend(wgpu::Backend::Vulkan, "lavapipe", None, None).is_err());
    assert!(
        check_expected_backend(wgpu::Backend::Vulkan, "lavapipe", Some(" "), Some("")).is_err()
    );
    assert_eq!(
        check_expected_backend(wgpu::Backend::Vulkan, "lavapipe", None, Some("vulkan")).unwrap(),
        wgpu::Backend::Vulkan
    );
    assert_eq!(
        check_expected_backend(wgpu::Backend::Gl, "llvmpipe", Some(""), Some("GL")).unwrap(),
        wgpu::Backend::Gl
    );
    assert_eq!(
        check_expected_backend(wgpu::Backend::Gl, "llvmpipe", Some("gl"), Some("vulkan")).unwrap(),
        wgpu::Backend::Gl
    );
    // Adapter-mismatch Err cases:
    let mismatch1 =
        check_expected_backend(wgpu::Backend::Gl, "llvmpipe", Some("vulkan"), Some("gl"))
            .unwrap_err();
    assert!(mismatch1.contains("PATINA_EXPECT_GPU_BACKEND required Vulkan adapter, got Gl"));
    let mismatch2 =
        check_expected_backend(wgpu::Backend::Gl, "llvmpipe", None, Some("vulkan")).unwrap_err();
    assert!(mismatch2.contains("WGPU_BACKEND required Vulkan adapter, got Gl"));
    let mismatch3 = check_expected_backend(
        wgpu::Backend::Vulkan,
        "lavapipe",
        Some("gl"),
        Some("vulkan"),
    )
    .unwrap_err();
    assert!(mismatch3.contains("PATINA_EXPECT_GPU_BACKEND required Gl adapter, got Vulkan"));

    for alias in ["vk", "VK", "gles", "GLES", "opengl", "OpenGL"] {
        let err = resolve_expected_backend(Some(alias), None).unwrap_err();
        assert!(
            err.contains(alias) && err.contains("\"vulkan\"") && err.contains("\"gl\""),
            "alias {alias:?} error must echo raw value and name \"vulkan\"/\"gl\", got: {err}"
        );
    }
    for unsupported in ["dx12", "DX12", "vulkan,gl", "DirectX12_Custom", "metal"] {
        let err = resolve_expected_backend(None, Some(unsupported)).unwrap_err();
        assert!(
            err.contains(unsupported),
            "error must echo raw un-lowercased env value {unsupported:?}, got: {err}"
        );
    }

    // 4. `parse_require_pinned_sha256` & `parse_simulate_unpinned_for_test` exhaustive cases.
    assert!(!parse_require_pinned_sha256(None).unwrap());
    assert!(!parse_require_pinned_sha256(Some("")).unwrap());
    assert!(!parse_require_pinned_sha256(Some("   ")).unwrap());
    assert!(!parse_require_pinned_sha256(Some("0")).unwrap());
    assert!(!parse_require_pinned_sha256(Some("false")).unwrap());
    assert!(!parse_require_pinned_sha256(Some(" FALSE ")).unwrap());
    assert!(parse_require_pinned_sha256(Some("1")).unwrap());
    assert!(parse_require_pinned_sha256(Some("true")).unwrap());
    assert!(parse_require_pinned_sha256(Some(" TRUE ")).unwrap());
    for bad in ["yes", "2", "on", "invalid"] {
        assert!(parse_require_pinned_sha256(Some(bad)).is_err());
        assert!(parse_simulate_unpinned_for_test(Some(bad)).is_err());
    }
    assert!(!parse_simulate_unpinned_for_test(None).unwrap());
    assert!(!parse_simulate_unpinned_for_test(Some("0")).unwrap());
    assert!(!parse_simulate_unpinned_for_test(Some("false")).unwrap());
    assert!(parse_simulate_unpinned_for_test(Some("1")).unwrap());
    assert!(parse_simulate_unpinned_for_test(Some("true")).unwrap());

    // 5. Real Homebase AdapterInfo strings (Mesa 26.2.4 / LLVM 22.1.2, as `[gpu_backend]` prints
    //    them on both legs), the former Mesa 26.0.8 / LLVM 21.1.8 reference, unpinned CI LLVM
    //    17/19/20, prefix/suffix tokens, and `PATINA_SIMULATE_UNPINNED_FOR_TEST=1` behavior. The pin
    //    identity is the LLVM token only, so a different Mesa release with LLVM 22.1.2 stays pinned.
    assert!(PINNED_REFERENCE.contains(PINNED_LLVM_TOKEN));
    for (s, want) in [
        ("llvmpipe (LLVM 22.1.2, 256 bits)", true),
        ("Mesa 26.2.4-1ubuntu1~26.04.1 (LLVM 22.1.2)", true),
        ("LLVM 22.1.2", true),
        ("LLVM 22.1.20", false),
        ("LLVM 22.1.2.1", false),
        ("XLLVM 22.1.2", false),
        ("_LLVM 22.1.2", false),
        ("LLVM 21.1.8", false),
        ("", false),
    ] {
        assert_eq!(has_exact_version_token(s, PINNED_LLVM_TOKEN), want, "{s:?}");
    }
    assert!(!has_exact_version_token("anything", ""));

    let real_homebase_vk = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2, 256 bits)",
        "llvmpipe",
        "Mesa 26.2.4-1ubuntu1~26.04.1 (LLVM 22.1.2)",
        wgpu::Backend::Vulkan,
    );
    let real_homebase_gl = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2, 256 bits)",
        "",
        "4.6 (Core Profile) Mesa 26.2.4-1ubuntu1~26.04.1",
        wgpu::Backend::Gl,
    );
    let llvm22_other_mesa = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2, 256 bits)",
        "llvmpipe",
        "Mesa 26.2.5 (LLVM 22.1.2)",
        wgpu::Backend::Vulkan,
    );
    assert!(is_pinned_reference_llvmpipe(&real_homebase_vk));
    assert!(is_pinned_reference_llvmpipe(&real_homebase_gl));
    assert!(is_pinned_reference_llvmpipe(&llvm22_other_mesa));
    assert!(enforce_pinned_sha256_policy(&llvm22_other_mesa, None).unwrap());
    assert!(enforce_pinned_sha256_policy(&real_homebase_vk, Some("1")).unwrap());
    assert!(enforce_pinned_sha256_policy(&real_homebase_gl, Some("true")).unwrap());
    assert!(
        !enforce_pinned_sha256_policy_with_sim(&real_homebase_vk, None, Some("1")).unwrap(),
        "PATINA_SIMULATE_UNPINNED_FOR_TEST=1 must route pinned Homebase to SKIP when REQUIRE is unset"
    );
    assert!(
        !enforce_pinned_sha256_policy_with_sim(&real_homebase_vk, Some("0"), Some("true")).unwrap()
    );
    assert!(
        enforce_pinned_sha256_policy_with_sim(&real_homebase_vk, Some("1"), Some("1")).is_err(),
        "PATINA_SIMULATE_UNPINNED_FOR_TEST=1 + PATINA_REQUIRE_PINNED_SHA256=1 must fail closed"
    );

    let gha_llvm17 = sample_adapter_info(
        "llvmpipe (LLVM 17.0.6, 256 bits)",
        "llvmpipe",
        "Mesa 24.0.9-0ubuntu0.2 (LLVM 17.0.6)",
        wgpu::Backend::Vulkan,
    );
    let gha_llvm19 = sample_adapter_info(
        "llvmpipe (LLVM 19.1.1, 256 bits)",
        "llvmpipe",
        "Mesa 24.2.8-1ubuntu1~24.04.1 (LLVM 19.1.1)",
        wgpu::Backend::Vulkan,
    );
    let noble_updates_llvm20 = sample_adapter_info(
        "llvmpipe (LLVM 20.1.2, 256 bits)",
        "llvmpipe",
        "Mesa 25.2.8-0ubuntu0.24.04.1 (LLVM 20.1.2)",
        wgpu::Backend::Vulkan,
    );
    let former_homebase_llvm21_vk = sample_adapter_info(
        "llvmpipe (LLVM 21.1.8, 256 bits)",
        "llvmpipe",
        "Mesa 26.0.8-1ubuntu0.3 (LLVM 21.1.8)",
        wgpu::Backend::Vulkan,
    );
    let former_homebase_llvm21_gl = sample_adapter_info(
        "llvmpipe (LLVM 21.1.8, 256 bits)",
        "",
        "4.5 (Core Profile) Mesa 26.0.8-1ubuntu0.3",
        wgpu::Backend::Gl,
    );
    let llvm_22_1_20 = sample_adapter_info(
        "llvmpipe (LLVM 22.1.20, 256 bits)",
        "llvmpipe",
        "Mesa 26.2.4 (LLVM 22.1.20)",
        wgpu::Backend::Vulkan,
    );
    let llvm_22_1_2_1 = sample_adapter_info(
        "llvmpipe (LLVM 22.1.2.1, 256 bits)",
        "llvmpipe",
        "Mesa 26.2.4 (LLVM 22.1.2.1)",
        wgpu::Backend::Gl,
    );
    let token_without_llvmpipe = sample_adapter_info(
        "softpipe",
        "softpipe",
        "Mesa 26.2.4 (LLVM 22.1.2)",
        wgpu::Backend::Gl,
    );
    let hw_gpu = sample_adapter_info(
        "NVIDIA GeForce RTX 4080",
        "NVIDIA",
        "560.35.03",
        wgpu::Backend::Vulkan,
    );
    for unpinned in [
        &gha_llvm17,
        &gha_llvm19,
        &noble_updates_llvm20,
        &former_homebase_llvm21_vk,
        &former_homebase_llvm21_gl,
        &llvm_22_1_20,
        &llvm_22_1_2_1,
        &token_without_llvmpipe,
        &hw_gpu,
    ] {
        assert!(!is_pinned_reference_llvmpipe(unpinned));
        assert!(!enforce_pinned_sha256_policy(unpinned, None).unwrap());
        assert!(enforce_pinned_sha256_policy(unpinned, Some("1")).is_err());
    }
    assert!(enforce_pinned_sha256_policy(&real_homebase_vk, Some("invalid")).is_err());

    // 6. Single-space informative SKIP banner formatting (zero multi-space padding runs!).
    let skip_matching = format_unpinned_2d_sha256_skip_banner(
        "gpu_2d_cross_build_pin",
        &noble_updates_llvm20,
        false,
        EXPECTED_2D_SCENE_SHA256,
        EXPECTED_2D_OUTPUT_SHA256,
        "conformant texel/overlap/margin-ring invariants verified",
    );
    assert!(
        !skip_matching.contains("  "),
        "SKIP banner must contain zero multi-space runs, got: {skip_matching:?}"
    );
    assert!(skip_matching.contains(&format!("scene_sha256={EXPECTED_2D_SCENE_SHA256}")));
    assert!(skip_matching.contains(&format!("output_sha256={EXPECTED_2D_OUTPUT_SHA256}")));
    assert!(skip_matching.contains("digest_matches_pinned=true"));

    let altered_sha = "0000000000000000000000000000000000000000000000000000000000000000";
    let skip_differing_out = format_unpinned_2d_sha256_skip_banner(
        "gpu_2d_cross_build_pin",
        &noble_updates_llvm20,
        true,
        EXPECTED_2D_SCENE_SHA256,
        altered_sha,
        "conformant texel/overlap/margin-ring invariants verified",
    );
    assert!(!skip_differing_out.contains("  "));
    assert!(skip_differing_out.contains("digest_matches_pinned=false"));

    // Verify zero multi-space runs across ALL fail-closed error strings + 3-digest frac_d2 SKIP banner:
    for err_msg in [
        resolve_expected_backend(None, None).unwrap_err(),
        resolve_expected_backend(Some("vk"), None).unwrap_err(),
        resolve_expected_backend(None, Some("dx12")).unwrap_err(),
        enforce_pinned_sha256_policy_with_sim(&real_homebase_vk, Some("1"), Some("1")).unwrap_err(),
    ] {
        assert!(
            !err_msg.contains("  "),
            "fail-closed error string must contain zero multi-space runs, got: {err_msg:?}"
        );
    }
    let strict_err =
        enforce_pinned_sha256_policy_with_sim(&real_homebase_vk, Some("1"), Some("1")).unwrap_err();
    assert!(
        strict_err.contains(&format!(
            "required pinned {PINNED_REFERENCE}, got unpinned adapter (simulated_unpinned=true)"
        )),
        "strict error must name the pinned reference, got: {strict_err:?}"
    );
    assert!(strict_err.contains("fix: run on"), "{strict_err:?}");
    let skip_d2_ok = format_unpinned_2d_frac_d2_sha256_skip_banner(
        "gpu_2d_cross_build_pin",
        &noble_updates_llvm20,
        false,
        (
            EXPECTED_2D_FRAC_D2_SCENE_SHA256,
            EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
            EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256,
        ),
        "frame=frac_d2 conformant invariants verified",
    );
    assert!(!skip_d2_ok.contains("  "));
    assert!(skip_d2_ok.contains(&format!(
        "filt_output_sha256={EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256}"
    )));
    assert!(skip_d2_ok.contains("digest_matches_pinned=true"));

    let skip_d2_bad_filt = format_unpinned_2d_frac_d2_sha256_skip_banner(
        "gpu_2d_cross_build_pin",
        &noble_updates_llvm20,
        true,
        (
            EXPECTED_2D_FRAC_D2_SCENE_SHA256,
            EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
            altered_sha,
        ),
        "frame=frac_d2 conformant invariants verified",
    );
    assert!(!skip_d2_bad_filt.contains("  "));
    assert!(skip_d2_bad_filt.contains("digest_matches_pinned=false"));

    // 7. The three 3D `SKIP` banners pick the backend's own golden (`GL` vs everything else) and
    //    report the digest, `digest_matches_pinned=<bool>` and the pinned reference.
    let unpinned_gl_llvm20 = sample_adapter_info(
        "llvmpipe (LLVM 20.1.2, 256 bits)",
        "",
        "4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.1",
        wgpu::Backend::Gl,
    );
    type Banner3d = fn(&str, &wgpu::AdapterInfo, &str, &str) -> String;
    let banners_3d: [(&str, &str, Banner3d, &str, &str); 3] = [
        (
            "gpu_3d_m4",
            "shadow_3d_output_sha256",
            format_unpinned_3d_m4_shadow_sha256_skip_banner,
            EXPECTED_3D_M4_SHADOW_VULKAN_SHA256,
            EXPECTED_3D_M4_SHADOW_GL_SHA256,
        ),
        (
            "gpu_3d_m5",
            "m5_3d_output_sha256",
            format_unpinned_3d_m5_sha256_skip_banner,
            EXPECTED_3D_M5_VULKAN_SHA256,
            EXPECTED_3D_M5_GL_SHA256,
        ),
        (
            "gpu_3d_m6",
            "m6_3d_output_sha256",
            format_unpinned_3d_m6_sha256_skip_banner,
            EXPECTED_3D_M6_VULKAN_SHA256,
            EXPECTED_3D_M6_GL_SHA256,
        ),
    ];
    let mut all_banners = vec![
        skip_matching,
        skip_differing_out,
        skip_d2_ok,
        skip_d2_bad_filt,
    ];
    for (tag, field, format_banner, vk_sha, gl_sha) in banners_3d {
        for (info, own_sha, other_sha) in [
            (&noble_updates_llvm20, vk_sha, gl_sha),
            (&unpinned_gl_llvm20, gl_sha, vk_sha),
        ] {
            let note = "conformant 3D invariants verified";
            let matching = format_banner(tag, info, own_sha, note);
            assert!(
                matching.starts_with(&format!("[{tag}] SKIP exact SHA-256 digest check")),
                "{matching:?}"
            );
            assert!(
                matching.contains(&format!("{field}={own_sha} ")),
                "{matching:?}"
            );
            assert!(
                matching.contains("digest_matches_pinned=true"),
                "{matching:?}"
            );
            let crossed = format_banner(tag, info, other_sha, note);
            assert!(
                crossed.contains("digest_matches_pinned=false"),
                "{crossed:?}"
            );
            let altered = format_banner(tag, info, altered_sha, note);
            assert!(
                altered.contains("digest_matches_pinned=false"),
                "{altered:?}"
            );
            all_banners.extend([matching, crossed, altered]);
        }
    }
    for banner in &all_banners {
        assert!(
            !banner.contains("pins verified"),
            "unpinned SKIP banner must never claim `pins verified`, got: {banner:?}"
        );
        assert!(banner.contains("exact SHA-256 pins not enforced on unpinned adapter"));
        assert!(
            banner.ends_with(&format!("reference {PINNED_REFERENCE})")),
            "unpinned SKIP banner must end with the pinned reference, got: {banner:?}"
        );
        assert!(!banner.contains("  "), "{banner:?}");
        assert!(!banner.contains("21.1.8"), "{banner:?}");
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn cross_build_2d_frame_matches_checked_in_sha256_on_vulkan_and_gl() {
    let (vp, world, res) = build_canonical_2d_fixture();
    let (gpu, adapter_info) = gpu_with_info();
    let strict_pinned = resolve_pinned_sha256_policy_from_env(&adapter_info);
    let mut renderer = Renderer::new(gpu, None, &vp);

    let mut rw = Resources::new();
    extract_look(&world, &res, &mut rw);
    extract_lighting(&world, &res, &mut rw);
    extract_sprites(&world, &res, &mut rw);
    extract_view_zoom(&world, &res, &mut rw);
    #[cfg(feature = "mesh3d")]
    {
        engine_render::mesh3d::extract_mesh3d(&world, &res, &mut rw);
        assert!(
            rw.get::<engine_render::mesh3d::ExtractedScene3d>()
                .is_none(),
            "ExtractedScene3d must remain absent in pure 2D worlds"
        );
    }

    let out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_2d_cross_build_pin_out"),
            size: wgpu::Extent3d {
                width: CANONICAL_OUTPUT_SIZE.x,
                height: CANONICAL_OUTPUT_SIZE.y,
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
        size: CANONICAL_OUTPUT_SIZE,
        format: wgpu::TextureFormat::Rgba8Unorm,
    });

    let stats = renderer.render_frame(&rw, &res, &target);
    assert!(stats.rendered);
    assert_eq!(stats.sprites.drawn, 4);
    assert_eq!(stats.scale, 2);
    assert_eq!(stats.shift, IVec2::ZERO);
    #[cfg(feature = "mesh3d")]
    assert_eq!(renderer.mesh3d_stats(), Default::default());

    let scene_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
    let out_bytes = read_texture_rgba8(renderer.gpu(), &out_tex).unwrap();

    assert_conformant_canonical_2d_frame(&scene_bytes, &out_bytes);

    let scene_sha = sha256_hex(&scene_bytes);
    let out_sha = sha256_hex(&out_bytes);
    let mesh3d_enabled = cfg!(feature = "mesh3d");

    if strict_pinned {
        assert_eq!(
            scene_sha,
            EXPECTED_2D_SCENE_SHA256,
            "Frame 1 SceneTarget SHA-256 mismatch on pinned driver backend={:?} (mesh3d={mesh3d_enabled})",
            renderer.gpu().backend()
        );
        assert_eq!(
            out_sha,
            EXPECTED_2D_OUTPUT_SHA256,
            "Frame 1 composite output SHA-256 mismatch on pinned driver backend={:?} (mesh3d={mesh3d_enabled})",
            renderer.gpu().backend()
        );
        println!(
            "[gpu_2d_cross_build_pin] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend={:?} mesh3d={mesh3d_enabled} name={:?} scene_sha256={scene_sha} output_sha256={out_sha}",
            adapter_info.backend, adapter_info.name
        );
    } else {
        println!(
            "{}",
            format_unpinned_2d_sha256_skip_banner(
                "gpu_2d_cross_build_pin",
                &adapter_info,
                mesh3d_enabled,
                &scene_sha,
                &out_sha,
                "frame=canonical_d1 conformant texel/overlap/margin-ring invariants verified",
            )
        );
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn cross_build_2d_fractional_camera_density2_matches_sha256_and_shift_on_vulkan_and_gl() {
    let (vp, world, res) = build_fractional_density2_2d_fixture();
    let (gpu, adapter_info) = gpu_with_info();
    let strict_pinned = resolve_pinned_sha256_policy_from_env(&adapter_info);
    let mut renderer = Renderer::new(gpu, None, &vp);

    let mut rw = Resources::new();
    extract_look(&world, &res, &mut rw);
    extract_lighting(&world, &res, &mut rw);
    extract_sprites(&world, &res, &mut rw);
    extract_view_zoom(&world, &res, &mut rw);
    #[cfg(feature = "mesh3d")]
    {
        engine_render::mesh3d::extract_mesh3d(&world, &res, &mut rw);
        assert!(
            rw.get::<engine_render::mesh3d::ExtractedScene3d>()
                .is_none(),
            "ExtractedScene3d must remain absent in fractional-camera density-2 pure 2D worlds"
        );
    }

    // Pass A: 256x144 (`scale = 4`, `texel_upscale = Some(2)` -> exercises `shift = (1, 2)`!).
    let int_out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_2d_frac_d2_int_out"),
            size: wgpu::Extent3d {
                width: FRAC_D2_INT_OUTPUT_SIZE.x,
                height: FRAC_D2_INT_OUTPUT_SIZE.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let int_target = RenderTarget::External(ExternalTarget {
        view: int_out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: FRAC_D2_INT_OUTPUT_SIZE,
        format: wgpu::TextureFormat::Rgba8Unorm,
    });
    let stats_int = renderer.render_frame(&rw, &res, &int_target);
    assert!(stats_int.rendered);
    assert_eq!(stats_int.sprites.drawn, 4);
    assert_eq!(stats_int.scale, 4);
    assert_eq!(
        stats_int.shift, FRAC_D2_EXPECTED_SHIFT,
        "expected non-zero sub-pixel shift (1, 2) on both axes at 256x144 density=2"
    );
    #[cfg(feature = "mesh3d")]
    assert_eq!(renderer.mesh3d_stats(), Default::default());

    let scene_bytes =
        read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
    let int_out_bytes = read_texture_rgba8(renderer.gpu(), &int_out_tex).unwrap();

    // Pass B: 192x108 (`scale = 3`, `texel_upscale = None` -> exercises `sub_texel_frac = (0.5, 0.75)`!).
    let filt_out_tex = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_2d_frac_d2_filt_out"),
            size: wgpu::Extent3d {
                width: FRAC_D2_FILT_OUTPUT_SIZE.x,
                height: FRAC_D2_FILT_OUTPUT_SIZE.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let filt_target = RenderTarget::External(ExternalTarget {
        view: filt_out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
        size: FRAC_D2_FILT_OUTPUT_SIZE,
        format: wgpu::TextureFormat::Rgba8Unorm,
    });
    let stats_filt = renderer.render_frame(&rw, &res, &filt_target);
    assert!(stats_filt.rendered);
    assert_eq!(stats_filt.sprites.drawn, 4);
    assert_eq!(stats_filt.scale, 3);
    assert_eq!(stats_filt.shift, IVec2::ZERO);
    let filt_out_bytes = read_texture_rgba8(renderer.gpu(), &filt_out_tex).unwrap();

    assert_conformant_fractional_density2_2d_frame(&scene_bytes, &int_out_bytes, &filt_out_bytes);

    let scene_sha = sha256_hex(&scene_bytes);
    let int_out_sha = sha256_hex(&int_out_bytes);
    let filt_out_sha = sha256_hex(&filt_out_bytes);
    let mesh3d_enabled = cfg!(feature = "mesh3d");

    // Live GPU sensitivity pin for `sub_texel_frac`: nudging `Camera2d.x` from `32.25` to `32.255`
    // at `scene_density: 2` shifts `frac.x` by `+0.01` (`0.50 -> 0.51`), leaving `texel_origin = (0, 0)`
    // (`SceneTarget`) AND `shift = (1, 2)` (`256x144` integer output) 100% unchanged while altering
    // the `192x108` sharp-bilinear composite (`nudged_filt_bytes != filt_out_bytes`)!
    {
        let (_vp_nudge, world_nudge, res_nudge) =
            build_2d_fixture_with_camera_and_density(Vec2::new(32.255, 18.375), 2);
        let mut rw_nudge = Resources::new();
        extract_look(&world_nudge, &res_nudge, &mut rw_nudge);
        extract_lighting(&world_nudge, &res_nudge, &mut rw_nudge);
        extract_sprites(&world_nudge, &res_nudge, &mut rw_nudge);
        extract_view_zoom(&world_nudge, &res_nudge, &mut rw_nudge);
        #[cfg(feature = "mesh3d")]
        engine_render::mesh3d::extract_mesh3d(&world_nudge, &res_nudge, &mut rw_nudge);

        let nudged_int_stats = renderer.render_frame(&rw_nudge, &res_nudge, &int_target);
        assert_eq!(nudged_int_stats.shift, FRAC_D2_EXPECTED_SHIFT);
        let nudged_scene_bytes =
            read_texture_rgba8(renderer.gpu(), renderer.scene_target().color_texture()).unwrap();
        let nudged_int_bytes = read_texture_rgba8(renderer.gpu(), &int_out_tex).unwrap();
        assert_eq!(
            nudged_scene_bytes, scene_bytes,
            "+0.01 sub_texel_frac nudge must leave SceneTarget byte-identical"
        );
        assert_eq!(
            nudged_int_bytes, int_out_bytes,
            "+0.01 sub_texel_frac nudge must leave 256x144 shift=(1,2) output byte-identical"
        );

        let _ = renderer.render_frame(&rw_nudge, &res_nudge, &filt_target);
        let nudged_filt_bytes = read_texture_rgba8(renderer.gpu(), &filt_out_tex).unwrap();
        assert_ne!(
            nudged_filt_bytes, filt_out_bytes,
            "+0.01 sub_texel_frac nudge must change 192x108 sharp-bilinear output bytes"
        );
        assert_ne!(
            sha256_hex(&nudged_filt_bytes),
            filt_out_sha,
            "+0.01 sub_texel_frac nudge must change 192x108 sharp-bilinear SHA-256"
        );
    }

    if strict_pinned {
        assert_eq!(
            scene_sha,
            EXPECTED_2D_FRAC_D2_SCENE_SHA256,
            "Frame 2 (frac_d2) SceneTarget SHA-256 mismatch on pinned driver backend={:?} (mesh3d={mesh3d_enabled})",
            renderer.gpu().backend()
        );
        assert_eq!(
            int_out_sha,
            EXPECTED_2D_FRAC_D2_OUTPUT_SHA256,
            "Frame 2 (frac_d2) 256x144 shifted output SHA-256 mismatch on pinned driver backend={:?} (mesh3d={mesh3d_enabled})",
            renderer.gpu().backend()
        );
        assert_eq!(
            filt_out_sha,
            EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256,
            "Frame 2 (frac_d2) 192x108 sharp-bilinear sub_texel_frac output SHA-256 mismatch on pinned driver backend={:?} (mesh3d={mesh3d_enabled})",
            renderer.gpu().backend()
        );
        println!(
            "[gpu_2d_cross_build_pin] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend={:?} mesh3d={mesh3d_enabled} name={:?} scene_sha256={scene_sha} output_sha256={int_out_sha} filt_output_sha256={filt_out_sha}",
            adapter_info.backend, adapter_info.name
        );
    } else {
        println!(
            "{}",
            format_unpinned_2d_frac_d2_sha256_skip_banner(
                "gpu_2d_cross_build_pin",
                &adapter_info,
                mesh3d_enabled,
                (&scene_sha, &int_out_sha, &filt_out_sha),
                "frame=frac_d2 conformant density-2 shift=(1,2) & sub_texel_frac=(0.5,0.75) invariants verified",
            )
        );
    }
}
