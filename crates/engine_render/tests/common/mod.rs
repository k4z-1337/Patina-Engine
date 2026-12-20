//! Shared fail-closed GPU backend verification, pinned-driver `SHA-256` policy, and
//! conformant-rasterizer two-frame 2D & Milestone `M4`/`M5`/`M6` 3D golden assertions for
//! `gpu_2d_cross_build_pin`, `gpu_3d_m2`, `gpu_3d_m3`, `gpu_3d_m4`, `gpu_3d_m5`, and `gpu_3d_m6`.
//!
//! Exact digests are pinned to one software rasterizer, `PINNED_REFERENCE`: any `llvmpipe`
//! adapter whose strings carry the exact `PINNED_LLVM_TOKEN`. A pinned adapter always runs
//! `STRICT`. Any other adapter prints the `SKIP` banner, or fails closed under
//! `PATINA_REQUIRE_PINNED_SHA256=1`, which is meant for the Homebase local GPU mirror and is never
//! set by hosted CI. Hosted CI (`ubuntu-24.04`, last recorded Mesa 25.2.8 / `LLVM 20.1.2`) is
//! unpinned, so it never enforces the exact digests; it only reports them in the `SKIP` banner.
//!
//! To re-record after a driver change: run the `mesh3d` GPU step on Vulkan and `GL` with
//! `PATINA_SIMULATE_UNPINNED_FOR_TEST=1`, copy each `*_sha256=` value from the `SKIP` banners,
//! confirm repeated runs (and one with `LP_NUM_THREADS=1`) print identical digests, then change
//! the constants and `PINNED_LLVM_TOKEN` together. Never re-record a 2D constant that the
//! CPU-synthesised frames check (the `gpu_2d_cross_build_pin` CPU self-test).
#![allow(dead_code)]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{
    Color, RenderLayer, Resources, ScalingMode, Transform, ViewportConfig, World, YSort,
};
use engine_render::{Camera2d, GpuContext, RenderSettings, Sprite, wgpu};
use glam::{IVec2, UVec2, Vec2};

/// Checked-in 64-hex `SHA-256` of Frame 1's `66×38` `Rgba8Unorm` `SceneTarget` (`10,032` bytes),
/// `STRICT` on the pinned reference (`PINNED_REFERENCE`) across `Vulkan` (Lavapipe) and `GL`.
/// Verified on Mesa 26.0.8 (`LLVM 21.1.8`) and unchanged on Mesa 26.2.4 (`LLVM 22.1.2`). It equals
/// the CPU-synthesised analytic frame, so never re-record it from GPU output.
pub const EXPECTED_2D_SCENE_SHA256: &str =
    "45f4d3b9ef7c85a11fdc58461f8f1d785f34fd65fdc0a7f7af8184400be504bb";

/// Checked-in 64-hex `SHA-256` of Frame 1's `128×72` `2×` `Rgba8Unorm` composite output (`36,864` bytes),
/// `STRICT` on the pinned reference (`PINNED_REFERENCE`) across `Vulkan` (Lavapipe) and `GL`.
/// Verified on Mesa 26.0.8 (`LLVM 21.1.8`) and unchanged on Mesa 26.2.4 (`LLVM 22.1.2`). It equals
/// the CPU-synthesised analytic frame, so never re-record it from GPU output.
pub const EXPECTED_2D_OUTPUT_SHA256: &str =
    "d1a5b420af3ab98d2ca252cd8662d3724da306d90e44cc506f58da0d973d1c91";

/// Checked-in 64-hex `SHA-256` of Frame 2's (`scene_density: 2`, fractional `Camera2d(32.25, 18.375)`)
/// `130×74` `Rgba8Unorm` `SceneTarget` (`38,480` bytes), `STRICT` on the pinned reference
/// (`PINNED_REFERENCE`) across `Vulkan` (Lavapipe) and `GL`.
/// Verified on Mesa 26.0.8 (`LLVM 21.1.8`) and unchanged on Mesa 26.2.4 (`LLVM 22.1.2`). It equals
/// the CPU-synthesised analytic frame, so never re-record it from GPU output.
pub const EXPECTED_2D_FRAC_D2_SCENE_SHA256: &str =
    "43dd6fc9f3cd4e141fbe3cbeab9124b5427b5212b348e6999af5db1e3aa24b85";

/// Checked-in 64-hex `SHA-256` of Frame 2's (`scene_density: 2`, fractional `Camera2d(32.25, 18.375)`,
/// `shift = (1, 2)`) `256×144` `Rgba8Unorm` composite output (`147,456` bytes), `STRICT` on
/// the pinned reference (`PINNED_REFERENCE`) across `Vulkan` (Lavapipe) and `GL`.
/// Verified on Mesa 26.0.8 (`LLVM 21.1.8`) and unchanged on Mesa 26.2.4 (`LLVM 22.1.2`). It equals
/// the CPU-synthesised analytic frame, so never re-record it from GPU output.
pub const EXPECTED_2D_FRAC_D2_OUTPUT_SHA256: &str =
    "5db01419dd22726de236b01b22c79e87aaaebdaa13144d1dd2317566d0dd97c5";

/// Checked-in 64-hex `SHA-256` of Frame 2's (`scene_density: 2`, fractional `Camera2d(32.25, 18.375)`,
/// `sub_texel_frac = (0.5, 0.75)`) `192×108` `1.5×` sharp-bilinear `Rgba8Unorm` composite output
/// (`82,944` bytes), `STRICT` on the pinned reference (`PINNED_REFERENCE`) across `Vulkan` and
/// `GL`. Verified on Mesa 26.0.8 (`LLVM 21.1.8`); unchanged on Mesa 26.2.4 (`LLVM 22.1.2`).
pub const EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256: &str =
    "e19466b74a28e780fba7c2b1be733db9cad409b4a176134ad5a2961c8deefe4f";

/// Checked-in 64-hex `SHA-256` of Milestone `M4`'s deterministic `320×180` 2-cascade `3×3` PCF
/// shadowed 3D courtyard output on the pinned reference (`PINNED_REFERENCE`) `Vulkan` (Lavapipe).
/// Re-recorded on Mesa 26.2.4 (`LLVM 22.1.2`); the Mesa 26.0.8 (`LLVM 21.1.8`) value was
/// `80d272cde5426ecdcf0f9408155b0bea11f75fa0dd13cb0b9bed9c53a12f2ae1`.
pub const EXPECTED_3D_M4_SHADOW_VULKAN_SHA256: &str =
    "eaa449d50092e3679724e155aaf36dca2593e3d693e52dd82ab7d7c7b1b8ffd3";

/// Checked-in 64-hex `SHA-256` of Milestone `M4`'s deterministic `320×180` 2-cascade `3×3` PCF
/// shadowed 3D courtyard output on the pinned reference (`PINNED_REFERENCE`) `GL`. Verified on
/// Mesa 26.0.8 (`LLVM 21.1.8`); unchanged on Mesa 26.2.4 (`LLVM 22.1.2`).
pub const EXPECTED_3D_M4_SHADOW_GL_SHA256: &str =
    "51502d048216f59a16a76eae5a8e73277ac298684c44395dedfdbab313409ed7";

/// Checked-in 64-hex `SHA-256` of Milestone `M5`'s deterministic `320×180` local-light +
/// MikkTSpace normal-map + emissive `PostBloom` 3D courtyard output on the pinned reference
/// (`PINNED_REFERENCE`) `Vulkan` (Lavapipe). Re-recorded on Mesa 26.2.4 (`LLVM 22.1.2`); the
/// Mesa 26.0.8 (`LLVM 21.1.8`) value was
/// `cc548b7fbe026d0eeda2ecab5cb40cc2122edb0ed50c2f3976a3964c8c2e69d1`.
pub const EXPECTED_3D_M5_VULKAN_SHA256: &str =
    "f1a7878c186ba450e2397aa14f20950497057e9677efa8c0dc883cd903e6d57a";

/// Checked-in 64-hex `SHA-256` of Milestone `M5`'s deterministic `320×180` local-light +
/// MikkTSpace normal-map + emissive `PostBloom` 3D courtyard output on the pinned reference
/// (`PINNED_REFERENCE`) `GL`. Verified on Mesa 26.0.8 (`LLVM 21.1.8`); unchanged on Mesa 26.2.4
/// (`LLVM 22.1.2`).
pub const EXPECTED_3D_M5_GL_SHA256: &str =
    "a4615269343641639872ff72ebdf5eb86f88345020f7f5062190218a9bb1955e";

/// Checked-in 64-hex `SHA-256` of Milestone `M6`'s deterministic `320×180` procedural sky-dome +
/// analytical 3D exponential height-fog (`Environment::weather().fog_density`) courtyard output
/// on the pinned reference (`PINNED_REFERENCE`) `Vulkan` (Lavapipe). Verified on Mesa 26.0.8
/// (`LLVM 21.1.8`); unchanged on Mesa 26.2.4 (`LLVM 22.1.2`).
pub const EXPECTED_3D_M6_VULKAN_SHA256: &str =
    "3bc44f797350a5ed0dcd363f8f1b7bab327b13fbad76b0a81b16d544b0122395";

/// Checked-in 64-hex `SHA-256` of Milestone `M6`'s deterministic `320×180` procedural sky-dome +
/// analytical 3D exponential height-fog (`Environment::weather().fog_density`) courtyard output
/// on the pinned reference (`PINNED_REFERENCE`) `GL`. Verified on Mesa 26.0.8 (`LLVM 21.1.8`);
/// unchanged on Mesa 26.2.4 (`LLVM 22.1.2`).
pub const EXPECTED_3D_M6_GL_SHA256: &str =
    "0cd09549cb7d4a0534f75bcfa9f0b2a680aa49d8e1692645c9781f0a3aa02b90";

pub const CANONICAL_LOGICAL_SIZE: UVec2 = UVec2::new(64, 36);
pub const CANONICAL_SCENE_SIZE: UVec2 = UVec2::new(66, 38);
pub const CANONICAL_OUTPUT_SIZE: UVec2 = UVec2::new(128, 72);

pub const FRAC_D2_CAMERA_POS: Vec2 = Vec2::new(32.25, 18.375);
pub const FRAC_D2_SCENE_SIZE: UVec2 = UVec2::new(130, 74);
pub const FRAC_D2_INT_OUTPUT_SIZE: UVec2 = UVec2::new(256, 144);
pub const FRAC_D2_FILT_OUTPUT_SIZE: UVec2 = UVec2::new(192, 108);
pub const FRAC_D2_EXPECTED_SHIFT: IVec2 = IVec2::new(1, 2);

pub const CANONICAL_CLEAR_RGBA: [u8; 4] = [17, 34, 51, 255];
pub const CORAL_RGBA: [u8; 4] = [221, 85, 51, 255];
pub const GOLD_RGBA: [u8; 4] = [238, 187, 34, 255];
pub const AZURE_RGBA: [u8; 4] = [51, 153, 238, 255];

/// Single authoritative actor table `(foot_x, foot_y, solid_rgba8)` shared across both ECS fixture
/// construction and CPU analytical buffer synthesis. Ordered with `GOLD` (`y=26`) before `CORAL`
/// (`y=22`) so ECS spawn order differs from `YSort` draw order.
pub const CANONICAL_ACTORS: [(i32, i32, [u8; 4]); 3] = [
    (25, 26, GOLD_RGBA),
    (22, 22, CORAL_RGBA),
    (44, 24, AZURE_RGBA),
];

/// Resolves the required `wgpu::Backend` fail-closed:
/// - Prefers non-empty `PATINA_EXPECT_GPU_BACKEND`; falls back to non-empty `WGPU_BACKEND`.
/// - Fails closed when neither is set.
/// - Explicitly rejects shorthand/API aliases (`"vk"`, `"gles"`, `"opengl"`) and multi/other
///   backends (`"dx12"`, `"vulkan,gl"`) with a clear error naming `"vulkan"` or `"gl"` and echoing
///   the raw un-lowercased environment value.
pub fn resolve_expected_backend(
    patina_expect: Option<&str>,
    wgpu_backend: Option<&str>,
) -> Result<(&'static str, wgpu::Backend), String> {
    let patina_non_empty = patina_expect.filter(|s| !s.trim().is_empty());
    let wgpu_non_empty = wgpu_backend.filter(|s| !s.trim().is_empty());
    let (source, raw_untrimmed) = match (patina_non_empty, wgpu_non_empty) {
        (Some(raw), _) => ("PATINA_EXPECT_GPU_BACKEND", raw),
        (None, Some(raw)) => ("WGPU_BACKEND", raw),
        (None, None) => {
            return Err(concat!(
                "GPU test fail-closed: neither PATINA_EXPECT_GPU_BACKEND nor WGPU_BACKEND is set; ",
                "set one explicitly to \"vulkan\" or \"gl\""
            )
            .to_string());
        }
    };
    match raw_untrimmed.trim().to_ascii_lowercase().as_str() {
        "vulkan" => Ok((source, wgpu::Backend::Vulkan)),
        "gl" => Ok((source, wgpu::Backend::Gl)),
        "vk" | "gles" | "opengl" => Err(format!(
            concat!(
                "GPU test fail-closed: unsupported backend alias {}={:?}; ",
                "aliases (\"vk\", \"gles\", \"opengl\") are rejected — specify exact \"vulkan\" or \"gl\""
            ),
            source, raw_untrimmed
        )),
        _ => Err(format!(
            "GPU test fail-closed: invalid {source}={raw_untrimmed:?}; expected exact \"vulkan\" or \"gl\""
        )),
    }
}

pub fn check_expected_backend(
    actual: wgpu::Backend,
    adapter_name: &str,
    patina_expect: Option<&str>,
    wgpu_backend: Option<&str>,
) -> Result<wgpu::Backend, String> {
    let (source, expected) = resolve_expected_backend(patina_expect, wgpu_backend)?;
    if actual == expected {
        Ok(expected)
    } else {
        Err(format!(
            "{source} required {expected:?} adapter, got {actual:?} ({adapter_name})"
        ))
    }
}

/// Exact `llvmpipe` LLVM token of the reference rasterizer the `EXPECTED_*_SHA256` goldens were
/// recorded or re-verified on (Homebase Mesa 26.2.4, Vulkan Lavapipe and `GL`). The pin identity
/// is this LLVM token only, not the Mesa release. Hosted `ubuntu-24.04` (last recorded Mesa
/// 25.2.8 / `LLVM 20.1.2`) is unpinned and prints the `SKIP` banner.
pub const PINNED_LLVM_TOKEN: &str = "LLVM 22.1.2";

/// The reference named by the strict-mode error and every unpinned `SKIP` banner. It contains
/// `PINNED_LLVM_TOKEN` (asserted in the `gpu_2d_cross_build_pin` CPU self-test).
pub const PINNED_REFERENCE: &str = "Mesa llvmpipe (LLVM 22.1.2)";

/// `true` when `s` contains a non-empty `token` that is not preceded by an ASCII alphanumeric or
/// `_` and not followed by a digit or `.`, so `LLVM 22.1.20`, `LLVM 22.1.2.1` and `XLLVM 22.1.2`
/// do not match `LLVM 22.1.2`. Indices are in-memory only and come from `match_indices`, so both
/// slice ends are char boundaries within `s`.
pub fn has_exact_version_token(s: &str, token: &str) -> bool {
    !token.is_empty()
        && s.match_indices(token).any(|(idx, matched)| {
            let before_ok = !s[..idx]
                .chars()
                .next_back()
                .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_');
            let after_ok = !s[idx + matched.len()..]
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_digit() || ch == '.');
            before_ok && after_ok
        })
}

/// Returns `true` only on the reference rasterizer: an `llvmpipe` adapter (Vulkan Lavapipe or
/// `GL`) whose `name`/`driver`/`driver_info` carry the exact `PINNED_LLVM_TOKEN`.
pub fn is_pinned_reference_llvmpipe(info: &wgpu::AdapterInfo) -> bool {
    let combined = format!("{} {} {}", info.name, info.driver, info.driver_info);
    combined.to_ascii_lowercase().contains("llvmpipe")
        && has_exact_version_token(&combined, PINNED_LLVM_TOKEN)
}

pub fn parse_require_pinned_sha256(raw: Option<&str>) -> Result<bool, String> {
    let Some(val) = raw else {
        return Ok(false);
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" => Ok(false),
        "1" | "true" => Ok(true),
        _ => Err(format!(
            "GPU test fail-closed: invalid PATINA_REQUIRE_PINNED_SHA256={val:?}; expected \"1\" or \"0\""
        )),
    }
}

pub fn parse_simulate_unpinned_for_test(raw: Option<&str>) -> Result<bool, String> {
    let Some(val) = raw else {
        return Ok(false);
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" => Ok(false),
        "1" | "true" => Ok(true),
        _ => Err(format!(
            "GPU test fail-closed: invalid PATINA_SIMULATE_UNPINNED_FOR_TEST={val:?}; expected \"1\" or \"0\""
        )),
    }
}

/// Evaluates whether strict 64-hex `SHA-256` verification runs for `info`, honouring test-only
/// `PATINA_SIMULATE_UNPINNED_FOR_TEST=1` so Homebase gate scripts can exercise **both** the live
/// `SKIP` banner path and `PATINA_REQUIRE_PINNED_SHA256=1` fail-closed rejection on real GPU runs.
pub fn enforce_pinned_sha256_policy_with_sim(
    info: &wgpu::AdapterInfo,
    raw_require: Option<&str>,
    raw_simulate_unpinned: Option<&str>,
) -> Result<bool, String> {
    let require_pinned = parse_require_pinned_sha256(raw_require)?;
    let simulated_unpinned = parse_simulate_unpinned_for_test(raw_simulate_unpinned)?;
    let is_pinned = !simulated_unpinned && is_pinned_reference_llvmpipe(info);
    if require_pinned && !is_pinned {
        return Err(format!(
            concat!(
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned {}, ",
                "got unpinned adapter (simulated_unpinned={}): ",
                "backend={:?} name={:?} driver={:?} driver_info={:?}; ",
                "fix: run on {}, unset PATINA_REQUIRE_PINNED_SHA256 to report digests ",
                "in the SKIP banner, ",
                "or re-record the EXPECTED_*_SHA256 goldens and PINNED_LLVM_TOKEN in ",
                "crates/engine_render/tests/common/mod.rs"
            ),
            PINNED_REFERENCE,
            simulated_unpinned,
            info.backend,
            info.name,
            info.driver,
            info.driver_info,
            PINNED_REFERENCE
        ));
    }
    Ok(is_pinned)
}

pub fn enforce_pinned_sha256_policy(
    info: &wgpu::AdapterInfo,
    raw_require: Option<&str>,
) -> Result<bool, String> {
    enforce_pinned_sha256_policy_with_sim(info, raw_require, None)
}

pub fn resolve_pinned_sha256_policy_from_env(info: &wgpu::AdapterInfo) -> bool {
    let raw_req = std::env::var("PATINA_REQUIRE_PINNED_SHA256").ok();
    let raw_sim = std::env::var("PATINA_SIMULATE_UNPINNED_FOR_TEST").ok();
    match enforce_pinned_sha256_policy_with_sim(info, raw_req.as_deref(), raw_sim.as_deref()) {
        Ok(pinned) => pinned,
        Err(msg) => panic!("{msg}"),
    }
}

pub fn gpu_with_info() -> (GpuContext, wgpu::AdapterInfo) {
    let patina_env = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let wgpu_env = std::env::var("WGPU_BACKEND").ok();
    let (source, expected) = resolve_expected_backend(patina_env.as_deref(), wgpu_env.as_deref())
        .unwrap_or_else(|msg| panic!("{msg}"));
    let gpu = pollster::block_on(GpuContext::new_headless(&RenderSettings::default()))
        .unwrap_or_else(|err| {
            panic!(
                "GPU test fail-closed: {source} requires a {expected:?} adapter, but no GPU adapter was found: {err}"
            )
        });
    let info = gpu.adapter.get_info();
    println!(
        "[gpu_backend] backend={:?} name={} driver={} driver_info={}",
        info.backend, info.name, info.driver, info.driver_info
    );
    if let Err(msg) = check_expected_backend(
        info.backend,
        &info.name,
        patina_env.as_deref(),
        wgpu_env.as_deref(),
    ) {
        panic!("{msg}");
    }
    (gpu, info)
}

pub fn gpu() -> GpuContext {
    gpu_with_info().0
}

/// Pure-Rust FIPS 180-4 `SHA-256` digest returning a 64-character lowercase hex string.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = u64::try_from(data.len())
        .ok()
        .and_then(|len| len.checked_mul(8))
        .expect("SHA-256 input length in bits must fit in u64 (FIPS 180-4 limit)");
    let padded_capacity = data
        .len()
        .checked_add(72)
        .expect("SHA-256 padded buffer capacity must fit in usize");
    let mut padded = Vec::with_capacity(padded_capacity);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().take(16).zip(chunk.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[inline]
pub fn canonical_ground_texel(gx: u32, gy: u32) -> [u8; 4] {
    [
        (17 * (2 + ((gx * 3 + gy * 5) % 6))) as u8,
        (17 * (5 + ((gx + gy * 2) % 6))) as u8,
        (17 * (3 + ((gx ^ gy) % 5))) as u8,
        255,
    ]
}

pub fn build_2d_fixture_with_camera_and_density(
    camera_pos: Vec2,
    scene_density: u32,
) -> (ViewportConfig, World, Resources) {
    let vp = ViewportConfig {
        internal_size: CANONICAL_LOGICAL_SIZE,
        scaling_mode: ScalingMode::Letterbox,
        scene_density,
        clear_color: Color::from_rgba8(
            CANONICAL_CLEAR_RGBA[0],
            CANONICAL_CLEAR_RGBA[1],
            CANONICAL_CLEAR_RGBA[2],
            CANONICAL_CLEAR_RGBA[3],
        ),
        ..ViewportConfig::default()
    };

    let mut assets = AssetServer::new("");
    let mut ground_rgba = Vec::with_capacity(48 * 24 * 4);
    for gy in 0..24u32 {
        for gx in 0..48u32 {
            ground_rgba.extend_from_slice(&canonical_ground_texel(gx, gy));
        }
    }
    let ground_img = assets.insert(ImageAsset {
        width: 48,
        height: 24,
        rgba8: ground_rgba,
    });

    let mut world = World::new();
    world.spawn((
        Sprite::new(ground_img).with_pivot(Vec2::ZERO),
        Transform::from_xy(8.0, 6.0),
        RenderLayer::GROUND,
    ));
    for (fx, fy, rgba) in CANONICAL_ACTORS {
        let img = assets.insert(ImageAsset::solid(8, 12, rgba));
        world.spawn((
            Sprite::new(img).with_pivot(Vec2::new(4.0, 12.0)),
            Transform::from_xy(fx as f32, fy as f32),
            RenderLayer::ACTORS,
            YSort::default(),
        ));
    }

    let mut res = Resources::new();
    res.insert(vp.clone());
    res.insert(Camera2d::new(camera_pos));
    res.insert(assets);
    (vp, world, res)
}

pub fn build_canonical_2d_fixture() -> (ViewportConfig, World, Resources) {
    build_2d_fixture_with_camera_and_density(Vec2::new(32.0, 18.0), 1)
}

/// Builds the second pinned 2D fixture (`scene_density: 2`, fractional `Camera2d(32.25, 18.375)`)
/// so `SceneView` snaps to `texel_origin = (0, 0)` with non-zero `frac = (0.5, 0.75)` on both axes,
/// directly exercising the `#[cfg]`-split `shift = (1, 2)` (`256×144` integer `2×` texel upscale)
/// and `sub_texel_frac = (0.5, 0.75)` (`192×108` `1.5×` sharp-bilinear composite) paths in
/// `crates/engine_render/src/renderer.rs`.
pub fn build_fractional_density2_2d_fixture() -> (ViewportConfig, World, Resources) {
    build_2d_fixture_with_camera_and_density(FRAC_D2_CAMERA_POS, 2)
}

#[inline]
fn rgba_at(buf: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
}

fn check_world_texel_in_scene_and_out(
    scene_bytes: &[u8],
    out_bytes: &[u8],
    wx: u32,
    wy: u32,
    expected: [u8; 4],
    label: &str,
) -> Result<(), String> {
    let (sx, sy) = (wx + 1, wy + 1);
    let got_scene = rgba_at(scene_bytes, CANONICAL_SCENE_SIZE.x, sx, sy);
    if got_scene != expected {
        return Err(format!(
            "{label}: SceneTarget({sx}, {sy}) [world ({wx}, {wy})] expected {expected:?}, got {got_scene:?}"
        ));
    }
    for dy in 0..2u32 {
        for dx in 0..2u32 {
            let (ox, oy) = (wx * 2 + dx, wy * 2 + dy);
            let got_out = rgba_at(out_bytes, CANONICAL_OUTPUT_SIZE.x, ox, oy);
            if got_out != expected {
                return Err(format!(
                    "{label}: Output({ox}, {oy}) [2x of world ({wx}, {wy})] expected {expected:?}, got {got_out:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Validates concrete conformant-rasterizer pixel invariants on Frame 1 (`66×38` `SceneTarget`
/// and `128×72` `2×` nearest upscale) unconditionally before any driver-specific `SHA-256` check.
pub fn check_conformant_canonical_2d_frame(
    scene_bytes: &[u8],
    out_bytes: &[u8],
) -> Result<(), String> {
    let expected_scene_len = (CANONICAL_SCENE_SIZE.x * CANONICAL_SCENE_SIZE.y * 4) as usize;
    let expected_out_len = (CANONICAL_OUTPUT_SIZE.x * CANONICAL_OUTPUT_SIZE.y * 4) as usize;
    if scene_bytes.len() != expected_scene_len {
        return Err(format!(
            "SceneTarget byte length {} != expected {expected_scene_len}",
            scene_bytes.len()
        ));
    }
    if out_bytes.len() != expected_out_len {
        return Err(format!(
            "Output byte length {} != expected {expected_out_len}",
            out_bytes.len()
        ));
    }

    // 1. Entire 1 px outer margin ring on SceneTarget (66x38) must remain untouched clear colour.
    for sx in 0..CANONICAL_SCENE_SIZE.x {
        for sy in [0u32, CANONICAL_SCENE_SIZE.y - 1] {
            let got = rgba_at(scene_bytes, CANONICAL_SCENE_SIZE.x, sx, sy);
            if got != CANONICAL_CLEAR_RGBA {
                return Err(format!(
                    "SceneTarget 1px margin ring dirty at ({sx}, {sy}): expected {CANONICAL_CLEAR_RGBA:?}, got {got:?}"
                ));
            }
        }
    }
    for sy in 0..CANONICAL_SCENE_SIZE.y {
        for sx in [0u32, CANONICAL_SCENE_SIZE.x - 1] {
            let got = rgba_at(scene_bytes, CANONICAL_SCENE_SIZE.x, sx, sy);
            if got != CANONICAL_CLEAR_RGBA {
                return Err(format!(
                    "SceneTarget 1px margin ring dirty at ({sx}, {sy}): expected {CANONICAL_CLEAR_RGBA:?}, got {got:?}"
                ));
            }
        }
    }

    // 2. Inner clear backdrop & 1 px ground sprite boundary transitions (ground at world 8..56 x 6..30).
    for (wx, wy, expected, label) in [
        (0, 0, CANONICAL_CLEAR_RGBA, "backdrop_top_left_corner"),
        (63, 35, CANONICAL_CLEAR_RGBA, "backdrop_bottom_right_corner"),
        (7, 6, CANONICAL_CLEAR_RGBA, "ground_left_exterior"),
        (8, 5, CANONICAL_CLEAR_RGBA, "ground_top_exterior"),
        (
            8,
            6,
            canonical_ground_texel(0, 0),
            "ground_top_left_interior",
        ),
        (
            55,
            29,
            canonical_ground_texel(47, 23),
            "ground_bottom_right_interior",
        ),
        (56, 29, CANONICAL_CLEAR_RGBA, "ground_right_exterior"),
        (55, 30, CANONICAL_CLEAR_RGBA, "ground_bottom_exterior"),
        (
            33,
            16,
            canonical_ground_texel(25, 10),
            "ground_open_interior_sample",
        ),
    ] {
        check_world_texel_in_scene_and_out(scene_bytes, out_bytes, wx, wy, expected, label)?;
    }

    // 3. Y-sort overlap: gold (foot 25,26 -> 21..29 x 14..26) MUST occlude coral (foot 22,22 -> 18..26 x 10..22).
    for (wx, wy, expected, label) in [
        (
            23,
            18,
            GOLD_RGBA,
            "ysort_overlap_center_gold_wins_over_coral",
        ),
        (21, 14, GOLD_RGBA, "ysort_overlap_top_left_gold_edge"),
        (20, 18, CORAL_RGBA, "coral_visible_1px_left_of_gold_overlap"),
        (23, 13, CORAL_RGBA, "coral_visible_1px_above_gold_overlap"),
    ] {
        check_world_texel_in_scene_and_out(scene_bytes, out_bytes, wx, wy, expected, label)?;
    }

    // 4. Tight 1 px interior vs exterior transitions on ALL FOUR edges of coral, gold, and azure!
    // Coral: world [18..26, 10..22] (right edge above gold at y=11; bottom edge left of gold at x=19)
    for (wx, wy, expected, label) in [
        (18, 10, CORAL_RGBA, "coral_top_left_interior"),
        (
            17,
            10,
            canonical_ground_texel(9, 4),
            "coral_left_1px_exterior",
        ),
        (
            18,
            9,
            canonical_ground_texel(10, 3),
            "coral_top_1px_exterior",
        ),
        (25, 11, CORAL_RGBA, "coral_right_interior_above_gold"),
        (
            26,
            11,
            canonical_ground_texel(18, 5),
            "coral_right_1px_exterior",
        ),
        (19, 21, CORAL_RGBA, "coral_bottom_interior_left_of_gold"),
        (
            19,
            22,
            canonical_ground_texel(11, 16),
            "coral_bottom_1px_exterior",
        ),
    ] {
        check_world_texel_in_scene_and_out(scene_bytes, out_bytes, wx, wy, expected, label)?;
    }

    // Gold: world [21..29, 14..26]
    for (wx, wy, expected, label) in [
        (28, 25, GOLD_RGBA, "gold_bottom_right_interior"),
        (
            29,
            25,
            canonical_ground_texel(21, 19),
            "gold_right_1px_exterior",
        ),
        (
            28,
            26,
            canonical_ground_texel(20, 20),
            "gold_bottom_1px_exterior",
        ),
    ] {
        check_world_texel_in_scene_and_out(scene_bytes, out_bytes, wx, wy, expected, label)?;
    }

    // Azure: world [40..48, 12..24]
    for (wx, wy, label) in [
        (40, 12, "azure_top_left_interior"),
        (47, 12, "azure_top_right_interior"),
        (40, 23, "azure_bottom_left_interior"),
        (47, 23, "azure_bottom_right_interior"),
    ] {
        check_world_texel_in_scene_and_out(scene_bytes, out_bytes, wx, wy, AZURE_RGBA, label)?;
    }
    for (wx, wy, label) in [
        (39, 12, "azure_left_1px_exterior"),
        (48, 12, "azure_right_1px_exterior"),
        (40, 11, "azure_top_1px_exterior"),
        (47, 24, "azure_bottom_1px_exterior"),
    ] {
        check_world_texel_in_scene_and_out(
            scene_bytes,
            out_bytes,
            wx,
            wy,
            canonical_ground_texel(wx - 8, wy - 6),
            label,
        )?;
    }

    Ok(())
}

pub fn assert_conformant_canonical_2d_frame(scene_bytes: &[u8], out_bytes: &[u8]) {
    if let Err(msg) = check_conformant_canonical_2d_frame(scene_bytes, out_bytes) {
        panic!("conformant 2D rasterizer assertion failed: {msg}");
    }
}

/// Validates conformant-rasterizer pixel invariants on Frame 2 (`scene_density: 2`, fractional
/// `Camera2d(32.25, 18.375)`):
/// 1. `130×74` `SceneTarget` `1 px` outer clear margin ring + `2×`-density actor/Y-sort/coral-edge texels.
/// 2. `256×144` integer `2×` composite output shifted by exact `shift = (1, 2)` physical pixels
///    (proving `shift != (0, 0)` on both X and Y axes!).
/// 3. `192×108` (`3×` logical, `1.5×` `SceneTarget`) sharp-bilinear composite output driven by
///    `sub_texel_frac = (0.5, 0.75)` (proving pixel `(55, 29)` shifts onto `CORAL_RGBA` whereas
///    `sub_texel_frac = (0, 0)` would sample pure ground at `(55, 29)`!).
pub fn check_conformant_fractional_density2_2d_frame(
    scene_bytes: &[u8],
    int_out_bytes: &[u8],
    filt_out_bytes: &[u8],
) -> Result<(), String> {
    let exp_scene = (FRAC_D2_SCENE_SIZE.x * FRAC_D2_SCENE_SIZE.y * 4) as usize;
    let exp_int = (FRAC_D2_INT_OUTPUT_SIZE.x * FRAC_D2_INT_OUTPUT_SIZE.y * 4) as usize;
    let exp_filt = (FRAC_D2_FILT_OUTPUT_SIZE.x * FRAC_D2_FILT_OUTPUT_SIZE.y * 4) as usize;
    if scene_bytes.len() != exp_scene {
        return Err(format!(
            "FRAC_D2 SceneTarget len {} != {exp_scene}",
            scene_bytes.len()
        ));
    }
    if int_out_bytes.len() != exp_int {
        return Err(format!(
            "FRAC_D2 256x144 output len {} != {exp_int}",
            int_out_bytes.len()
        ));
    }
    if filt_out_bytes.len() != exp_filt {
        return Err(format!(
            "FRAC_D2 192x108 output len {} != {exp_filt}",
            filt_out_bytes.len()
        ));
    }

    // 1. 1 px outer clear margin ring on 130x74 SceneTarget.
    for sx in 0..FRAC_D2_SCENE_SIZE.x {
        for sy in [0u32, FRAC_D2_SCENE_SIZE.y - 1] {
            let got = rgba_at(scene_bytes, FRAC_D2_SCENE_SIZE.x, sx, sy);
            if got != CANONICAL_CLEAR_RGBA {
                return Err(format!(
                    "FRAC_D2 margin ring dirty at ({sx}, {sy}): {got:?}"
                ));
            }
        }
    }
    for sy in 0..FRAC_D2_SCENE_SIZE.y {
        for sx in [0u32, FRAC_D2_SCENE_SIZE.x - 1] {
            let got = rgba_at(scene_bytes, FRAC_D2_SCENE_SIZE.x, sx, sy);
            if got != CANONICAL_CLEAR_RGBA {
                return Err(format!(
                    "FRAC_D2 margin ring dirty at ({sx}, {sy}): {got:?}"
                ));
            }
        }
    }

    // 2. SceneTarget 2x-density texels (coral [37..53, 21..45], gold [43..59, 29..53], azure [81..97, 25..49]).
    for (sx, sy, expected, label) in [
        (37, 21, CORAL_RGBA, "d2_coral_top_left_in"),
        (
            36,
            21,
            canonical_ground_texel(9, 4),
            "d2_coral_left_1px_out",
        ),
        (
            37,
            20,
            canonical_ground_texel(10, 3),
            "d2_coral_top_1px_out",
        ),
        (52, 23, CORAL_RGBA, "d2_coral_right_in"),
        (
            53,
            23,
            canonical_ground_texel(18, 5),
            "d2_coral_right_1px_out",
        ),
        (39, 44, CORAL_RGBA, "d2_coral_bottom_in"),
        (
            39,
            45,
            canonical_ground_texel(11, 16),
            "d2_coral_bottom_1px_out",
        ),
        (45, 35, GOLD_RGBA, "d2_ysort_gold_wins_over_coral"),
        (81, 25, AZURE_RGBA, "d2_azure_top_left_in"),
        (96, 48, AZURE_RGBA, "d2_azure_bottom_right_in"),
    ] {
        let got = rgba_at(scene_bytes, FRAC_D2_SCENE_SIZE.x, sx, sy);
        if got != expected {
            return Err(format!(
                "{label} at SceneTarget({sx}, {sy}): expected {expected:?}, got {got:?}"
            ));
        }
    }

    // 3. 256x144 integer composite `shift = (1, 2)` 1-physical-pixel edge bracket:
    //    `texel = ((ox, oy) + (1, 2)) / 2 + (1, 1)`:
    //    - Coral top-left SceneTarget(37, 21) lands at Output(71, 38), whereas Output(70, 38) samples
    //      SceneTarget(36, 21) = ground(9, 4) and Output(71, 37) samples SceneTarget(37, 20) = ground(10, 3)!
    //    - Coral bottom-right-above-gold SceneTarget(52, 23) ends at Output(102, 42), while Output(103, 42)
    //      samples SceneTarget(53, 23) = ground(18, 5)!
    //    - Gold bottom-right SceneTarget(58, 52) ends at Output(114, 100), while Output(115, 100) samples
    //      SceneTarget(59, 52) = ground(21, 19) and Output(114, 101) samples SceneTarget(58, 53) = ground(20, 20)!
    for (ox, oy, expected, label) in [
        (71, 38, CORAL_RGBA, "d2_int_shifted_coral_top_left_in"),
        (
            70,
            38,
            canonical_ground_texel(9, 4),
            "d2_int_shifted_coral_left_1px_out",
        ),
        (
            71,
            37,
            canonical_ground_texel(10, 3),
            "d2_int_shifted_coral_top_1px_out",
        ),
        (102, 42, CORAL_RGBA, "d2_int_shifted_coral_right_in"),
        (
            103,
            42,
            canonical_ground_texel(18, 5),
            "d2_int_shifted_coral_right_1px_out",
        ),
        (114, 101, GOLD_RGBA, "d2_int_shifted_gold_bottom_right_in"),
        (
            115,
            101,
            canonical_ground_texel(21, 19),
            "d2_int_shifted_gold_right_1px_out",
        ),
        (
            114,
            102,
            canonical_ground_texel(20, 20),
            "d2_int_shifted_gold_bottom_1px_out",
        ),
    ] {
        let got = rgba_at(int_out_bytes, FRAC_D2_INT_OUTPUT_SIZE.x, ox, oy);
        if got != expected {
            return Err(format!(
                "{label} at Output256x144({ox}, {oy}): expected {expected:?}, got {got:?}"
            ));
        }
    }

    // 4. 192x108 sharp-bilinear `sub_texel_frac = (0.5, 0.75)` pin:
    //    At (55, 29), `sub_texel_frac = (0.5, 0.75)` shifts sampling onto SceneTarget y=21 (CORAL_RGBA),
    //    whereas `sub_texel_frac = (0, 0)` would sample SceneTarget y=20 (`canonical_ground_texel(10, 3)`).
    for (ox, oy, expected, label) in [
        (0, 0, CANONICAL_CLEAR_RGBA, "d2_filt_clear_corner"),
        (
            55,
            27,
            canonical_ground_texel(10, 3),
            "d2_filt_ground_above_shifted_coral",
        ),
        (
            55,
            29,
            CORAL_RGBA,
            "d2_filt_sub_texel_frac_shifted_coral_top_edge",
        ),
        (70, 52, GOLD_RGBA, "d2_filt_gold_interior"),
        (130, 52, AZURE_RGBA, "d2_filt_azure_interior"),
    ] {
        let got = rgba_at(filt_out_bytes, FRAC_D2_FILT_OUTPUT_SIZE.x, ox, oy);
        let max_channel_diff = (0..4)
            .map(|c| got[c].abs_diff(expected[c]))
            .max()
            .unwrap_or(0);
        if max_channel_diff > 1 {
            return Err(format!(
                "{label} at Output192x108({ox}, {oy}): expected {expected:?} (±1), got {got:?}"
            ));
        }
    }

    Ok(())
}

pub fn assert_conformant_fractional_density2_2d_frame(
    scene_bytes: &[u8],
    int_out_bytes: &[u8],
    filt_out_bytes: &[u8],
) {
    if let Err(msg) =
        check_conformant_fractional_density2_2d_frame(scene_bytes, int_out_bytes, filt_out_bytes)
    {
        panic!("conformant fractional-camera density-2 2D assertion failed: {msg}");
    }
}

/// CPU analytical synthesis of Frame 1 (`66×38` `SceneTarget` and `128×72` `Output`).
pub fn synthesize_canonical_2d_buffers(
    actor_shift: IVec2,
    reverse_ysort: bool,
) -> (Vec<u8>, Vec<u8>) {
    let (sw, sh) = (
        CANONICAL_SCENE_SIZE.x as usize,
        CANONICAL_SCENE_SIZE.y as usize,
    );
    let mut scene = vec![CANONICAL_CLEAR_RGBA; sw * sh];

    for gy in 0..24u32 {
        for gx in 0..48u32 {
            let (wx, wy) = (8 + gx, 6 + gy);
            let (sx, sy) = ((wx + 1) as usize, (wy + 1) as usize);
            scene[sy * sw + sx] = canonical_ground_texel(gx, gy);
        }
    }

    let mut actors = CANONICAL_ACTORS;
    actors.sort_by_key(|a| if reverse_ysort { -a.1 } else { a.1 });
    for (fx, fy, rgba) in actors {
        for ay in 0..12i32 {
            for ax in 0..8i32 {
                let wx = fx - 4 + ax + actor_shift.x;
                let wy = fy - 12 + ay + actor_shift.y;
                let sx = wx + 1;
                let sy = wy + 1;
                if (1..65).contains(&sx) && (1..37).contains(&sy) {
                    scene[(sy as usize) * sw + (sx as usize)] = rgba;
                }
            }
        }
    }

    let mut scene_bytes = Vec::with_capacity(sw * sh * 4);
    for px in &scene {
        scene_bytes.extend_from_slice(px);
    }

    let (ow, oh) = (
        CANONICAL_OUTPUT_SIZE.x as usize,
        CANONICAL_OUTPUT_SIZE.y as usize,
    );
    let mut out_bytes = Vec::with_capacity(ow * oh * 4);
    for oy in 0..oh {
        let sy = 1 + (oy / 2);
        for ox in 0..ow {
            let sx = 1 + (ox / 2);
            out_bytes.extend_from_slice(&scene[sy * sw + sx]);
        }
    }
    (scene_bytes, out_bytes)
}

/// CPU analytical synthesis of Frame 2 (`130×74` `SceneTarget` and `256×144` shifted `Output`).
pub fn synthesize_fractional_density2_2d_buffers(
    actor_shift: IVec2,
    composite_shift: IVec2,
    reverse_ysort: bool,
) -> (Vec<u8>, Vec<u8>) {
    let (sw, sh) = (FRAC_D2_SCENE_SIZE.x as usize, FRAC_D2_SCENE_SIZE.y as usize);
    let mut scene = vec![CANONICAL_CLEAR_RGBA; sw * sh];

    for gy in 0..24u32 {
        for gx in 0..48u32 {
            let c = canonical_ground_texel(gx, gy);
            let sx0 = (1 + 2 * (8 + gx)) as usize;
            let sy0 = (1 + 2 * (6 + gy)) as usize;
            for dy in 0..2usize {
                for dx in 0..2usize {
                    scene[(sy0 + dy) * sw + (sx0 + dx)] = c;
                }
            }
        }
    }

    let mut actors = CANONICAL_ACTORS;
    actors.sort_by_key(|a| if reverse_ysort { -a.1 } else { a.1 });
    for (fx, fy, rgba) in actors {
        let sx0 = 1 + 2 * (fx - 4) + actor_shift.x;
        let sy0 = 1 + 2 * (fy - 12) + actor_shift.y;
        for ay in 0..24i32 {
            for ax in 0..16i32 {
                let sx = sx0 + ax;
                let sy = sy0 + ay;
                if (1..129).contains(&sx) && (1..73).contains(&sy) {
                    scene[(sy as usize) * sw + (sx as usize)] = rgba;
                }
            }
        }
    }

    let mut scene_bytes = Vec::with_capacity(sw * sh * 4);
    for px in &scene {
        scene_bytes.extend_from_slice(px);
    }

    let (ow, oh) = (
        FRAC_D2_INT_OUTPUT_SIZE.x as usize,
        FRAC_D2_INT_OUTPUT_SIZE.y as usize,
    );
    let mut out_bytes = Vec::with_capacity(ow * oh * 4);
    for oy in 0..oh {
        let sy =
            ((oy as i32 + composite_shift.y).div_euclid(2) + 1).clamp(0, sh as i32 - 1) as usize;
        for ox in 0..ow {
            let sx = ((ox as i32 + composite_shift.x).div_euclid(2) + 1).clamp(0, sw as i32 - 1)
                as usize;
            out_bytes.extend_from_slice(&scene[sy * sw + sx]);
        }
    }
    (scene_bytes, out_bytes)
}

pub fn sample_adapter_info(
    name: &str,
    driver: &str,
    driver_info: &str,
    backend: wgpu::Backend,
) -> wgpu::AdapterInfo {
    wgpu::AdapterInfo {
        name: name.to_string(),
        vendor: 0,
        device: 0,
        device_type: wgpu::DeviceType::Cpu,
        device_pci_bus_id: String::new(),
        driver: driver.to_string(),
        driver_info: driver_info.to_string(),
        backend,
        subgroup_min_size: 4,
        subgroup_max_size: 64,
        transient_saves_memory: None,
        limit_bucket: None,
    }
}

/// Rewrites a caller's "pins verified" note to "invariants verified", so an unpinned `SKIP`
/// banner never claims that exact pins were verified.
fn sanitize_unpinned_invariants_note(note: &str) -> String {
    note.replace("pins verified", "invariants verified")
        .replace("pins +", "invariants +")
}

/// Formats the centralized informative `SKIP` banner printed on unpinned adapters/drivers
/// (including GitHub Actions `ubuntu-24.04` software Mesa, last recorded Mesa 25.2.8 /
/// `LLVM 20.1.2`, and `PATINA_SIMULATE_UNPINNED_FOR_TEST=1` probes), using single-space separators
/// (`concat!`) and reporting both `scene_sha256` and `output_sha256` alongside
/// `digest_matches_pinned=<bool>` and the pinned reference (`PINNED_REFERENCE`).
pub fn format_unpinned_2d_sha256_skip_banner_expected(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    mesh3d_enabled: bool,
    (scene_sha, out_sha): (&str, &str),
    (expected_scene_sha, expected_out_sha): (&str, &str),
    verified_invariants_note: &str,
) -> String {
    let digest_matches_pinned = scene_sha == expected_scene_sha && out_sha == expected_out_sha;
    let clean_note = sanitize_unpinned_invariants_note(verified_invariants_note);
    format!(
        concat!(
            "[{}] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d={} name={:?} driver={:?} driver_info={:?} ",
            "scene_sha256={} output_sha256={} ",
            "digest_matches_pinned={} ",
            "({}; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        suite_tag,
        info.backend,
        mesh3d_enabled,
        info.name,
        info.driver,
        info.driver_info,
        scene_sha,
        out_sha,
        digest_matches_pinned,
        clean_note,
        PINNED_REFERENCE,
    )
}

pub fn format_unpinned_2d_sha256_skip_banner(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    mesh3d_enabled: bool,
    scene_sha: &str,
    out_sha: &str,
    verified_invariants_note: &str,
) -> String {
    format_unpinned_2d_sha256_skip_banner_expected(
        suite_tag,
        info,
        mesh3d_enabled,
        (scene_sha, out_sha),
        (EXPECTED_2D_SCENE_SHA256, EXPECTED_2D_OUTPUT_SHA256),
        verified_invariants_note,
    )
}

/// Formats the single-space `SKIP` banner for Frame 2 (`frac_d2`), reporting all three digests
/// (`scene_sha256`, `output_sha256`, and `filt_output_sha256`) and requiring all three to match
/// for `digest_matches_pinned=true`, without ever claiming `"pins verified"` on unpinned adapters.
pub fn format_unpinned_2d_frac_d2_sha256_skip_banner(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    mesh3d_enabled: bool,
    (scene_sha, int_out_sha, filt_out_sha): (&str, &str, &str),
    verified_invariants_note: &str,
) -> String {
    let digest_matches_pinned = scene_sha == EXPECTED_2D_FRAC_D2_SCENE_SHA256
        && int_out_sha == EXPECTED_2D_FRAC_D2_OUTPUT_SHA256
        && filt_out_sha == EXPECTED_2D_FRAC_D2_FILT_OUTPUT_SHA256;
    let clean_note = sanitize_unpinned_invariants_note(verified_invariants_note);
    format!(
        concat!(
            "[{}] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d={} name={:?} driver={:?} driver_info={:?} ",
            "scene_sha256={} output_sha256={} filt_output_sha256={} ",
            "digest_matches_pinned={} ",
            "({}; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        suite_tag,
        info.backend,
        mesh3d_enabled,
        info.name,
        info.driver,
        info.driver_info,
        scene_sha,
        int_out_sha,
        filt_out_sha,
        digest_matches_pinned,
        clean_note,
        PINNED_REFERENCE,
    )
}

/// Formats the single-space `SKIP` banner for Milestone `M4`'s 3D shadow golden on unpinned adapters.
pub fn format_unpinned_3d_m4_shadow_sha256_skip_banner(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    shadow_out_sha: &str,
    verified_invariants_note: &str,
) -> String {
    let expected = match info.backend {
        wgpu::Backend::Gl => EXPECTED_3D_M4_SHADOW_GL_SHA256,
        _ => EXPECTED_3D_M4_SHADOW_VULKAN_SHA256,
    };
    let digest_matches_pinned = shadow_out_sha == expected;
    let clean_note = sanitize_unpinned_invariants_note(verified_invariants_note);
    format!(
        concat!(
            "[{}] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d=true name={:?} driver={:?} driver_info={:?} ",
            "shadow_3d_output_sha256={} ",
            "digest_matches_pinned={} ",
            "({}; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        suite_tag,
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        shadow_out_sha,
        digest_matches_pinned,
        clean_note,
        PINNED_REFERENCE,
    )
}

/// Formats the single-space `SKIP` banner for Milestone `M5`'s 3D local-lights + normal-map +
/// emissive `PostBloom` golden on unpinned adapters.
pub fn format_unpinned_3d_m5_sha256_skip_banner(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    m5_out_sha: &str,
    verified_invariants_note: &str,
) -> String {
    let expected = match info.backend {
        wgpu::Backend::Gl => EXPECTED_3D_M5_GL_SHA256,
        _ => EXPECTED_3D_M5_VULKAN_SHA256,
    };
    let digest_matches_pinned = m5_out_sha == expected;
    let clean_note = sanitize_unpinned_invariants_note(verified_invariants_note);
    format!(
        concat!(
            "[{}] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d=true name={:?} driver={:?} driver_info={:?} ",
            "m5_3d_output_sha256={} ",
            "digest_matches_pinned={} ",
            "({}; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        suite_tag,
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        m5_out_sha,
        digest_matches_pinned,
        clean_note,
        PINNED_REFERENCE,
    )
}

/// M7 output hashes are common across both pinned backends. Unpinned runs
/// still enforce the aperture, edge coverage, blend, grade and UI checks.
pub fn unpinned_m7_banner(
    info: &wgpu::AdapterInfo,
    label: &str,
    actual: &str,
    expected: &str,
) -> String {
    format!(
        concat!(
            "[gpu_3d_m7] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d=true name={:?} driver={:?} driver_info={:?} ",
            "frame={} m7_3d_output_sha256={} digest_matches_pinned={} ",
            "(pixel assertions active; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        sanitize_unpinned_invariants_note(label),
        actual,
        actual == expected,
        PINNED_REFERENCE,
    )
}

/// Formats the single-space `SKIP` banner for Milestone `M6`'s 3D procedural sky-dome +
/// analytical exponential height-fog golden on unpinned adapters.
pub fn format_unpinned_3d_m6_sha256_skip_banner(
    suite_tag: &str,
    info: &wgpu::AdapterInfo,
    m6_out_sha: &str,
    verified_invariants_note: &str,
) -> String {
    let expected = match info.backend {
        wgpu::Backend::Gl => EXPECTED_3D_M6_GL_SHA256,
        _ => EXPECTED_3D_M6_VULKAN_SHA256,
    };
    let digest_matches_pinned = m6_out_sha == expected;
    let clean_note = sanitize_unpinned_invariants_note(verified_invariants_note);
    format!(
        concat!(
            "[{}] SKIP exact SHA-256 digest check on unpinned adapter/driver: ",
            "backend={:?} mesh3d=true name={:?} driver={:?} driver_info={:?} ",
            "m6_3d_output_sha256={} ",
            "digest_matches_pinned={} ",
            "({}; exact SHA-256 pins not enforced on unpinned adapter, reference {})"
        ),
        suite_tag,
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        m6_out_sha,
        digest_matches_pinned,
        clean_note,
        PINNED_REFERENCE,
    )
}
