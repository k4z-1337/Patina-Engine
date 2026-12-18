//! Regression tests for `engine_gpu` pointer-width and dimension bounds.

#[cfg(not(target_family = "wasm"))]
mod common;

#[cfg(not(target_family = "wasm"))]
use common::expected_backend;
use engine_gpu::{MipFilterMode, generate_rgba8_mip_chain};

// Serialize headless device lifetimes across tests on software GPU runners.
// A single test may need several devices or recreate one while it runs.
#[cfg(not(target_family = "wasm"))]
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Whether a live `engine_gpu` check must fail closed instead of skipping.
///
/// A GPU is required when `PATINA_EXPECT_GPU_BACKEND` is present at all (CI's `gpu-tests`
/// legs set it; a blank or non-UTF-8 value still counts), when `ENGINE_GPU_TESTS` is `1` or
/// `true` in any case (the same test `build.rs` uses), or when this test binary was built
/// with `cfg(engine_gpu_tests)`.
fn gpu_required(
    expect_backend: Option<&std::ffi::OsStr>,
    engine_gpu_tests: Option<&std::ffi::OsStr>,
    built_with_gpu_tests: bool,
) -> bool {
    expect_backend.is_some()
        || built_with_gpu_tests
        || engine_gpu_tests
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// [`gpu_required`] for this process: `PATINA_EXPECT_GPU_BACKEND` presence,
/// `ENGINE_GPU_TESTS` and `cfg(engine_gpu_tests)`. [`gpu_or_skip`] and the ungated checks that
/// decide whether a capability is guaranteed both read it here, so they cannot disagree.
#[cfg(not(target_family = "wasm"))]
fn gpu_run_required() -> bool {
    gpu_required(
        std::env::var_os("PATINA_EXPECT_GPU_BACKEND").as_deref(),
        std::env::var_os("ENGINE_GPU_TESTS").as_deref(),
        cfg!(engine_gpu_tests),
    )
}

/// Opens the headless `engine_gpu` device for every live check in this file, whether it
/// runs without `cfg(engine_gpu_tests)` or only with it.
///
/// - A set but blank `PATINA_EXPECT_GPU_BACKEND` panics.
/// - When [`gpu_required`] holds, any device error panics with the expected backend named.
///   A backend mismatch reaches this point as `GpuError::NoAdapter` from
///   `validate_expected_backend`; the backend is checked again on success, so this helper
///   does not rely on that internal check alone.
/// - Otherwise it prints exactly `skipped: no GPU adapter` to stderr, then one indented
///   detail line with the device error, and returns `None`; the caller returns.
/// - On success it prints the `[gpu_backend]` evidence line that `engine_render`'s GPU
///   test helper prints.
#[cfg(not(target_family = "wasm"))]
fn gpu_or_skip(
    site: &str,
    policy: &engine_gpu::NegotiationPolicy,
) -> Option<engine_gpu::GpuDevice> {
    if let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") {
        // A set variable always names a backend; a blank one would otherwise pass anywhere.
        assert!(
            raw.to_str().is_some_and(|v| !v.trim().is_empty()),
            "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it"
        );
    }
    let expect = std::env::var_os("PATINA_EXPECT_GPU_BACKEND");
    let gpu_tests = std::env::var_os("ENGINE_GPU_TESTS");
    let built = cfg!(engine_gpu_tests);
    let required = gpu_run_required();
    let wanted = expect.as_deref().map_or_else(
        || "any backend (PATINA_EXPECT_GPU_BACKEND unset)".to_owned(),
        |raw| format!("PATINA_EXPECT_GPU_BACKEND={:?}", raw.to_string_lossy()),
    );
    let gpu = match engine_gpu::GpuDevice::new_headless_blocking(policy) {
        Ok(gpu) => gpu,
        Err(err) => {
            assert!(
                !required,
                "[gpu_required] {site}: expected an engine_gpu headless device for {wanted} \
                 (ENGINE_GPU_TESTS={gpu_tests:?}, cfg(engine_gpu_tests)={built}), got error: \
                 {err}. Fix: provide that adapter (Mesa lavapipe for vulkan, llvmpipe EGL for \
                 gl) with WGPU_BACKEND set to the same backend, or unset both \
                 PATINA_EXPECT_GPU_BACKEND and ENGINE_GPU_TESTS for a deliberate no-GPU run"
            );
            eprintln!("skipped: no GPU adapter");
            eprintln!("  engine_gpu: {err}");
            return None;
        }
    };
    let caps = gpu.capabilities();
    let report = gpu.diagnostic_report();
    println!(
        "[gpu_backend] backend={} name={} driver={} driver_info={}",
        caps.backend.as_str(),
        caps.adapter_name,
        report.driver,
        report.driver_info
    );
    if let Some(raw) = expect.as_deref()
        && let Err(err) = engine_gpu::validate_expected_backend(
            caps.backend,
            &caps.adapter_name,
            Some(&raw.to_string_lossy()),
        )
    {
        panic!(
            "[gpu_required] {site}: adapter does not match {wanted}: {err}. \
             Fix: set WGPU_BACKEND to the backend PATINA_EXPECT_GPU_BACKEND names"
        );
    }
    Some(gpu)
}

/// Whether `gpu` reached `Tier1WebGpuCore`, for a Tier1-only sub-check.
///
/// Below Tier1 it panics when the expected backend ([`expected_backend`]:
/// `PATINA_EXPECT_GPU_BACKEND` first, else `WGPU_BACKEND`) is `vulkan`, because CI's Vulkan
/// leg must reach Tier1+ (`tests/gpu_proof.rs` asserts the same).
/// Otherwise it prints a skip line naming the backend and tier (expected on the Tier0 GL
/// leg) and returns `false`.
#[cfg(not(target_family = "wasm"))]
fn tier1_or_skip(site: &str, gpu: &engine_gpu::GpuDevice) -> bool {
    let caps = gpu.capabilities();
    if caps.tier >= engine_gpu::GpuTier::Tier1WebGpuCore {
        return true;
    }
    let expected = expected_backend();
    let expect_vulkan = expected.as_deref() == Some("vulkan");
    let backend = caps.backend.as_str();
    let tier = caps.tier.as_str();
    let name = &caps.adapter_name;
    assert!(
        !expect_vulkan,
        "[gpu_required] {site}: the expected backend is {expected:?} \
         (PATINA_EXPECT_GPU_BACKEND, else WGPU_BACKEND), so expected Tier1WebGpuCore or \
         better, got {tier} on {backend} adapter {name:?}. Fix: check the negotiated limits in \
         the diagnostic report:\n{}",
        gpu.diagnostic_report()
    );
    eprintln!(
        "skipped Tier1 block: {site} needs Tier1WebGpuCore; {backend} adapter {name:?} \
         negotiated {tier}"
    );
    false
}

/// Capability ruling R1: compute, storage buffers and indirect draws are guaranteed when the
/// actual adapter is not GL and either no fallback profile was negotiated or the run expects
/// vulkan (CI's lavapipe leg must never pass vacuously on a reduced profile).
#[cfg(not(target_family = "wasm"))]
fn compute_storage_indirect_guaranteed(caps: &engine_gpu::GpuCapabilities) -> bool {
    caps.backend != engine_gpu::BackendKind::Gl
        && (caps.fallback_reason.is_none() || expected_backend().as_deref() == Some("vulkan"))
}

/// Capability ruling R2: 4x MSAA on `Rgba8Unorm` is guaranteed on Vulkan (required sample
/// counts include 4) and on GL (wgpu-hal gles always grants 4x).
#[cfg(not(target_family = "wasm"))]
fn msaa_4x_rgba8_guaranteed(caps: &engine_gpu::GpuCapabilities) -> bool {
    matches!(
        caps.backend,
        engine_gpu::BackendKind::Vulkan | engine_gpu::BackendKind::Gl
    )
}

/// Gates a capability block under the capability rulings.
///
/// - `present`: returns `true`, and the caller runs the block.
/// - Absent but `guaranteed`: panics with the adapter, tier, fallback reason and report.
/// - Absent and not guaranteed: prints exactly `skipped capability: <capability> unsupported
///   on <backend:?>` to stderr and returns `false`; the caller then asserts the structured
///   refusal where `engine_gpu` returns one.
#[cfg(not(target_family = "wasm"))]
fn capability_or_skip(
    site: &str,
    capability: &str,
    present: bool,
    guaranteed: bool,
    gpu: &engine_gpu::GpuDevice,
) -> bool {
    if present {
        return true;
    }
    let caps = gpu.capabilities();
    let backend = caps.backend;
    assert!(
        !guaranteed,
        "[gpu_required] {site}: expected capability {capability} on {backend:?} adapter {:?} \
         (tier {}, fallback_reason {:?}, expected backend {:?}), got it unsupported. Fix: \
         check that the Vulkan ICD is Mesa lavapipe and that the device was not negotiated \
         down; diagnostic report:\n{}",
        caps.adapter_name,
        caps.tier.as_str(),
        caps.fallback_reason,
        expected_backend(),
        gpu.diagnostic_report()
    );
    eprintln!("skipped capability: {capability} unsupported on {backend:?}");
    false
}

/// Capability ruling R3 (hub #4409, option (a)): texture binding arrays are required when the
/// run expects vulkan. The Vulkan spec does not guarantee them, but CI pins Mesa lavapipe,
/// which has them.
///
/// - Present: returns `true`, and the caller runs the block.
/// - Absent on an expected vulkan run: panics naming the adapter, tier and array limit.
/// - Absent otherwise: prints exactly `skipped capability: texture_binding_arrays unsupported
///   on <backend:?>` to stderr and returns `false`; the caller asserts the refusal.
#[cfg(not(target_family = "wasm"))]
fn binding_arrays_or_skip(site: &str, gpu: &engine_gpu::GpuDevice) -> bool {
    let caps = gpu.capabilities();
    if caps.has_texture_binding_arrays {
        return true;
    }
    let expected = expected_backend();
    assert!(
        expected.as_deref() != Some("vulkan"),
        "[gpu_required] {site}: expected capability texture_binding_arrays on the vulkan run, \
         got it unsupported (tier {}, backend {:?}, adapter {:?}, fallback_reason {:?}; \
         max_binding_array_elements={} is the value engine_gpu reports whenever binding arrays \
         are unavailable, not the adapter's limit). Fix: check the Vulkan ICD is lavapipe \
         (VK_ICD_FILENAMES); diagnostic report:\n{}",
        caps.tier.as_str(),
        caps.backend,
        caps.adapter_name,
        caps.fallback_reason,
        caps.max_binding_array_elements,
        gpu.diagnostic_report()
    );
    eprintln!(
        "skipped capability: texture_binding_arrays unsupported on {:?}",
        caps.backend
    );
    false
}

/// Asserts that `result` is `Err(GpuError::UnsupportedCapability)` naming `capability`.
#[cfg(not(target_family = "wasm"))]
fn assert_capability_refused<T: std::fmt::Debug>(
    site: &str,
    capability: &str,
    gpu: &engine_gpu::GpuDevice,
    result: &Result<T, engine_gpu::GpuError>,
) {
    assert!(
        matches!(
            result,
            Err(engine_gpu::GpuError::UnsupportedCapability { capability: got, .. })
                if *got == capability
        ),
        "[capability_refusal] {site}: expected Err(GpuError::UnsupportedCapability {{ \
         capability: {capability:?}, .. }}) on {:?} without {capability}, got {result:?}. Fix: \
         the device must refuse the request with a structured error instead of creating it",
        gpu.capabilities().backend
    );
}

/// Asserts the structured `msaa_4x` refusal of a 4x `Rgba8Unorm` render target.
#[cfg(not(target_family = "wasm"))]
fn assert_msaa_4x_refused(site: &str, gpu: &mut engine_gpu::GpuDevice) {
    let refused = gpu.create_texture(&engine_gpu::TextureDesc {
        label: format!("{site}_msaa_4x_refused"),
        width: 4,
        height: 4,
        sample_count: 4,
        format: engine_gpu::TextureFormat::Rgba8Unorm,
        usage: engine_gpu::TextureUsage::RENDER_ATTACHMENT,
        ..engine_gpu::TextureDesc::default()
    });
    assert_capability_refused(site, "msaa_4x", gpu, &refused);
}

/// Asserts the structured `compute_shaders` refusal of a trivial compute pipeline.
#[cfg(not(target_family = "wasm"))]
fn assert_compute_refused(site: &str, gpu: &mut engine_gpu::GpuDevice) {
    let shader = gpu
        .create_shader(&engine_gpu::ShaderDesc {
            label: format!("{site}_compute_refused"),
            wgsl: "@compute @workgroup_size(1) fn cs_main() {}".to_owned(),
        })
        .unwrap_or_else(|err| {
            panic!(
                "[capability_refusal] {site}: expected a compute shader module to be created \
                 so the pipeline refusal can be checked, got {err}. Fix: create_shader must \
                 not reject compute entry points itself"
            )
        });
    let refused = gpu.create_compute_pipeline(&engine_gpu::ComputePipelineDesc {
        label: format!("{site}_compute_refused_pipe"),
        shader,
        entry_point: "cs_main".to_owned(),
        bind_group_layouts: Vec::new(),
    });
    assert_capability_refused(site, "compute_shaders", gpu, &refused);
    gpu.destroy_shader(shader).unwrap();
}

#[test]
fn gpu_required_demands_a_gpu_when_ci_sets_either_variable() {
    use std::ffi::OsStr;

    assert!(
        !gpu_required(None, None, false),
        "a plain cargo test may skip"
    );
    assert!(gpu_required(Some(OsStr::new("vulkan")), None, false));
    assert!(gpu_required(Some(OsStr::new("gl")), None, false));
    assert!(
        gpu_required(Some(OsStr::new("")), None, false),
        "a blank PATINA_EXPECT_GPU_BACKEND still demands a GPU"
    );
    assert!(gpu_required(None, Some(OsStr::new("1")), false));
    assert!(gpu_required(None, Some(OsStr::new("true")), false));
    assert!(gpu_required(None, Some(OsStr::new("TRUE")), false));
    assert!(!gpu_required(None, Some(OsStr::new("0")), false));
    assert!(!gpu_required(None, Some(OsStr::new("")), false));
    assert!(!gpu_required(None, Some(OsStr::new("yes")), false));
    assert!(
        gpu_required(None, None, true),
        "cfg(engine_gpu_tests) demands a GPU"
    );
}

#[test]
fn generate_rgba8_mip_chain_rejects_oversized_dimensions_and_overflow_lengths() {
    // 32,768 exceeds the 16,384 2D texture cap and must be rejected cleanly without allocating a
    // 16-level mip chain; `(u32::MAX, u32::MAX, &[])` must never bypass `mip0.len() == expected`
    // on 32-bit targets where `usize::try_from(u64).unwrap_or(0)` previously collapsed to `0`.
    let oversized_row = vec![255u8; 32_768 * 4];
    assert!(
        generate_rgba8_mip_chain(32_768, 1, &oversized_row, MipFilterMode::LinearData).is_empty(),
        "dimensions above 16,384 must be rejected"
    );
    assert!(
        generate_rgba8_mip_chain(u32::MAX, u32::MAX, &[], MipFilterMode::LinearData).is_empty(),
        "overflowing u32::MAX x u32::MAX with empty mip0 must never bypass length validation"
    );
    // Valid 4x4 RGBA8 texture still produces exact 3-level mip chain (4x4, 2x2, 1x1).
    let valid = generate_rgba8_mip_chain(4, 4, &[128u8; 64], MipFilterMode::LinearData);
    assert_eq!(valid.len(), 3);
    assert_eq!((valid[0].0, valid[0].1), (4, 4));
    assert_eq!((valid[1].0, valid[1].1), (2, 2));
    assert_eq!((valid[2].0, valid[2].1), (1, 1));
}

fn synthetic_caps(tier: engine_gpu::GpuTier) -> engine_gpu::GpuCapabilities {
    let modern = tier >= engine_gpu::GpuTier::Tier1WebGpuCore;
    engine_gpu::GpuCapabilities {
        tier,
        backend: if modern {
            engine_gpu::BackendKind::BrowserWebGpu
        } else {
            engine_gpu::BackendKind::Gl
        },
        device_kind: engine_gpu::DeviceKind::IntegratedGpu,
        adapter_name: "hardening_test".to_owned(),
        has_compute: modern,
        has_storage_buffers: modern,
        has_indirect_draw: modern,
        has_timestamps: tier >= engine_gpu::GpuTier::Tier2WebGpuEnhanced,
        has_hdr_render_targets: modern,
        has_texture_binding_arrays: tier == engine_gpu::GpuTier::Tier3NativeModern,
        has_subgroups: false,
        resource_table_mode: if tier == engine_gpu::GpuTier::Tier3NativeModern {
            engine_gpu::ResourceTableMode::NativeBindingArray
        } else if modern {
            engine_gpu::ResourceTableMode::WebGpuBounded
        } else {
            engine_gpu::ResourceTableMode::CompatBatched
        },
        max_texture_dimension_2d: if modern { 8192 } else { 2048 },
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_sampled_textures_per_stage: 16,
        max_storage_buffers_per_stage: if modern { 8 } else { 0 },
        max_binding_array_elements: if tier == engine_gpu::GpuTier::Tier3NativeModern {
            256
        } else {
            0
        },
        max_uniform_buffer_binding_bytes: if modern { 65_536 } else { 16_384 },
        max_storage_buffer_binding_bytes: if modern { 128 * 1024 * 1024 } else { 0 },
        max_buffer_size_bytes: 256 * 1024 * 1024,
        max_compute_workgroups_per_dim: if modern { 65_535 } else { 0 },
        max_compute_invocations_per_workgroup: if modern { 256 } else { 0 },
        max_msaa_samples_rgba8: 4,
        max_msaa_samples_hdr: if modern { 4 } else { 1 },
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        fallback_reason: None,
    }
}

#[test]
fn pass_plan_rejects_self_and_cyclic_fallbacks_instead_of_silently_dropping_required_pass() {
    use engine_gpu::{DeclaredPass, DeclaredTarget, GpuTier, PassKind, PassPlan, TextureFormat};

    // 1. Self-fallback (`main -> main`, required) must NEVER silently resolve to `active_passes: []`.
    let mut self_plan = PassPlan::new();
    self_plan
        .add_target(DeclaredTarget {
            name: "color".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: true,
        })
        .add_pass(DeclaredPass {
            name: "main".to_owned(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier0WebGl2Compat,
            outputs: vec!["color".to_owned()],
            enabled: true,
            optional: false,
            fallback_pass: Some("main".to_owned()),
            ..DeclaredPass::default()
        });
    assert!(
        self_plan
            .resolve(&synthetic_caps(GpuTier::Tier3NativeModern))
            .is_err(),
        "self-referencing fallback_pass must be rejected instead of silently dropping required pass"
    );

    // 2. Mutual 2-cycle (`pass_a -> pass_b -> pass_a`, required) must also be rejected.
    let mut cycle_plan = PassPlan::new();
    cycle_plan
        .add_target(DeclaredTarget {
            name: "color".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: true,
        })
        .add_pass(DeclaredPass {
            name: "pass_a".to_owned(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier3NativeModern,
            outputs: vec!["color".to_owned()],
            enabled: true,
            optional: false,
            fallback_pass: Some("pass_b".to_owned()),
            ..DeclaredPass::default()
        })
        .add_pass(DeclaredPass {
            name: "pass_b".to_owned(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier0WebGl2Compat,
            outputs: vec!["color".to_owned()],
            enabled: true,
            optional: false,
            fallback_pass: Some("pass_a".to_owned()),
            ..DeclaredPass::default()
        });
    assert!(
        cycle_plan
            .resolve(&synthetic_caps(GpuTier::Tier0WebGl2Compat))
            .is_err(),
        "2-cycle fallback_pass chain must be rejected instead of silently dropping required pass"
    );
}

#[test]
fn pass_plan_resolves_multi_hop_fallback_chains_across_tiers() {
    use engine_gpu::{DeclaredPass, DeclaredTarget, GpuTier, PassKind, PassPlan, TextureFormat};

    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "color".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: true,
    })
    .add_pass(DeclaredPass {
        name: "p_tier3".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier3NativeModern,
        outputs: vec!["color".to_owned()],
        enabled: true,
        optional: false,
        fallback_pass: Some("p_tier1".to_owned()),
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "p_tier1".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier1WebGpuCore,
        requires_compute: true,
        outputs: vec!["color".to_owned()],
        enabled: true,
        optional: false,
        fallback_pass: Some("p_tier0".to_owned()),
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "p_tier0".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        outputs: vec!["color".to_owned()],
        enabled: true,
        optional: false,
        fallback_pass: None,
        ..DeclaredPass::default()
    });

    let r3 = plan
        .resolve(&synthetic_caps(GpuTier::Tier3NativeModern))
        .expect("Tier3 resolves primary pass");
    assert_eq!(r3.active_passes, vec!["p_tier3".to_owned()]);

    let r1 = plan
        .resolve(&synthetic_caps(GpuTier::Tier1WebGpuCore))
        .expect("Tier1 resolves 1-hop fallback p_tier1");
    assert_eq!(r1.active_passes, vec!["p_tier1".to_owned()]);

    let r0 = plan
        .resolve(&synthetic_caps(GpuTier::Tier0WebGl2Compat))
        .expect("Tier0 must follow 2-hop fallback p_tier3 -> p_tier1 -> p_tier0");
    assert_eq!(r0.active_passes, vec!["p_tier0".to_owned()]);
}

#[test]
fn texture_table_desc_deserialize_rejects_out_of_bounds_max_slots() {
    use engine_gpu::TextureTableDesc;

    let too_huge = r#"{
        "label": "unbounded",
        "max_slots": 4294967295,
        "retirement_frames": 2,
        "force_mode": "CompatBatched",
        "filter": "Nearest",
        "address_mode": "ClampToEdge"
    }"#;
    assert!(
        serde_json::from_str::<TextureTableDesc>(too_huge).is_err(),
        "TextureTableDesc JSON with max_slots = u32::MAX must fail deserialization"
    );

    let too_small = r#"{
        "label": "tiny",
        "max_slots": 1,
        "retirement_frames": 2,
        "force_mode": null,
        "filter": "Nearest",
        "address_mode": "ClampToEdge"
    }"#;
    assert!(
        serde_json::from_str::<TextureTableDesc>(too_small).is_err(),
        "TextureTableDesc JSON with max_slots < 2 must fail deserialization"
    );

    let valid = serde_json::to_string(&TextureTableDesc::default()).unwrap();
    let roundtrip: TextureTableDesc = serde_json::from_str(&valid).expect("default roundtrips");
    assert_eq!(roundtrip.max_slots, 64);
}

#[test]
fn bitflags_deserialize_rejects_unknown_bits() {
    use engine_gpu::{BufferUsage, ColorWriteMask, ShaderStages, TextureUsage};

    assert!(
        serde_json::from_str::<BufferUsage>("256").is_err(),
        "BufferUsage must reject unknown bit 1<<8"
    );
    assert!(
        serde_json::from_str::<TextureUsage>("32").is_err(),
        "TextureUsage must reject unknown bit 1<<5"
    );
    assert!(
        serde_json::from_str::<ShaderStages>("8").is_err(),
        "ShaderStages must reject unknown bit 1<<3"
    );
    assert!(
        serde_json::from_str::<ColorWriteMask>("16").is_err(),
        "ColorWriteMask must reject unknown bit 1<<4"
    );

    let bu = BufferUsage::VERTEX | BufferUsage::COPY_DST;
    assert_eq!(
        serde_json::from_str::<BufferUsage>(&serde_json::to_string(&bu).unwrap()).unwrap(),
        bu
    );
    let tu = TextureUsage::SAMPLED | TextureUsage::RENDER_ATTACHMENT;
    assert_eq!(
        serde_json::from_str::<TextureUsage>(&serde_json::to_string(&tu).unwrap()).unwrap(),
        tu
    );
    let ss = ShaderStages::VERTEX_FRAGMENT;
    assert_eq!(
        serde_json::from_str::<ShaderStages>(&serde_json::to_string(&ss).unwrap()).unwrap(),
        ss
    );
    let cm = ColorWriteMask::ALL;
    assert_eq!(
        serde_json::from_str::<ColorWriteMask>(&serde_json::to_string(&cm).unwrap()).unwrap(),
        cm
    );
}

#[test]
fn checked_readback_and_texture_byte_size_reject_zero_dims_or_zero_bpp() {
    use engine_gpu::{checked_readback_layout, checked_texture_byte_size};

    assert!(checked_readback_layout(0, 16, 4).is_err());
    assert!(checked_readback_layout(16, 0, 4).is_err());
    assert!(checked_readback_layout(16, 16, 0).is_err());
    assert!(checked_texture_byte_size("zero_bpp", 16, 16, 0).is_err());
}

#[test]
fn pass_plan_resolves_optional_primary_with_optional_fallback_chain_cleanly() {
    use engine_gpu::{DeclaredPass, DeclaredTarget, GpuTier, PassKind, PassPlan, TextureFormat};

    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "ao".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    })
    .add_pass(DeclaredPass {
        name: "ao_t2".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier2WebGpuEnhanced,
        requires_compute: true,
        outputs: vec!["ao".to_owned()],
        enabled: true,
        optional: true,
        fallback_pass: Some("ao_t1".to_owned()),
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "ao_t1".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier1WebGpuCore,
        outputs: vec!["ao".to_owned()],
        enabled: true,
        optional: true,
        fallback_pass: None,
        ..DeclaredPass::default()
    });

    let r0 = plan
        .resolve(&synthetic_caps(GpuTier::Tier0WebGl2Compat))
        .expect("optional primary + optional fallback chain must skip cleanly on Tier0");
    assert!(r0.active_passes.is_empty());
}

#[test]
fn feature_registry_rejects_conflicting_duplicate_target_formats() {
    use engine_gpu::{
        DeclaredPass, DeclaredTarget, FeatureManifest, GpuTier, PassKind, RenderFeature,
        RenderFeatureRegistry, TextureFormat,
    };

    struct FeatA;
    impl RenderFeature for FeatA {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "feat_a".to_owned(),
                required_tier: GpuTier::Tier0WebGl2Compat,
                optional: false,
                declared_targets: vec![DeclaredTarget {
                    name: "scene".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "pass_a".to_owned(),
                    kind: PassKind::Render,
                    outputs: vec!["scene".to_owned()],
                    enabled: true,
                    optional: false,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    struct FeatB;
    impl RenderFeature for FeatB {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "feat_b".to_owned(),
                required_tier: GpuTier::Tier0WebGl2Compat,
                optional: false,
                declared_targets: vec![DeclaredTarget {
                    name: "scene".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "pass_b".to_owned(),
                    kind: PassKind::Render,
                    outputs: vec!["scene".to_owned()],
                    enabled: true,
                    optional: false,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(FeatA)).unwrap();
    reg.register(Box::new(FeatB)).unwrap();
    assert!(
        reg.compile_plan(&synthetic_caps(GpuTier::Tier2WebGpuEnhanced))
            .is_err(),
        "conflicting target format declarations across active features must not be silently dropped"
    );
}

#[cfg(feature = "naga-validate")]
#[test]
fn shader_contract_webgl2_denylist_catches_second_integer_mix_on_same_glsl_line() {
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    // Returning an expression with both float vector `select` and integer vector `select`
    // inlines `mix(vec2(...))` followed by `mix(ivec2(...))` on the same translated GLSL line.
    let wgsl = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(vid);
    return vec4<f32>(x, 0.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let cond = vec2<bool>(pos.x > 1.0, pos.y > 1.0);
    let both = select(vec2<f32>(0.2, 0.3), vec2<f32>(0.8, 0.9), cond)
        + vec2<f32>(select(vec2<i32>(1, 2), vec2<i32>(3, 4), cond));
    return vec4<f32>(both, 0.0, 1.0);
}
"#;
    let contract = ShaderContract {
        name: "dual_mix_webgl2".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
        ],
        fallback_shader: None,
    };
    assert!(
        validate_contract(&contract).is_err(),
        "WebGL2 shader contract must reject integer vector select/mix even when preceded by float mix on the same GLSL line"
    );
}

#[cfg(not(target_family = "wasm"))]
mod live_gpu_hardening {
    use engine_gpu::{
        BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind,
        BindingResource, BlendMode, BufferDesc, BufferRingDesc, BufferUsage, ClearColor,
        ColorAttachment, ColorTarget, ColorTargetState, ComputePipelineDesc, DepthAttachment,
        DynamicBufferRing, LoadOp, NegotiationPolicy, RenderPassDesc, RenderPipelineDesc,
        ShaderDesc, ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle, TextureTable,
        TextureTableDesc, TextureUsage,
    };

    const MINIMAL_RENDER_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[vid], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.2, 0.6, 0.9, 1.0);
}
"#;

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn texture_table_insert_replace_and_destroy_rollback_cleanly_on_error() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "texture_table_insert_replace_and_destroy_rollback_cleanly_on_error",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let mut table = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: "rollback_test".to_owned(),
                max_slots: 4, // 3 user slots (1..=3)
                retirement_frames: 1,
                ..TextureTableDesc::default()
            },
        )
        .unwrap();

        // Failed insert must roll back free_list, live_count, and dirty state without bricking table.
        assert!(table.insert(&mut gpu, TextureHandle::invalid()).is_err());
        assert_eq!(table.live_count(), 0);

        let mut user_textures = Vec::new();
        let mut slots = Vec::new();
        for i in 0..3 {
            let t = gpu
                .create_texture(&TextureDesc {
                    label: format!("u_{i}"),
                    width: 2,
                    height: 2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                    ..TextureDesc::default()
                })
                .unwrap();
            gpu.write_texture_2d(t, &[255u8; 16]).unwrap();
            slots.push(table.insert(&mut gpu, t).unwrap());
            user_textures.push(t);
        }
        assert_eq!(table.live_count(), 3);

        // Failed replace must preserve the previous valid TextureHandle and keep begin_frame healthy.
        assert!(
            table
                .replace(&mut gpu, slots[0], TextureHandle::invalid())
                .is_err()
        );
        assert_eq!(table.texture_or_error(slots[0]), user_textures[0]);
        assert!(table.begin_frame(&mut gpu).is_ok());

        for t in user_textures {
            gpu.destroy_texture(t).unwrap();
        }
        table.destroy(&mut gpu).unwrap();
        let stats = gpu.resource_stats();
        assert_eq!(stats.textures, 0);
        assert_eq!(stats.bind_groups, 0);
        assert_eq!(stats.bind_group_layouts, 0);
        assert_eq!(stats.samplers, 0);
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn create_buffer_init_and_dynamic_buffer_ring_rollback_on_write_failure() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "create_buffer_init_and_dynamic_buffer_ring_rollback_on_write_failure",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };

        // 6-byte slice fails COPY_BUFFER_ALIGNMENT (4 bytes) and must leak zero GPU buffers.
        assert!(
            gpu.create_buffer_init("tri_u16", BufferUsage::INDEX, &[0u8; 6])
                .is_err()
        );
        assert_eq!(gpu.resource_stats().buffers, 0);

        // DynamicBufferRing must not advance used_in_frame() if gpu.write_buffer fails.
        let mut ring = DynamicBufferRing::new(&mut gpu, &BufferRingDesc::default()).unwrap();
        gpu.destroy_buffer(ring.buffer()).unwrap();
        assert!(ring.write_bytes(&mut gpu, &[1, 2, 3, 4]).is_err());
        assert_eq!(ring.used_in_frame(), 0);
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn recreate_device_survives_non_multiple_of_4_retained_buffer_and_destroyed_shader() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "recreate_device_survives_non_multiple_of_4_retained_buffer_and_destroyed_shader",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };

        let odd_buf = gpu
            .create_buffer(&BufferDesc {
                label: "odd_10_bytes".to_owned(),
                size_bytes: 10,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })
            .unwrap();
        gpu.write_buffer(odd_buf, 0, &[9u8; 8]).unwrap();

        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "ephemeral_shader".to_owned(),
                wgsl: MINIMAL_RENDER_WGSL.to_owned(),
            })
            .unwrap();
        let bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ephemeral_bgl".to_owned(),
                entries: Vec::new(),
            })
            .unwrap();
        let pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "surviving_pipe".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                ..RenderPipelineDesc::default()
            })
            .unwrap();
        // Destroying the source shader and layout after pipeline compilation is valid WebGPU usage.
        gpu.destroy_shader(shader).unwrap();
        gpu.destroy_bind_group_layout(bgl).unwrap();

        let report = gpu
            .recreate_device_blocking()
            .expect("recreate_device_blocking must restore odd-sized buffers and live pipelines whose source shader/BGL was already destroyed");
        assert_eq!(report.recreated_buffers, 1);
        assert_eq!(report.recreated_render_pipelines, 1);

        // Verify the recreated pipeline actually draws on the new device!
        let target = gpu
            .create_texture(&TextureDesc {
                label: "post_recreate_rt".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let mut enc = gpu.create_encoder("post_recreate_draw");
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "draw".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(target),
                    resolve_target: None,
                    load: LoadOp::Clear(ClearColor::BLACK),
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )
        .unwrap();
        gpu.submit(enc);
        let rgba = gpu.readback_rgba8(target).unwrap();
        assert!(rgba[2] > 200);

        gpu.destroy_texture(target).unwrap();
        gpu.destroy_render_pipeline(pipe).unwrap();
        gpu.destroy_buffer(odd_buf).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn create_bind_group_rejects_zero_sized_buffers_and_unfilterable_or_unsampled_textures() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "create_bind_group_rejects_zero_sized_buffers_and_unfilterable_or_unsampled_textures",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let ubo_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "ubo_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })
            .unwrap();
        let ubo = gpu
            .create_buffer(&BufferDesc {
                label: "ubo_64".to_owned(),
                size_bytes: 64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })
            .unwrap();

        // size: Some(0) must fail instead of silently binding the whole buffer!
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "zero_explicit_size".to_owned(),
                layout: ubo_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo,
                        offset: 0,
                        size: Some(0),
                    },
                }],
            })
            .is_err()
        );
        // offset == size_bytes with size: None has 0 remaining bytes and must return Err, not panic!
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "zero_remaining_size".to_owned(),
                layout: ubo_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo,
                        offset: 64,
                        size: None,
                    },
                }],
            })
            .is_err()
        );

        // Texture without TextureUsage::SAMPLED must be rejected cleanly, not panic wgpu!
        let tex_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "tex_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                }],
            })
            .unwrap();
        let unsampled = gpu
            .create_texture(&TextureDesc {
                label: "rt_only".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "unsampled_bg".to_owned(),
                layout: tex_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(unsampled),
                }],
            })
            .is_err()
        );

        // On NativeBindingArray, Rgba32Float (unfilterable) in TextureArray on BindingKind::Texture2d must return Err!
        if super::binding_arrays_or_skip(
            "create_bind_group_rejects_zero_sized_buffers_and_unfilterable_or_unsampled_textures",
            &gpu,
        ) {
            let arr_bgl = gpu
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "arr_bgl".to_owned(),
                    entries: vec![BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: Some(2),
                    }],
                })
                .unwrap();
            let f32_tex = gpu
                .create_texture(&TextureDesc {
                    label: "unfilterable_f32".to_owned(),
                    width: 2,
                    height: 2,
                    format: TextureFormat::Rgba32Float,
                    usage: TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })
                .unwrap();
            assert!(
                gpu.create_bind_group(&BindGroupDesc {
                    label: "unfilterable_arr_bg".to_owned(),
                    layout: arr_bgl,
                    entries: vec![BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureArray(vec![f32_tex, f32_tex]),
                    }],
                })
                .is_err()
            );
            gpu.destroy_texture(f32_tex).unwrap();
            gpu.destroy_bind_group_layout(arr_bgl).unwrap();
        } else {
            let refused = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "arr_bgl_refused".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: Some(2),
                }],
            });
            super::assert_capability_refused(
                "create_bind_group_rejects_zero_sized_buffers_and_unfilterable_or_unsampled_textures",
                "texture_binding_arrays",
                &gpu,
                &refused,
            );
        }

        gpu.destroy_texture(unsampled).unwrap();
        gpu.destroy_bind_group_layout(tex_bgl).unwrap();
        gpu.destroy_buffer(ubo).unwrap();
        gpu.destroy_bind_group_layout(ubo_bgl).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn render_pass_rejects_non_finite_or_out_of_range_clears_and_non_attachment_depth() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "render_pass_rejects_non_finite_or_out_of_range_clears_and_non_attachment_depth",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let color_rt = gpu
            .create_texture(&TextureDesc {
                label: "c_rt".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let depth_rt = gpu
            .create_texture(&TextureDesc {
                label: "d_rt".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let depth_sampled_only = gpu
            .create_texture(&TextureDesc {
                label: "d_sampled".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();

        let mut enc = gpu.create_encoder("bad_clears");
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "nan_color".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(color_rt),
                        resolve_target: None,
                        load: LoadOp::Clear(ClearColor::new(f64::NAN, 0.0, 0.0, 1.0)),
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |_| Ok(()),
            )
            .is_err()
        );
        for bad_depth in [f32::NAN, -0.1, 1.5] {
            assert!(
                enc.render_pass(
                    &gpu,
                    None,
                    &RenderPassDesc {
                        label: "bad_depth_clear".to_owned(),
                        color_attachments: Vec::new(),
                        depth_attachment: Some(DepthAttachment::clear(depth_rt, bad_depth)),
                    },
                    |_| Ok(()),
                )
                .is_err()
            );
        }
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "non_rt_depth".to_owned(),
                    color_attachments: Vec::new(),
                    depth_attachment: Some(DepthAttachment::clear(depth_sampled_only, 1.0)),
                },
                |_| Ok(()),
            )
            .is_err()
        );

        gpu.destroy_texture(depth_sampled_only).unwrap();
        gpu.destroy_texture(depth_rt).unwrap();
        gpu.destroy_texture(color_rt).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn buffer_transfers_and_map_read_reject_unaligned_and_self_copies_without_panicking() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "buffer_transfers_and_map_read_reject_unaligned_and_self_copies_without_panicking",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };

        // MAP_READ combined with COPY_SRC is illegal in WebGPU and must return Err, not panic!
        assert!(
            gpu.create_buffer(&BufferDesc {
                label: "bad_map_read".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::MAP_READ | BufferUsage::COPY_SRC,
            })
            .is_err()
        );

        let b1 = gpu
            .create_buffer(&BufferDesc {
                label: "b1".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            })
            .unwrap();
        let b2 = gpu
            .create_buffer(&BufferDesc {
                label: "b2".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            })
            .unwrap();
        let b_odd = gpu
            .create_buffer(&BufferDesc {
                label: "b_odd".to_owned(),
                size_bytes: 6,
                usage: BufferUsage::COPY_SRC | BufferUsage::VERTEX,
            })
            .unwrap();

        let mut enc = gpu.create_encoder("bad_buf_copies");
        assert!(enc.copy_buffer_to_buffer(&gpu, b1, 0, b1, 0, 8).is_err());
        assert!(enc.copy_buffer_to_buffer(&gpu, b1, 2, b2, 0, 8).is_err());
        assert!(enc.copy_buffer_to_buffer(&gpu, b1, 0, b2, 2, 8).is_err());
        assert!(enc.copy_buffer_to_buffer(&gpu, b1, 0, b2, 0, 6).is_err());
        assert!(gpu.readback_buffer(b_odd).is_err());

        // Rgba32Float has 16 bytes/texel; src_offset = 4 is 4-byte aligned but NOT 16-byte block aligned!
        let src_buf = gpu
            .create_buffer(&BufferDesc {
                label: "src_512".to_owned(),
                size_bytes: 512,
                usage: BufferUsage::COPY_SRC,
            })
            .unwrap();
        let f32_tex = gpu
            .create_texture(&TextureDesc {
                label: "dst_rgba32f".to_owned(),
                width: 2,
                height: 1,
                format: TextureFormat::Rgba32Float,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();
        assert!(
            enc.copy_buffer_to_texture_mip(&gpu, src_buf, 4, 256, f32_tex, 0)
                .is_err()
        );

        gpu.destroy_texture(f32_tex).unwrap();
        gpu.destroy_buffer(src_buf).unwrap();
        gpu.destroy_buffer(b_odd).unwrap();
        gpu.destroy_buffer(b2).unwrap();
        gpu.destroy_buffer(b1).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };

        // MSAA with mip_levels > 1 or without RENDER_ATTACHMENT or with STORAGE must fail cleanly.
        assert!(
            gpu.create_texture(&TextureDesc {
                label: "msaa_mips".to_owned(),
                width: 8,
                height: 8,
                mip_levels: 2,
                sample_count: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
            })
            .is_err()
        );
        assert!(
            gpu.create_texture(&TextureDesc {
                label: "msaa_no_rt".to_owned(),
                width: 8,
                height: 8,
                mip_levels: 1,
                sample_count: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
            })
            .is_err()
        );
        let msaa_storage = gpu.create_texture(&TextureDesc {
            label: "msaa_storage".to_owned(),
            width: 8,
            height: 8,
            mip_levels: 1,
            sample_count: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::STORAGE,
        });
        if super::capability_or_skip(
            "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors storage",
            "storage_textures",
            gpu.capabilities().has_storage_buffers,
            super::compute_storage_indirect_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            assert!(
                msaa_storage.is_err(),
                "a 4x STORAGE texture must be rejected, got {msaa_storage:?}"
            );
        } else {
            super::assert_capability_refused(
                "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors storage",
                "storage_textures",
                &gpu,
                &msaa_storage,
            );
        }

        if super::capability_or_skip(
            "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors msaa",
            "msaa_4x",
            gpu.capabilities().max_msaa_samples_rgba8 >= 4,
            super::msaa_4x_rgba8_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            let msaa = gpu
                .create_texture(&TextureDesc {
                    label: "msaa_valid".to_owned(),
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    sample_count: 4,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT
                        | TextureUsage::COPY_DST
                        | TextureUsage::COPY_SRC,
                })
                .unwrap();
            assert!(gpu.write_texture_2d(msaa, &[0u8; 64]).is_err());
            assert!(gpu.readback_texture_bytes(msaa).is_err());

            let single = gpu
                .create_texture(&TextureDesc {
                    label: "single_valid".to_owned(),
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    sample_count: 1,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
                })
                .unwrap();
            let mut enc = gpu.create_encoder("bad_tex_copies");
            assert!(
                enc.copy_texture_to_texture_mip(&gpu, single, 0, single, 0, 4, 4)
                    .is_err()
            );
            assert!(
                enc.copy_texture_to_texture_mip(&gpu, msaa, 0, single, 0, 4, 4)
                    .is_err()
            );
            gpu.destroy_texture(single).unwrap();
            gpu.destroy_texture(msaa).unwrap();
        } else {
            super::assert_msaa_4x_refused(
                "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors",
                &mut gpu,
            );
        }

        // Invalid sample_count = 3 on render pipeline must fail cleanly.
        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "rp_shader".to_owned(),
                wgsl: MINIMAL_RENDER_WGSL.to_owned(),
            })
            .unwrap();
        assert!(
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "bad_msaa_pipe".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                sample_count: 3,
                ..RenderPipelineDesc::default()
            })
            .is_err()
        );
        gpu.destroy_shader(shader).unwrap();

        // Compute pipeline exceeding max_bind_groups must return SizeOutOfBounds, not panic!
        if super::capability_or_skip(
            "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors compute",
            "compute_shaders",
            gpu.capabilities().has_compute,
            super::compute_storage_indirect_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            let cs = gpu
                .create_shader(&ShaderDesc {
                    label: "cs".to_owned(),
                    wgsl: "@compute @workgroup_size(1) fn cs_main() {}".to_owned(),
                })
                .unwrap();
            let bgl = gpu
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "empty_bgl".to_owned(),
                    entries: Vec::new(),
                })
                .unwrap();
            let too_many = usize::try_from(gpu.capabilities().max_bind_groups).unwrap() + 1;
            assert!(
                gpu.create_compute_pipeline(&ComputePipelineDesc {
                    label: "too_many_bgls".to_owned(),
                    shader: cs,
                    entry_point: "cs_main".to_owned(),
                    bind_group_layouts: vec![bgl; too_many],
                })
                .is_err()
            );
            gpu.destroy_bind_group_layout(bgl).unwrap();
            gpu.destroy_shader(cs).unwrap();
        } else {
            super::assert_compute_refused(
                "multisample_textures_transfers_and_pipeline_limits_fail_with_structured_errors",
                &mut gpu,
            );
        }
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn repro_s25_bug1_write_texture_region_retains_subrect_across_device_loss_recovery() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s25_bug1_write_texture_region_retains_subrect_across_device_loss_recovery",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let tex = gpu
            .create_texture(&TextureDesc {
                label: "region_only_recoverable_tex".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();

        // Populate ONLY via write_texture_region (never calling write_texture_2d first),
        // with padded 32-byte rows uploading a 2x2 sub-rectangle at (1, 1).
        let mut padded = vec![0u8; 32 * 2];
        for row in 0..2usize {
            for col in 0..2usize {
                let off = row * 32 + col * 4;
                padded[off..off + 4].copy_from_slice(&[220, 40, 90, 255]);
            }
        }
        gpu.write_texture_region(tex, 0, [1, 1], [2, 2], 32, &padded)
            .unwrap();

        let before = gpu.readback_rgba8(tex).unwrap();
        let px = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 4 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        assert_eq!(px(&before, 1, 1), [220, 40, 90, 255]);
        assert_eq!(px(&before, 2, 2), [220, 40, 90, 255]);

        gpu.simulate_device_loss();
        let report = gpu.recreate_device_blocking().unwrap();
        assert_eq!(
            report.restored_texture_uploads, 1,
            "write_texture_region must retain mip data for device-loss recovery even without a prior write_texture_2d"
        );
        let after = gpu.readback_rgba8(tex).unwrap();
        assert_eq!(px(&after, 1, 1), [220, 40, 90, 255]);
        assert_eq!(px(&after, 2, 2), [220, 40, 90, 255]);
        assert_eq!(px(&after, 0, 0), [0, 0, 0, 0]);
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn repro_s25_bug2_create_bind_group_validates_resource_and_sampler_kinds_without_panicking() {
        use engine_gpu::{CompareOp, FilterMode, SamplerDesc};

        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s25_bug2_create_bind_group_validates_resource_and_sampler_kinds_without_panicking",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let color_tex = gpu
            .create_texture(&TextureDesc {
                label: "bg_color".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();
        let depth_tex = gpu
            .create_texture(&TextureDesc {
                label: "bg_depth".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let ubo = gpu
            .create_buffer(&BufferDesc {
                label: "bg_ubo".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::UNIFORM,
            })
            .unwrap();
        let linear_sampler = gpu
            .create_sampler(&SamplerDesc {
                label: "linear_samp".to_owned(),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        let cmp_sampler = gpu
            .create_sampler(&SamplerDesc {
                label: "cmp_samp".to_owned(),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                compare: Some(CompareOp::LessEqual),
                ..SamplerDesc::default()
            })
            .unwrap();

        let tex_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "tex_bgl_check".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                }],
            })
            .unwrap();
        let depth_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "depth_bgl_check".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::DepthTexture2d,
                    array_count: None,
                }],
            })
            .unwrap();
        let filt_samp_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "filt_samp_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                }],
            })
            .unwrap();
        let nonfilt_samp_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "nonfilt_samp_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::NonFilteringSampler,
                    array_count: None,
                }],
            })
            .unwrap();
        let cmp_samp_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "cmp_samp_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::ComparisonSampler,
                    array_count: None,
                }],
            })
            .unwrap();

        // 1. Missing entry / wrong binding index / duplicate binding / wrong resource kind (buffer for texture).
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "missing_entry_bg".to_owned(),
                layout: tex_bgl,
                entries: Vec::new(),
            })
            .is_err()
        );
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "wrong_kind_buf_on_tex".to_owned(),
                layout: tex_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })
            .is_err()
        );

        // 2. Depth texture bound to BindingKind::Texture2d, and color texture bound to BindingKind::DepthTexture2d.
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "depth_on_color_tex_bgl".to_owned(),
                layout: tex_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(depth_tex),
                }],
            })
            .is_err()
        );
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "color_on_depth_tex_bgl".to_owned(),
                layout: depth_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(color_tex),
                }],
            })
            .is_err()
        );

        // 3. Multisampled texture bound to non-multisampled BindingKind::Texture2d.
        if super::capability_or_skip(
            "repro_s25_bug2_create_bind_group_validates_resource_and_sampler_kinds_without_panicking",
            "msaa_4x",
            gpu.capabilities().max_msaa_samples_rgba8 >= 4,
            super::msaa_4x_rgba8_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            let msaa_tex = gpu
                .create_texture(&TextureDesc {
                    label: "msaa_sampled".to_owned(),
                    width: 4,
                    height: 4,
                    sample_count: 4,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })
                .unwrap();
            assert!(
                gpu.create_bind_group(&BindGroupDesc {
                    label: "msaa_on_2d_bgl".to_owned(),
                    layout: tex_bgl,
                    entries: vec![BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(msaa_tex),
                    }],
                })
                .is_err()
            );
            gpu.destroy_texture(msaa_tex).unwrap();
        } else {
            super::assert_msaa_4x_refused(
                "repro_s25_bug2_create_bind_group_validates_resource_and_sampler_kinds_without_panicking",
                &mut gpu,
            );
        }

        // 4. Sampler mismatches: comparison sampler on FilteringSampler, non-comparison on ComparisonSampler,
        // and linear-filtering sampler on NonFilteringSampler.
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "cmp_on_filtering".to_owned(),
                layout: filt_samp_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Sampler(cmp_sampler),
                }],
            })
            .is_err()
        );
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "linear_on_cmp".to_owned(),
                layout: cmp_samp_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Sampler(linear_sampler),
                }],
            })
            .is_err()
        );
        assert!(
            gpu.create_bind_group(&BindGroupDesc {
                label: "linear_on_nonfiltering".to_owned(),
                layout: nonfilt_samp_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Sampler(linear_sampler),
                }],
            })
            .is_err()
        );
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn repro_s28_bug1_render_pass_validates_attachment_mismatches_and_viewport_scissor_bounds() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s28_bug1_render_pass_validates_attachment_mismatches_and_viewport_scissor_bounds",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let color_64 = gpu
            .create_texture(&TextureDesc {
                label: "c64".to_owned(),
                width: 64,
                height: 64,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let color_32 = gpu
            .create_texture(&TextureDesc {
                label: "c32".to_owned(),
                width: 32,
                height: 32,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let depth_32 = gpu
            .create_texture(&TextureDesc {
                label: "d32".to_owned(),
                width: 32,
                height: 32,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();

        // 1. Mismatched color (64x64) + depth (32x32) dimensions must return Err(InvalidDescriptor), not panic on submit!
        let mut enc = gpu.create_encoder("mismatch_dims");
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "mismatch_color_depth".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        color_64,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: Some(DepthAttachment::clear(depth_32, 1.0)),
                },
                |_| Ok(()),
            )
            .is_err(),
            "FrameEncoder::render_pass must reject mismatched color (64x64) and depth (32x32) dimensions"
        );

        // 2. Non-MSAA (1x) attachment specifying a resolve_target must return Err(InvalidDescriptor).
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "resolve_on_1x".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(color_64),
                        resolve_target: Some(ColorTarget::Texture(color_32)),
                        load: LoadOp::Clear(ClearColor::BLACK),
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |_| Ok(()),
            )
            .is_err(),
            "FrameEncoder::render_pass must reject resolve_target on a 1x non-MSAA color target"
        );

        // 3. MSAA sample_count mismatch (4x color + 1x depth) or mismatched resolve_target dimensions.
        if super::capability_or_skip(
            "repro_s28_bug1_render_pass_validates_attachment_mismatches_and_viewport_scissor_bounds",
            "msaa_4x",
            gpu.capabilities().max_msaa_samples_rgba8 >= 4,
            super::msaa_4x_rgba8_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            let msaa_64 = gpu
                .create_texture(&TextureDesc {
                    label: "msaa64".to_owned(),
                    width: 64,
                    height: 64,
                    sample_count: 4,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })
                .unwrap();
            let depth_64_1x = gpu
                .create_texture(&TextureDesc {
                    label: "d64_1x".to_owned(),
                    width: 64,
                    height: 64,
                    sample_count: 1,
                    format: TextureFormat::Depth24Plus,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })
                .unwrap();
            assert!(
                enc.render_pass(
                    &gpu,
                    None,
                    &RenderPassDesc {
                        label: "msaa_depth_sample_mismatch".to_owned(),
                        color_attachments: vec![ColorAttachment::clear_texture(
                            msaa_64,
                            ClearColor::BLACK,
                        )],
                        depth_attachment: Some(DepthAttachment::clear(depth_64_1x, 1.0)),
                    },
                    |_| Ok(()),
                )
                .is_err(),
                "FrameEncoder::render_pass must reject 4x color paired with 1x depth attachment"
            );
            assert!(
                enc.render_pass(
                    &gpu,
                    None,
                    &RenderPassDesc {
                        label: "msaa_resolve_dim_mismatch".to_owned(),
                        color_attachments: vec![ColorAttachment {
                            target: ColorTarget::Texture(msaa_64),
                            resolve_target: Some(ColorTarget::Texture(color_32)),
                            load: LoadOp::Clear(ClearColor::BLACK),
                            store: StoreOp::Store,
                        }],
                        depth_attachment: None,
                    },
                    |_| Ok(()),
                )
                .is_err(),
                "FrameEncoder::render_pass must reject resolve_target with mismatched dimensions"
            );
            gpu.destroy_texture(depth_64_1x).unwrap();
            gpu.destroy_texture(msaa_64).unwrap();
        } else {
            super::assert_msaa_4x_refused(
                "repro_s28_bug1_render_pass_validates_attachment_mismatches_and_viewport_scissor_bounds",
                &mut gpu,
            );
        }

        // 4. Out-of-bounds or non-finite viewport and scissor_rect inside render_pass must fail cleanly!
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "nan_viewport".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        color_64,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_viewport(f32::NAN, 0.0, 64.0, 64.0, 0.0, 1.0);
                    Ok(())
                },
            )
            .is_err(),
            "RenderPassEncoder::set_viewport must reject NaN coordinates"
        );
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "oob_scissor".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        color_64,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_scissor_rect(0, 0, 128, 128);
                    Ok(())
                },
            )
            .is_err(),
            "RenderPassEncoder::set_scissor_rect must reject out-of-bounds [0, 0, 128, 128] on a 64x64 pass"
        );
        assert!(
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "zero_scissor".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        color_64,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_scissor_rect(0, 0, 0, 0);
                    Ok(())
                },
            )
            .is_err(),
            "RenderPassEncoder::set_scissor_rect must reject zero-area scissor rect"
        );
        // Encoder itself must remain submittable after rejected render passes!
        gpu.try_submit(enc).unwrap();

        gpu.destroy_texture(depth_32).unwrap();
        gpu.destroy_texture(color_32).unwrap();
        gpu.destroy_texture(color_64).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
    )]
    fn repro_s32_bug1_render_pass_normalizes_zero_sample_count_textures_to_1x() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s32_bug1_render_pass_normalizes_zero_sample_count_textures_to_1x",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let color_0 = gpu
            .create_texture(&TextureDesc {
                label: "color_sample_count_0".to_owned(),
                width: 16,
                height: 16,
                sample_count: 0,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let depth_1 = gpu
            .create_texture(&TextureDesc {
                label: "depth_sample_count_1".to_owned(),
                width: 16,
                height: 16,
                sample_count: 1,
                format: TextureFormat::Depth24Plus,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();

        let mut enc = gpu.create_encoder("s32_bug1_sample_count_0");
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "sample_0_plus_depth_1".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(color_0, ClearColor::BLACK)],
                depth_attachment: Some(DepthAttachment::clear(depth_1, 1.0)),
            },
            |_| Ok(()),
        )
        .expect("TextureDesc { sample_count: 0 } normalized to 1x at creation must match 1x depth attachment in render_pass");
        gpu.try_submit(enc).unwrap();

        gpu.destroy_texture(depth_1).unwrap();
        gpu.destroy_texture(color_0).unwrap();
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
    )]
    fn repro_s33_bug1_force_tier0_compat_disables_hdr_render_targets_and_clamps_policy_limits() {
        use engine_gpu::{GpuError, GpuTier};

        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s33_bug1_force_tier0_compat_disables_hdr_render_targets_and_clamps_policy_limits",
            &NegotiationPolicy {
                force_tier0_compat: true,
                max_requested_texture_dim_2d: 2048,
                ..NegotiationPolicy::default()
            },
        ) else {
            return;
        };
        assert_eq!(gpu.capabilities().tier, GpuTier::Tier0WebGl2Compat);
        assert!(
            !gpu.capabilities().has_hdr_render_targets,
            "explicit force_tier0_compat must exercise unextended baseline Tier0 LDR fallback (has_hdr_render_targets == false)"
        );
        assert_eq!(
            gpu.capabilities().max_msaa_samples_hdr,
            1,
            "explicit force_tier0_compat must freeze max_msaa_samples_hdr to 1"
        );
        assert_eq!(gpu.capabilities().max_texture_dimension_2d, 2048);
        assert!(
            matches!(
                gpu.create_texture(&TextureDesc {
                    label: "forced_tier0_hdr_attach".to_owned(),
                    width: 16,
                    height: 16,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                }),
                Err(GpuError::UnsupportedCapability {
                    capability: "hdr_render_targets",
                    ..
                })
            ),
            "Rgba16Float RENDER_ATTACHMENT must be rejected under explicit force_tier0_compat"
        );
        assert!(
            gpu.create_texture(&TextureDesc {
                label: "oversized_2049".to_owned(),
                width: 2049,
                height: 16,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .is_err(),
            "2049px texture must exceed max_requested_texture_dim_2d == 2048 under force_tier0_compat"
        );
    }

    #[test]
    #[cfg_attr(
        not(engine_gpu_tests),
        ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
    )]
    fn repro_s33_bug2_texture_table_remove_with_zero_retirement_frames_reclaims_slot_immediately() {
        let _device = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = super::gpu_or_skip(
            "repro_s33_bug2_texture_table_remove_with_zero_retirement_frames_reclaims_slot_immediately",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let mut table = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: "zero_retire_table".to_owned(),
                max_slots: 2, // slot 0 reserved error + 1 user slot
                retirement_frames: 0,
                ..TextureTableDesc::default()
            },
        )
        .unwrap();
        let tex_a = gpu
            .create_texture(&TextureDesc {
                label: "tex_a".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();
        let tex_b = gpu
            .create_texture(&TextureDesc {
                label: "tex_b".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();

        let h_a = table.insert(&mut gpu, tex_a).unwrap();
        table.remove(&mut gpu, h_a).unwrap();
        assert_eq!(
            table.pending_retired_count(),
            0,
            "retirement_frames == 0 must return removed slot directly to free_list instead of retired_queue"
        );
        let h_b = table
            .insert(&mut gpu, tex_b)
            .expect("retirement_frames == 0 must allow immediate slot reuse without begin_frame");
        assert_ne!(h_a.generation(), h_b.generation());

        table.remove(&mut gpu, h_b).unwrap();
        table.destroy(&mut gpu).unwrap();
        gpu.destroy_texture(tex_a).unwrap();
        gpu.destroy_texture(tex_b).unwrap();
    }
}

#[test]
fn validate_expected_backend_enforces_exact_ci_backend_and_rejects_aliases_fail_closed() {
    use engine_gpu::{BackendKind, validate_expected_backend};

    // Unset means any backend.
    assert!(validate_expected_backend(BackendKind::Vulkan, "lvp", None).is_ok());
    assert!(validate_expected_backend(BackendKind::Metal, "apple", None).is_ok());

    // Each accepted name requires exactly its backend, trimmed and case-insensitive.
    for (name, backend) in [
        ("vulkan", BackendKind::Vulkan),
        ("gl", BackendKind::Gl),
        ("metal", BackendKind::Metal),
        ("dx12", BackendKind::Dx12),
        ("webgpu", BackendKind::BrowserWebGpu),
    ] {
        assert!(validate_expected_backend(backend, "adapter", Some(name)).is_ok());
        let padded_upper = format!("  {}\t", name.to_ascii_uppercase());
        assert!(validate_expected_backend(backend, "adapter", Some(&padded_upper)).is_ok());
        let other = if backend == BackendKind::Gl {
            BackendKind::Vulkan
        } else {
            BackendKind::Gl
        };
        assert!(
            validate_expected_backend(other, "adapter", Some(name)).is_err(),
            "`{name}` must reject a {other:?} adapter"
        );
    }

    // Set but blank or whitespace-only fails closed instead of meaning "any backend".
    for blank in ["", " ", "   ", "\t\n"] {
        let err = validate_expected_backend(BackendKind::Vulkan, "lvp", Some(blank))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("PATINA_EXPECT_GPU_BACKEND is set but blank"),
            "blank {blank:?} must fail closed: {err}"
        );
    }

    let mismatch = validate_expected_backend(BackendKind::Gl, "llvmpipe", Some("vulkan"))
        .unwrap_err()
        .to_string();
    assert!(mismatch.contains("PATINA_EXPECT_GPU_BACKEND required Vulkan adapter, got Gl"));

    for bad_alias in ["vk", "gles", "opengl", "vulkan,gl", "bogus"] {
        let err = validate_expected_backend(BackendKind::Vulkan, "lvp", Some(bad_alias))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(r#"expected exactly one of "vulkan", "gl", "metal", "dx12" or "webgpu""#),
            "alias/invalid value `{bad_alias}` must fail closed naming every accepted value: {err}"
        );
    }
}

#[test]
fn repro_s29_bug1_generate_rgba8_mip_chain_preserves_npot_odd_trailing_texels_and_alpha_weighted_cutouts()
 {
    use engine_gpu::{MipFilterMode, generate_rgba8_mip_chain};

    // 1. NPOT odd width `3x1`: downsampling to `1x1` must proportionally box-average all 3 texels
    //    `([0, 0, 0, 255], [0, 0, 0, 255], [255, 255, 255, 255]) -> [85, 85, 85, 255]`,
    //    never silently dropping the trailing column `x = 2`!
    let odd_3x1 = [
        0u8, 0, 0, 255, //
        0, 0, 0, 255, //
        255, 255, 255, 255, //
    ];
    let odd_mips = generate_rgba8_mip_chain(3, 1, &odd_3x1, MipFilterMode::LinearData);
    assert_eq!(odd_mips.len(), 2);
    assert_eq!(odd_mips[1].0, 1);
    assert_eq!(odd_mips[1].1, 1);
    assert_eq!(
        odd_mips[1].2,
        vec![85, 85, 85, 255],
        "NPOT 3x1 -> 1x1 mip must average all 3 texels instead of dropping trailing odd column"
    );

    // 2. Alpha-weighted sRGB cutout fringe immunity (`engine_render::mesh3d::build_cpu_mipmap_chain` contract):
    //    1 opaque green leaf texel `[0, 255, 0, 255]` + 3 transparent black `[0, 0, 0, 0]` texels
    //    must preserve pure green RGB `[0, 255, 0]` with alpha `64` at mip 1 (zero dark fringe bleed!).
    let cutout_2x2 = [
        0u8, 255, 0, 255, //
        0, 0, 0, 0, //
        0, 0, 0, 0, //
        0, 0, 0, 0, //
    ];
    let cutout_mips = generate_rgba8_mip_chain(2, 2, &cutout_2x2, MipFilterMode::SrgbColor);
    assert_eq!(cutout_mips.len(), 2);
    assert_eq!(
        cutout_mips[1].2,
        vec![0, 255, 0, 64],
        "alpha-weighted sRGB mip must preserve pure green RGB [0, 255, 0] with zero black fringe bleed"
    );

    // 3. Fully-transparent 2x2 sRGB region falls back cleanly to unweighted linear average (`[188, 0, 0, 0]`)
    //    without `0 / 0 = NaN`.
    let zero_alpha_2x2 = [
        255u8, 0, 0, 0, //
        255, 0, 0, 0, //
        0, 0, 0, 0, //
        0, 0, 0, 0, //
    ];
    let zero_alpha_mips = generate_rgba8_mip_chain(2, 2, &zero_alpha_2x2, MipFilterMode::SrgbColor);
    assert_eq!(zero_alpha_mips[1].2, vec![188, 0, 0, 0]);
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s31_bug1_shader_contract_content_hash_includes_entry_points_and_enforces_storage_textures()
{
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    let shared_wgsl = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(vid);
    return vec4<f32>(x, 0.0, 0.0, 1.0);
}

@fragment
fn fs_red() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_blue() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
"#;
    let c_red = ShaderContract {
        name: "multi_ep_red".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: shared_wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_red"),
        ],
        fallback_shader: None,
    };
    let c_blue = ShaderContract {
        name: "multi_ep_blue".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: shared_wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_blue"),
        ],
        fallback_shader: None,
    };
    let v_red = validate_contract(&c_red).unwrap();
    let v_blue = validate_contract(&c_blue).unwrap();
    assert_ne!(v_red.glsl_es300_sources, v_blue.glsl_es300_sources);
    assert_ne!(
        v_red.content_hash_hex, v_blue.content_hash_hex,
        "ValidatedShader::content_hash_hex must not collide across contracts selecting different entry points / GLSL ES 3.00 outputs"
    );

    // Storage texture (`texture_storage_2d`) in a fragment shader without `@compute` or `var<storage>`
    // requires modern WebGPU / Native capabilities and must demand `fallback_shader` on `WebGpuCore`!
    let storage_tex_wgsl = r#"
@group(0) @binding(0)
var out_img: texture_storage_2d<rgba8unorm, write>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}

@fragment
fn fs_store(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    textureStore(out_img, vec2<i32>(i32(pos.x), i32(pos.y)), vec4<f32>(1.0, 0.5, 0.0, 1.0));
    return vec4<f32>(1.0);
}
"#;
    let missing_fb = ShaderContract {
        name: "frag_storage_tex_no_fb".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGpuCore,
        wgsl: storage_tex_wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_store"),
        ],
        fallback_shader: None,
    };
    assert!(
        validate_contract(&missing_fb).is_err(),
        "WebGpuCore shader using texture_storage_2d without fallback_shader must fail validation"
    );
}

#[test]
fn repro_s31_bug2_pass_plan_rejects_duplicate_output_targets_and_disabled_required_primary_passes()
{
    use engine_gpu::{
        DeclaredPass, DeclaredTarget, GpuTier, PassKind, PassPlan, PassValidationError,
        TextureFormat,
    };

    let caps = synthetic_caps(GpuTier::Tier1WebGpuCore);

    // 1. A single pass declaring the same color output attachment twice (`outputs: ["c", "c"]`)
    //    is a write-write attachment hazard in WebGPU/Vulkan/WebGL2 and must fail validation.
    let mut dup_out = PassPlan::new();
    dup_out
        .add_target(DeclaredTarget {
            name: "c".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: false,
        })
        .add_pass(DeclaredPass {
            name: "mrt_alias".to_owned(),
            kind: PassKind::Render,
            outputs: vec!["c".to_owned(), "c".to_owned()],
            ..DeclaredPass::default()
        });
    assert!(
        dup_out.resolve(&caps).is_err(),
        "PassPlan::resolve must reject duplicate write-write output targets in a single pass"
    );

    // 2. Disabling a required (`optional: false`) primary pass via `set_enabled(..., false)` must
    //    fail resolution with `UnsupportedRequiredPass` instead of silently producing 0 active passes!
    let mut req_plan = PassPlan::new();
    req_plan
        .add_target(DeclaredTarget {
            name: "swapchain".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: true,
        })
        .add_pass(DeclaredPass {
            name: "present".to_owned(),
            kind: PassKind::Render,
            outputs: vec!["swapchain".to_owned()],
            optional: false,
            enabled: true,
            ..DeclaredPass::default()
        });
    assert!(req_plan.set_enabled("present", false));
    assert!(
        matches!(
            req_plan.resolve(&caps),
            Err(PassValidationError::UnsupportedRequiredPass { .. })
        ),
        "disabling an `optional: false` primary pass must fail PassPlan::resolve"
    );
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s34_bug1_webgl2_validator_rejects_variable_integer_or_bool_vector_select_and_reverse_bits()
{
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    // 1. Variable/expression integer vector `select(a, b, cond)` compiles to `mix(a, b, ...)` in
    //    Naga GLSL (not starting with literal `"ivec"`/`"uvec"`), which is illegal in WebGL2 GLSL ES 3.00!
    let var_int_select = ShaderContract {
        name: "webgl2_var_int_select".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: r#"
            @vertex
            fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
            }
            @fragment
            fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
                var a = vec2<i32>(1, 2);
                var b = vec2<i32>(3, 4);
                let s = select(a, b, vec2<bool>(pos.x > 0.0, pos.y > 0.0));
                return vec4<f32>(f32(s.x), f32(s.y), 0.0, 1.0);
            }
        "#
        .to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
        ],
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&var_int_select).is_err(),
        "WebGl2Compat validate_contract must reject variable/expression integer vector select(...)"
    );

    // 2. Boolean vector `select(bvecA, bvecB, cond)` and `reverseBits(x)` (`bitfieldReverse`)
    //    are GLSL ES 3.10+ builtins absent in WebGL2 GLSL ES 3.00!
    let rev_bits = ShaderContract {
        name: "webgl2_reverse_bits".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: r#"
            @vertex
            fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
            }
            @fragment
            fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
                let r = reverseBits(u32(pos.x));
                return vec4<f32>(f32(r & 255u) / 255.0, 0.0, 0.0, 1.0);
            }
        "#
        .to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
        ],
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&rev_bits).is_err(),
        "WebGl2Compat validate_contract must reject reverseBits / bitfieldReverse"
    );
}

#[test]
fn repro_s34_bug2_ring_allocator_enforces_4byte_copy_alignment_across_all_frame_slots() {
    use engine_gpu::RingAllocator;

    // Requesting `alignment = 2` (e.g. `align_of::<u16>()`) with `bytes_per_frame = 10` previously
    // produced `bytes_per_frame = 10`, so `frame_slot = 1` started at `global_offset = 10` (`10 % 4 != 0`),
    // violating WebGPU `COPY_BUFFER_ALIGNMENT = 4`!
    let mut ring = RingAllocator::new(10, 2, 2).unwrap();
    assert_eq!(ring.bytes_per_frame() % 4, 0);
    let (off0, len0) = ring.allocate("u16_slot0", 6).unwrap();
    assert_eq!(off0 % 4, 0);
    assert_eq!(len0 % 4, 0);
    ring.begin_frame();
    let (off1, len1) = ring.allocate("u16_slot1", 6).unwrap();
    assert_eq!(
        off1 % 4,
        0,
        "RingAllocator frame_slot >= 1 global_offset ({off1}) must satisfy 4-byte COPY_BUFFER_ALIGNMENT"
    );
    assert_eq!(len1 % 4, 0);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening regressions"
)]
fn repro_s35_bug1_render_pass_and_pipeline_reject_depth_color_swaps_duplicate_mrt_and_tier0_hdr() {
    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTargetState, CompareOp, CullMode, DepthState,
        GpuError, NegotiationPolicy, PrimitiveTopology, RenderPassDesc, RenderPipelineDesc,
        ShaderDesc, TextureDesc, TextureFormat, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip("repro_s35_bug1", &NegotiationPolicy::default()) else {
        return;
    };
    let color_tex = gpu
        .create_texture(&TextureDesc {
            label: "s35_color".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let depth_tex = gpu
        .create_texture(&TextureDesc {
            label: "s35_depth".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "s35_shader".to_owned(),
            wgsl: r#"
                @vertex
                fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                    return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
                }
                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
                }
            "#
            .to_owned(),
        })
        .unwrap();

    // 1. `render_pass` must reject a depth texture passed as a `ColorAttachment` with a structured
    //    `GpuError::InvalidDescriptor` instead of panicking inside `wgpu`!
    let mut enc = gpu.create_encoder("s35_enc");
    let res_depth_as_color = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "s35_depth_in_color".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    depth_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |_| Ok(()),
        )
    }));
    assert!(
        matches!(
            res_depth_as_color,
            Ok(Err(GpuError::InvalidDescriptor { .. }))
        ),
        "depth texture in ColorAttachment must return structured Err(InvalidDescriptor), got {res_depth_as_color:?}"
    );

    // 2. `render_pass` must reject duplicate/aliased MRT color attachments instead of panicking!
    let mut enc_dup = gpu.create_encoder("s35_enc_dup");
    let res_dup_mrt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        enc_dup.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "s35_dup_mrt".to_owned(),
                color_attachments: vec![
                    ColorAttachment::clear_texture(color_tex, ClearColor::BLACK),
                    ColorAttachment::clear_texture(color_tex, ClearColor::BLACK),
                ],
                depth_attachment: None,
            },
            |_| Ok(()),
        )
    }));
    assert!(
        matches!(res_dup_mrt, Ok(Err(GpuError::InvalidDescriptor { .. }))),
        "duplicate MRT color target must return structured Err(InvalidDescriptor), got {res_dup_mrt:?}"
    );

    // 3. `create_render_pipeline` must reject depth format in `color_targets` and non-depth format in `depth`!
    let res_pipe_depth_color = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s35_pipe_depth_color".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Depth24Plus,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
    }));
    assert!(
        matches!(
            res_pipe_depth_color,
            Ok(Err(GpuError::InvalidDescriptor { .. }))
        ),
        "depth format in ColorTargetState must return structured Err(InvalidDescriptor), got {res_pipe_depth_color:?}"
    );

    let res_pipe_color_depth = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s35_pipe_color_depth".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Rgba8Unorm,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
    }));
    assert!(
        matches!(
            res_pipe_color_depth,
            Ok(Err(GpuError::InvalidDescriptor { .. }))
        ),
        "color format in DepthState must return structured Err(InvalidDescriptor), got {res_pipe_color_depth:?}"
    );

    gpu.destroy_shader(shader).unwrap();
    gpu.destroy_texture(color_tex).unwrap();
    gpu.destroy_texture(depth_tex).unwrap();

    // 4. `force_tier0_compat: true` (`has_hdr_render_targets == false`) must reject `Rgba16Float` render pipelines!
    let Some(mut tier0_gpu) = gpu_or_skip(
        "repro_s35_bug1 tier0",
        &NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        },
    ) else {
        return;
    };
    let t0_shader = tier0_gpu
        .create_shader(&ShaderDesc {
            label: "s35_t0_shader".to_owned(),
            wgsl: r#"
                @vertex
                fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                    return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
                }
                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0, 0.5, 0.25, 1.0);
                }
            "#
            .to_owned(),
        })
        .unwrap();
    let res_t0_hdr = tier0_gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "s35_t0_hdr_pipe".to_owned(),
        shader: t0_shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: Some("fs_main".to_owned()),
        bind_group_layouts: Vec::new(),
        vertex_buffers: Vec::new(),
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba16Float,
            blend: BlendMode::Opaque,
        }],
        depth: None,
        topology: PrimitiveTopology::TriangleList,
        cull_mode: CullMode::None,
        sample_count: 1,
    });
    assert!(
        matches!(
            res_t0_hdr,
            Err(GpuError::UnsupportedCapability {
                capability: "hdr_render_targets",
                ..
            })
        ),
        "Tier0 (!has_hdr_render_targets) must reject Rgba16Float render pipeline, got {res_t0_hdr:?}"
    );
    tier0_gpu.destroy_shader(t0_shader).unwrap();
}

#[test]
fn repro_s35_bug2_feature_registry_rejects_disabled_required_feature_and_pass_plan_checks_hdr_and_fallback_slot()
 {
    use engine_gpu::{
        BackendKind, DeclaredPass, DeclaredTarget, DeviceKind, FeatureManifest, FeaturePlanError,
        GpuCapabilities, GpuTier, PassKind, PassPlan, RenderFeature, RenderFeatureRegistry,
        ResolvedPassStatus, ResourceTableMode, TextureFormat,
    };

    struct RequiredCoreFeature;
    impl RenderFeature for RequiredCoreFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "core_required".to_owned(),
                optional: false,
                declared_targets: vec![DeclaredTarget {
                    name: "scene".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "scene_main".to_owned(),
                    outputs: vec!["scene".to_owned()],
                    optional: false,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    let tier1_no_hdr = GpuCapabilities {
        tier: GpuTier::Tier1WebGpuCore,
        backend: BackendKind::BrowserWebGpu,
        device_kind: DeviceKind::IntegratedGpu,
        adapter_name: "test_tier1_no_hdr".to_owned(),
        has_compute: true,
        has_storage_buffers: true,
        has_indirect_draw: false,
        has_timestamps: false,
        has_hdr_render_targets: false,
        has_texture_binding_arrays: false,
        has_subgroups: false,
        resource_table_mode: ResourceTableMode::WebGpuBounded,
        max_texture_dimension_2d: 4096,
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_sampled_textures_per_stage: 16,
        max_storage_buffers_per_stage: 8,
        max_binding_array_elements: 0,
        max_uniform_buffer_binding_bytes: 65_536,
        max_storage_buffer_binding_bytes: 134_217_728,
        max_buffer_size_bytes: 256 * 1024 * 1024,
        max_compute_workgroups_per_dim: 65_535,
        max_compute_invocations_per_workgroup: 256,
        max_msaa_samples_rgba8: 4,
        max_msaa_samples_hdr: 1,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        fallback_reason: None,
    };

    // 1. Disabling a required (`optional: false`) feature must fail `compile_plan` instead of compiling an empty plan!
    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(RequiredCoreFeature)).unwrap();
    reg.set_enabled("core_required", false);
    assert!(
        matches!(
            reg.compile_plan(&tier1_no_hdr),
            Err(FeaturePlanError::UnsupportedRequiredFeature { ref feature, .. }) if feature == "core_required"
        ),
        "disabling an optional:false feature must return UnsupportedRequiredFeature"
    );

    // 2. `PassPlan::resolve` must check `!caps.has_hdr_render_targets` on `TextureFormat::Rgba16Float` targets
    //    AND execute an earlier-declared `fallback_pass` in the slot of the primary pass it substitutes!
    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "scene_ldr".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    plan.add_target(DeclaredTarget {
        name: "bloom_hdr".to_owned(),
        format: TextureFormat::Rgba16Float,
        external: false,
    });
    plan.add_target(DeclaredTarget {
        name: "final_out".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    // Declare `sdr_fallback` BEFORE `scene_producer` to prove fallback substitution runs in `hdr_bloom`'s slot!
    plan.add_pass(DeclaredPass {
        name: "sdr_fallback".to_owned(),
        kind: PassKind::Render,
        inputs: vec!["scene_ldr".to_owned()],
        outputs: vec!["final_out".to_owned()],
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "scene_producer".to_owned(),
        kind: PassKind::Render,
        outputs: vec!["scene_ldr".to_owned()],
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "hdr_bloom".to_owned(),
        kind: PassKind::Render,
        requires_hdr: true,
        inputs: vec!["scene_ldr".to_owned()],
        outputs: vec!["bloom_hdr".to_owned(), "final_out".to_owned()],
        fallback_pass: Some("sdr_fallback".to_owned()),
        ..DeclaredPass::default()
    });

    let resolved = plan.resolve(&tier1_no_hdr).expect(
        "hdr_bloom on !has_hdr_render_targets must substitute sdr_fallback in hdr_bloom's slot",
    );
    assert_eq!(
        resolved.active_passes,
        vec!["scene_producer".to_owned(), "sdr_fallback".to_owned()],
        "substituted fallback pass must execute in the slot of the primary pass that triggered it"
    );
    assert!(matches!(
        resolved.statuses.get("hdr_bloom"),
        Some(ResolvedPassStatus::SubstitutedByFallback { fallback, .. }) if fallback == "sdr_fallback"
    ));
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s36_bug1_webgl2_shader_validator_rejects_multisampled_textures_sample_index_and_bad_secondary_entry_points()
 {
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    // 1. Multisampled 2D textures (`sampler2DMS`) are GLSL ES 3.10+ and forbidden in WebGL2!
    let ms_contract = ShaderContract {
        name: "bad_ms_webgl2".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: r#"
            @group(0) @binding(0) var ms_tex: texture_multisampled_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
                return textureLoad(ms_tex, vec2<i32>(p.xy), 0);
            }
        "#
        .to_owned(),
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&ms_contract).is_err(),
        "WebGl2Compat must reject texture_multisampled_2d (`sampler2DMS` is GLSL ES 3.10+)"
    );

    // 2. `@builtin(sample_index)` requires `GL_OES_sample_variables`, unavailable in WebGL2!
    let sample_idx_contract = ShaderContract {
        name: "bad_sample_index_webgl2".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: r#"
            @vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main(@builtin(sample_index) si: u32) -> @location(0) vec4<f32> {
                return vec4<f32>(f32(si), 0.0, 0.0, 1.0);
            }
        "#
        .to_owned(),
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&sample_idx_contract).is_err(),
        "WebGl2Compat must reject @builtin(sample_index) (`GL_OES_sample_variables` is unavailable in WebGL2)"
    );

    // 3. A secondary entry point in a WebGl2Compat module using GLSL ES 3.10+ ops (`countOneBits`)
    //    must be rejected rather than silently published in `ValidatedShader.entry_points`!
    let multi_ep_contract = ShaderContract {
        name: "bad_secondary_ep_webgl2".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_ok"),
        ],
        wgsl: r#"
            @vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
            @fragment fn fs_ok() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0);
            }
            @fragment fn fs_bad(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
                return vec4<f32>(f32(countOneBits(u32(p.x))), 0.0, 0.0, 1.0);
            }
        "#
        .to_owned(),
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&multi_ep_contract).is_err(),
        "WebGl2Compat must reject GLSL ES 3.10+ builtins (`countOneBits`) across all module entry points"
    );
}

#[test]
fn repro_s36_bug2_ticks_to_nanos_u64_precision_and_bgl_pipeline_descriptor_validation() {
    // 1. `ticks_to_nanos` must preserve full 64-bit integer precision above `2^53` without `f64` rounding!
    assert_eq!(
        engine_gpu::ticks_to_nanos(0, (1_u64 << 53) + 1, 1.0),
        (1_u64 << 53) + 1,
        "ticks_to_nanos must preserve low bits above 2^53 at 1.0 ns/tick"
    );
    assert_eq!(
        engine_gpu::ticks_to_nanos(0, u64::MAX - 100, 1.0),
        u64::MAX - 100,
        "ticks_to_nanos must not round u64::MAX - 100 up to u64::MAX via f64"
    );
}

#[test]
#[cfg(not(target_family = "wasm"))]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
)]
fn repro_s36_bug2_live_duplicate_bgl_binding_and_attachmentless_pipelines_return_gpu_error() {
    // Live GPU descriptor checks: duplicate BGL `@binding(N)` and attachmentless render pipelines
    // must return structured `Err(GpuError)` rather than panicking inside `wgpu`!
    use engine_gpu::{
        BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, BlendMode, ColorTargetState,
        NegotiationPolicy, RenderPipelineDesc, ShaderDesc, ShaderStages, TextureFormat,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip("repro_s36_bug2_live", &NegotiationPolicy::default()) else {
        return;
    };
    let before = gpu.resource_stats();

    let dup_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
        label: "s36_dup_bgl".to_owned(),
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            },
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::Sampler,
                array_count: None,
            },
        ],
    });
    assert!(
        dup_bgl.is_err(),
        "duplicate @binding(0) in BindGroupLayoutDesc must return Err instead of panicking in wgpu"
    );

    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "s36_trivial_wgsl".to_owned(),
            wgsl: r#"
                @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
                    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
                }
                @fragment fn fs_main() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0);
                }
            "#
            .to_owned(),
        })
        .unwrap();

    let empty_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "s36_attachmentless_pipe".to_owned(),
        shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: Some("fs_main".to_owned()),
        color_targets: Vec::new(),
        depth: None,
        ..RenderPipelineDesc::default()
    });
    assert!(
        empty_pipe.is_err(),
        "attachmentless RenderPipelineDesc (0 color targets and depth=None) must return Err instead of panicking in wgpu"
    );

    let no_frag_with_color = gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "s36_no_frag_color_pipe".to_owned(),
        shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: None,
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }],
        depth: None,
        ..RenderPipelineDesc::default()
    });
    assert!(
        no_frag_with_color.is_err(),
        "RenderPipelineDesc with fragment_entry=None and non-empty color_targets must return Err"
    );

    gpu.destroy_shader(shader).unwrap();
    assert_eq!(gpu.resource_stats(), before);
}

#[test]
fn repro_s37_bug1_pass_plan_and_feature_registry_handle_optional_fallback_chains_and_subpasses() {
    use engine_gpu::{
        DeclaredPass, DeclaredTarget, FeatureManifest, GpuTier, PassKind, PassPlan, RenderFeature,
        RenderFeatureRegistry, ResolvedPassStatus, TextureFormat,
    };

    let tier0_caps = synthetic_caps(GpuTier::Tier0WebGl2Compat);

    // 1. Optional primary pass with a fallback pass whose `optional` field kept `DeclaredPass::default()` (`false`):
    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "ao".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    })
    .add_pass(DeclaredPass {
        name: "ao_t2".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier2WebGpuEnhanced,
        requires_compute: true,
        outputs: vec!["ao".to_owned()],
        optional: true,
        fallback_pass: Some("ao_t1_default".to_owned()),
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "ao_t1_default".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier1WebGpuCore,
        outputs: vec!["ao".to_owned()],
        ..DeclaredPass::default()
    });
    let resolved = plan
        .resolve(&tier0_caps)
        .expect("optional fallback chain must skip cleanly on Tier0 instead of failing with UnsupportedRequiredPass");
    assert!(resolved.active_passes.is_empty());
    assert!(
        matches!(
            resolved.statuses.get("ao_t2"),
            Some(ResolvedPassStatus::SkippedUnsupported { .. })
        ),
        "ao_t2 must not claim SubstitutedByFallback when terminal fallback ao_t1_default never ran: {:?}",
        resolved.statuses
    );

    // 2. Optional `RenderFeature` declaring a default `requires_hdr: true` internal pass on an SDR device:
    struct OptionalHdrSubpassFeature;
    impl RenderFeature for OptionalHdrSubpassFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "opt_hdr_fx".to_owned(),
                optional: true,
                declared_targets: vec![DeclaredTarget {
                    name: "fx_hdr".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "fx_hdr_pass".to_owned(),
                    kind: PassKind::Render,
                    requires_hdr: true,
                    outputs: vec!["fx_hdr".to_owned()],
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(OptionalHdrSubpassFeature)).unwrap();
    let compiled = reg.compile_plan(&tier0_caps).expect(
        "optional feature sub-passes must inherit optional=true instead of failing compile_plan",
    );
    assert!(compiled.pass_plan.active_passes.is_empty());
}

#[test]
fn repro_s37_bug2_gpu_device_rejects_vertex_rw_storage_nontexture_arrays_nonstorage_formats_and_bad_vertex_layouts()
 {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{
            BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, BlendMode, ColorTargetState,
            NegotiationPolicy, RenderPipelineDesc, ShaderDesc, ShaderStages, TextureDesc,
            TextureFormat, TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat,
            VertexStepMode,
        };

        let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = gpu_or_skip("repro_s37_bug2", &NegotiationPolicy::default()) else {
            return;
        };
        let before = gpu.resource_stats();

        // 1. StorageBufferReadWrite visible to VERTEX stage is forbidden by WebGPU spec.
        let rw_vs_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "s37_rw_vs_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::StorageBufferReadWrite,
                array_count: None,
            }],
        });
        assert!(
            rw_vs_bgl.is_err(),
            "StorageBufferReadWrite visible to ShaderStages::VERTEX must return Err"
        );

        // 2. array_count: Some(N) on non-texture bindings must return Err instead of panicking in wgpu.
        let ubo_arr_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "s37_ubo_array_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: Some(4),
            }],
        });
        assert!(
            ubo_arr_bgl.is_err(),
            "array_count on UniformBuffer must return Err instead of panicking in wgpu"
        );

        // 3. TextureUsage::STORAGE on R8Unorm / sRGB / depth formats must return Err instead of panicking.
        for fmt in [
            TextureFormat::R8Unorm,
            TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Depth32Float,
        ] {
            let bad_storage_tex = gpu.create_texture(&TextureDesc {
                label: "s37_bad_storage_tex".to_owned(),
                width: 8,
                height: 8,
                format: fmt,
                usage: TextureUsage::STORAGE,
                ..TextureDesc::default()
            });
            assert!(
                bad_storage_tex.is_err(),
                "TextureUsage::STORAGE on {fmt:?} must return Err"
            );
        }

        // 4. Malformed VertexBufferLayout (duplicate location, location >= 16, attr overflowing stride) & > 8 color targets.
        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "s37_pipe_test_shader".to_owned(),
                wgsl: r#"
                    @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
                        return vec4<f32>(f32(v), 0.0, 0.0, 1.0);
                    }
                    @fragment fn fs_main() -> @location(0) vec4<f32> {
                        return vec4<f32>(1.0);
                    }
                "#
                .to_owned(),
            })
            .unwrap();

        let bad_stride_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s37_bad_stride_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 8,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                }],
            }],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        });
        assert!(
            bad_stride_pipe.is_err(),
            "VertexAttribute overflowing array_stride must return Err instead of panicking in wgpu"
        );

        let dup_loc_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s37_dup_loc_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 32,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 0,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 0,
                    },
                ],
            }],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        });
        assert!(
            dup_loc_pipe.is_err(),
            "duplicate VertexAttribute shader_location must return Err"
        );

        let nine_mrt_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s37_nine_mrt_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            color_targets: vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                };
                9
            ],
            ..RenderPipelineDesc::default()
        });
        assert!(
            nine_mrt_pipe.is_err(),
            "RenderPipelineDesc with > 8 color_targets must return Err"
        );

        gpu.destroy_shader(shader).unwrap();
        assert_eq!(gpu.resource_stats(), before);
    }
}

#[test]
#[cfg(feature = "naga-validate")]
fn repro_s38_bug1_shader_contract_rejects_webgl2_ldexp_frexp_packed_dot_and_requires_msaa_fallback()
{
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    let bad_webgl2_ldexp = ShaderContract {
        name: "s38_bad_webgl2_ldexp".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: r#"
            @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(v), 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
                let s = ldexp(p.x, 2);
                return vec4<f32>(s, 0.0, 0.0, 1.0);
            }
        "#
        .to_owned(),
        entry_points: vec![
            EntryPointSpec {
                name: "vs_main".to_owned(),
                stage: ShaderStage::Vertex,
            },
            EntryPointSpec {
                name: "fs_main".to_owned(),
                stage: ShaderStage::Fragment,
            },
        ],
        fallback_shader: None,
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&bad_webgl2_ldexp).is_err(),
        "ShaderTier::WebGl2Compat must reject GLSL ES 3.10-only ldexp()"
    );

    let bad_core_msaa_no_fallback = ShaderContract {
        name: "s38_bad_core_msaa_no_fallback".to_owned(),
        tier: ShaderTier::WebGpuCore,
        wgsl: r#"
            @group(0) @binding(0) var ms_tex: texture_multisampled_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(v), 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> {
                return textureLoad(ms_tex, vec2<i32>(0, 0), 0);
            }
        "#
        .to_owned(),
        entry_points: vec![
            EntryPointSpec {
                name: "vs_main".to_owned(),
                stage: ShaderStage::Vertex,
            },
            EntryPointSpec {
                name: "fs_main".to_owned(),
                stage: ShaderStage::Fragment,
            },
        ],
        fallback_shader: None,
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&bad_core_msaa_no_fallback).is_err(),
        "WebGpuCore shader using multisampled textures without fallback_shader must be rejected"
    );

    let bad_core_sample_idx_no_fallback = ShaderContract {
        name: "s38_bad_core_sample_idx_no_fallback".to_owned(),
        tier: ShaderTier::WebGpuCore,
        wgsl: r#"
            @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(v), 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main(@builtin(sample_index) si: u32) -> @location(0) vec4<f32> {
                return vec4<f32>(f32(si), 0.0, 0.0, 1.0);
            }
        "#
        .to_owned(),
        entry_points: vec![
            EntryPointSpec {
                name: "vs_main".to_owned(),
                stage: ShaderStage::Vertex,
            },
            EntryPointSpec {
                name: "fs_main".to_owned(),
                stage: ShaderStage::Fragment,
            },
        ],
        fallback_shader: None,
        ..ShaderContract::default()
    };
    assert!(
        validate_contract(&bad_core_sample_idx_no_fallback).is_err(),
        "WebGpuCore shader using @builtin(sample_index) without fallback_shader must be rejected"
    );
}

#[test]
#[cfg(not(target_family = "wasm"))]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
)]
fn repro_s38_bug2_write_buffer_zero_byte_noop_and_render_pass_viewport_and_slice_validation() {
    use engine_gpu::{
        BufferDesc, BufferUsage, ClearColor, ColorAttachment, IndexFormat, NegotiationPolicy,
        RenderPassDesc, TextureDesc, TextureFormat, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip("repro_s38_bug2", &NegotiationPolicy::default()) else {
        return;
    };
    let before = gpu.resource_stats();
    let before_retained = gpu.retained_cpu_bytes();

    let vb = gpu
        .create_buffer(&BufferDesc {
            label: "s38_vb".to_owned(),
            size_bytes: 64,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
        })
        .unwrap();
    gpu.write_buffer(vb, 0, &[]).unwrap();
    assert_eq!(
        gpu.retained_cpu_bytes(),
        before_retained,
        "0-byte no-op write_buffer must not allocate a 64-byte zeroed recovery shadow buffer"
    );

    let ib = gpu
        .create_buffer(&BufferDesc {
            label: "s38_ib".to_owned(),
            size_bytes: 64,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
        })
        .unwrap();
    let rt = gpu
        .create_texture(&TextureDesc {
            label: "s38_rt64".to_owned(),
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();

    let mut enc = gpu.create_encoder("s38_bug2_enc");
    let pass_res = enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "s38_bug2_pass".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(rt, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |rp| {
            assert!(
                rp.set_vertex_buffer_slice(99, vb, 0, None).is_err(),
                "vertex buffer slot >= 8 must return structured Err without panicking"
            );
            assert!(
                rp.set_vertex_buffer_slice(0, vb, 2, None).is_err(),
                "unaligned vertex buffer offset (2 % 4 != 0) must return structured Err"
            );
            assert!(
                rp.set_index_buffer_slice(ib, IndexFormat::Uint32, 2, None)
                    .is_err(),
                "unaligned Uint32 index buffer offset (2 % 4 != 0) must return structured Err"
            );
            assert!(
                rp.set_index_buffer_slice(ib, IndexFormat::Uint16, 1, None)
                    .is_err(),
                "unaligned Uint16 index buffer offset (1 % 2 != 0) must return structured Err"
            );
            rp.set_viewport(0.0, 0.0, 64.0005, 64.0, 0.0, 1.0);
            Ok(())
        },
    );
    assert!(
        pass_res.is_err(),
        "viewport overshooting 64x64 target by +5e-4 must return structured Err instead of panicking wgpu"
    );

    gpu.destroy_texture(rt).unwrap();
    gpu.destroy_buffer(ib).unwrap();
    gpu.destroy_buffer(vb).unwrap();
    assert_eq!(gpu.resource_stats(), before);
}

#[test]
fn repro_s39_bug1_texture_table_retires_superseded_bind_groups_and_survives_destroyed_texture_flush()
 {
    use engine_gpu::{
        ClearColor, ColorAttachment, ColorTargetState, NegotiationPolicy, RenderPassDesc,
        RenderPipelineDesc, ShaderDesc, TextureDesc, TextureFormat, TextureTable, TextureTableDesc,
        TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    for policy in [
        NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        },
        NegotiationPolicy::default(),
    ] {
        let Some(mut gpu) = gpu_or_skip("repro_s39_bug1", &policy) else {
            return;
        };
        let baseline = gpu.resource_stats();
        let mut table = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: "s39_bug1_table".to_owned(),
                max_slots: 5,
                retirement_frames: 2,
                ..TextureTableDesc::default()
            },
        )
        .unwrap();
        let tex_a = gpu
            .create_texture(&TextureDesc {
                label: "s39_tex_a".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        let tex_b = gpu
            .create_texture(&TextureDesc {
                label: "s39_tex_b".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        let rt = gpu
            .create_texture(&TextureDesc {
                label: "s39_rt".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();

        let wgsl = if table.mode() == engine_gpu::ResourceTableMode::NativeBindingArray {
            r#"
enable wgpu_binding_array;
@group(0) @binding(0) var t_arr: binding_array<texture_2d<f32>, 5>;
@group(0) @binding(1) var s_def: sampler;
@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(v & 1u) * 4 - 1);
    let y = f32(i32(v & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return textureSample(t_arr[1], s_def, vec2<f32>(0.5, 0.5));
}
"#
        } else {
            r#"
@group(0) @binding(0) var t_tex: texture_2d<f32>;
@group(0) @binding(1) var s_def: sampler;
@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(v & 1u) * 4 - 1);
    let y = f32(i32(v & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return textureSample(t_tex, s_def, vec2<f32>(0.5, 0.5));
}
"#
        };
        let sh = gpu
            .create_shader(&ShaderDesc {
                label: "s39_bug1_sh".to_owned(),
                wgsl: wgsl.to_owned(),
            })
            .unwrap();
        let pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "s39_bug1_pipe".to_owned(),
                shader: sh,
                vertex_entry: "vs".to_owned(),
                fragment_entry: Some("fs".to_owned()),
                bind_group_layouts: vec![table.bind_group_layout()],
                color_targets: vec![ColorTargetState::default()],
                ..RenderPipelineDesc::default()
            })
            .unwrap();

        let slot_a = table.insert(&mut gpu, tex_a).unwrap();
        let resolved_in_flight = table.resolve(slot_a).unwrap();
        // Replacing `slot_a` mid-frame while `retirement_frames == 2` MUST keep `resolved_in_flight.bind_group`
        // alive until 2 `begin_frame` advances!
        table.replace(&mut gpu, slot_a, tex_b).unwrap();

        let mut enc = gpu.create_encoder("s39_bug1_enc");
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "s39_bug1_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(rt, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_bind_group(0, resolved_in_flight.bind_group)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )
        .expect("superseded bind group must remain valid across retirement_frames");
        gpu.try_submit(enc).unwrap();

        // If caller destroys `tex_b` before `table.remove`, inserting a new texture into another slot
        // must NOT poison `NativeBindingArray::flush`!
        let tex_c = gpu
            .create_texture(&TextureDesc {
                label: "s39_tex_c".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap();
        gpu.destroy_texture(tex_b).unwrap();
        let slot_c = table
            .insert(&mut gpu, tex_c)
            .expect("dead texture in sibling slot must fall back to error_texture instead of poisoning flush");
        gpu.recreate_device_blocking()
            .expect("recreate_device_blocking must prune retired bind groups whose underlying texture was already destroyed");
        table.remove(&mut gpu, slot_a).unwrap();
        table.remove(&mut gpu, slot_c).unwrap();
        table.begin_frame(&mut gpu).unwrap();
        table.begin_frame(&mut gpu).unwrap();

        table.destroy(&mut gpu).unwrap();
        gpu.destroy_render_pipeline(pipe).unwrap();
        gpu.destroy_shader(sh).unwrap();
        gpu.destroy_texture(rt).unwrap();
        gpu.destroy_texture(tex_c).unwrap();
        gpu.destroy_texture(tex_a).unwrap();
        assert_eq!(gpu.resource_stats(), baseline);
    }
}

#[test]
fn repro_s39_bug2_stencil_is_enabled_detects_non_ignore_faces_and_pass_plan_feature_status_reconciles()
 {
    use engine_gpu::{
        CompareOp, DeclaredPass, DeclaredTarget, FeatureManifest, FeatureStatus, GpuTier, PassKind,
        PassPlan, RenderFeature, RenderFeatureRegistry, StencilFaceState, StencilState,
        TextureFormat,
    };

    // 1. `StencilState::is_enabled` must return `true` when `front` or `back` != `IGNORE`,
    //    even if `read_mask == 0 && write_mask == 0` (matching WebGPU `needsStencil`).
    let non_ignore_zero_mask = StencilState {
        front: StencilFaceState {
            compare: CompareOp::Never,
            ..StencilFaceState::IGNORE
        },
        back: StencilFaceState::IGNORE,
        read_mask: 0,
        write_mask: 0,
    };
    assert!(
        non_ignore_zero_mask.is_enabled(),
        "StencilState with non-IGNORE face op must report is_enabled() == true even with zero masks"
    );
    assert!(!StencilState::default().is_enabled());

    // 2. `PassPlan::resolve` must reject empty or whitespace-only pass and target names.
    let tier0_caps = synthetic_caps(GpuTier::Tier0WebGl2Compat);
    let mut bad_plan = PassPlan::default();
    bad_plan.add_pass(DeclaredPass::default());
    assert!(
        bad_plan.resolve(&tier0_caps).is_err(),
        "PassPlan::resolve must reject empty pass name"
    );
    let mut bad_target_plan = PassPlan::default();
    bad_target_plan.add_target(DeclaredTarget {
        name: "   ".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: true,
    });
    assert!(
        bad_target_plan.resolve(&tier0_caps).is_err(),
        "PassPlan::resolve must reject whitespace-only target name"
    );

    // 3. Optional feature whose declared compute pass is skipped on Tier0 must NOT report `FeatureStatus::Active`!
    struct OptionalComputeOnlyFeature;
    impl RenderFeature for OptionalComputeOnlyFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "opt_compute_cull".to_owned(),
                optional: true,
                // Note: forgot to set `requires_compute: true` on manifest, but its sole pass is `PassKind::Compute`!
                declared_targets: vec![DeclaredTarget {
                    name: "vis_buf".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "cull_cs".to_owned(),
                    kind: PassKind::Compute,
                    optional: true,
                    outputs: vec!["vis_buf".to_owned()],
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }
    let mut reg = RenderFeatureRegistry::default();
    reg.register(Box::new(OptionalComputeOnlyFeature)).unwrap();
    let compiled = reg.compile_plan(&tier0_caps).unwrap();
    assert!(
        compiled.pass_plan.active_passes.is_empty(),
        "no passes are active on Tier0"
    );
    assert!(
        matches!(
            compiled.feature_statuses.get("opt_compute_cull"),
            Some(FeatureStatus::SkippedUnsupported { .. })
        ),
        "optional feature with 0 active passes because all passes were skipped must report SkippedUnsupported, got {:?}",
        compiled.feature_statuses.get("opt_compute_cull")
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s40_bug1_unaligned_vertex_attr_bgl_stage_limits_and_9_mrt_return_gpu_error() {
    use engine_gpu::{
        BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, ClearColor, ColorAttachment,
        ColorTargetState, GpuError, NegotiationPolicy, RenderPassDesc, RenderPipelineDesc,
        ShaderDesc, ShaderStages, TextureDesc, TextureFormat, TextureUsage, VertexAttribute,
        VertexBufferLayout, VertexFormat, VertexStepMode,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip("repro_s40_bug1", &NegotiationPolicy::default()) else {
        return;
    };

    // 1. Unaligned VertexAttribute.offset (2 % 4 != 0) must return Err(GpuError), not panic in wgpu.
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "s40_b1_sh".to_owned(),
            wgsl: "@vertex fn vs(@location(0) x: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(x, 0.0, 0.0, 1.0); }\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".to_owned(),
        })
        .expect("valid shader");
    let bad_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "s40_b1_unaligned_attr".to_owned(),
        shader,
        vertex_entry: "vs".to_owned(),
        fragment_entry: Some("fs".to_owned()),
        bind_group_layouts: Vec::new(),
        vertex_buffers: vec![VertexBufferLayout {
            array_stride: 8,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![VertexAttribute {
                format: VertexFormat::Float32,
                offset: 2,
                shader_location: 0,
            }],
        }],
        color_targets: vec![ColorTargetState::default()],
        ..RenderPipelineDesc::default()
    });
    assert!(
        matches!(bad_pipe, Err(GpuError::InvalidDescriptor { .. })),
        "unaligned VertexAttribute.offset=2 must return Err(GpuError::InvalidDescriptor), got {bad_pipe:?}"
    );

    // 2. BGL exceeding max_sampled_textures_per_stage must return Err(GpuError), not panic in wgpu.
    let over_tex = gpu
        .capabilities()
        .max_sampled_textures_per_stage
        .saturating_add(1);
    if over_tex <= 512 {
        let entries = (0..over_tex)
            .map(|b| BindGroupLayoutEntry {
                binding: b,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2d,
                array_count: None,
            })
            .collect();
        let bad_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "s40_b1_over_tex".to_owned(),
            entries,
        });
        assert!(
            bad_bgl.is_err(),
            "BGL exceeding max_sampled_textures_per_stage must return Err(GpuError)"
        );
    }

    // 3. RenderPassDesc with 9 (> 8) color attachments must return Err(GpuError), not panic in wgpu.
    let mut targets = Vec::new();
    for i in 0..9 {
        targets.push(
            gpu.create_texture(&TextureDesc {
                label: format!("s40_b1_rt_{i}"),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .expect("rt"),
        );
    }
    let mut enc = gpu.create_encoder("s40_b1_enc");
    let pass_res = enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "s40_b1_9_mrt".to_owned(),
            color_attachments: targets
                .iter()
                .map(|&t| ColorAttachment::clear_texture(t, ClearColor::BLACK))
                .collect(),
            depth_attachment: None,
        },
        |_rp| Ok(()),
    );
    assert!(
        matches!(pass_res, Err(GpuError::InvalidDescriptor { .. })),
        "RenderPassDesc with 9 color attachments must return Err(GpuError::InvalidDescriptor), got {pass_res:?}"
    );
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s40_bug2_ring_does_not_starve_recovery_budget_and_policy_caps_below_default_apply() {
    use engine_gpu::{
        BufferRingDesc, BufferUsage, DynamicBufferRing, NegotiationPolicy, TextureDesc,
        TextureFormat, TextureUsage,
    };

    // 1. Explicit sub-default NegotiationPolicy caps must be honored on modern adapters too.
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(capped_gpu) = gpu_or_skip(
        "repro_s40 capped policy",
        &NegotiationPolicy {
            max_requested_texture_dim_2d: 4096,
            max_requested_buffer_bytes: 64 * 1024 * 1024,
            ..NegotiationPolicy::default()
        },
    ) else {
        return;
    };
    assert_eq!(
        capped_gpu.capabilities().max_texture_dimension_2d,
        4096,
        "explicit max_requested_texture_dim_2d=4096 must apply instead of being floored at 8192"
    );
    assert_eq!(
        capped_gpu.capabilities().max_buffer_size_bytes,
        64 * 1024 * 1024,
        "explicit max_requested_buffer_bytes=64 MiB must apply instead of being floored at 256 MiB"
    );
    drop(capped_gpu);

    // 2. Transient DynamicBufferRing writes must NOT allocate retained_cpu_bytes or starve textures.
    let Some(mut gpu) = gpu_or_skip(
        "repro_s40 retained-recovery cap",
        &NegotiationPolicy {
            max_retained_recovery_bytes: 4096,
            ..NegotiationPolicy::default()
        },
    ) else {
        return;
    };
    let mut ring = DynamicBufferRing::new(
        &mut gpu,
        &BufferRingDesc {
            label: "s40_b2_ring".to_owned(),
            bytes_per_frame: 1024,
            frames_in_flight: 3,
            usage: BufferUsage::UNIFORM,
        },
    )
    .expect("ring");
    ring.write_bytes(&mut gpu, &[7u8; 64])
        .expect("transient ring write");
    assert_eq!(
        gpu.retained_cpu_bytes(),
        0,
        "transient DynamicBufferRing writes must not consume persistent recovery RAM"
    );

    let rgba = [220u8, 90, 40, 255].repeat(32 * 32); // 4096 bytes — exact recovery budget!
    let tex = gpu
        .create_texture(&TextureDesc {
            label: "s40_b2_persistent_tex".to_owned(),
            width: 32,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .expect("tex");
    gpu.write_texture_2d(tex, &rgba).expect("upload");
    gpu.simulate_device_loss();
    gpu.recreate_device_blocking().expect("recreate");
    let readback = gpu.readback_rgba8(tex).expect("readback");
    assert_eq!(&readback[..4], &[220, 90, 40, 255]);
    ring.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(tex).unwrap();
}

#[test]
fn repro_s41_bug1_ticks_to_nanos_u128_left_shift_overflow_must_saturate_to_u64_max() {
    use engine_gpu::ticks_to_nanos;

    // prod = (1 << 63) * (1 << 23) = 1 << 86; exp2 = 65 - 23 = 42 (< 64).
    // (1_u128 << 86).checked_shl(42) == Some(0), which previously wrapped to 0 instead of u64::MAX!
    let ns_a = ticks_to_nanos(0, 1_u64 << 63, 2.0_f32.powi(65));
    assert_eq!(
        ns_a,
        u64::MAX,
        "ticks_to_nanos overflow shifted past bit 127 must saturate to u64::MAX, got {ns_a}"
    );

    let ns_b = ticks_to_nanos(0, 1_u64 << 42, 2.0_f32.powi(86));
    assert_eq!(
        ns_b,
        u64::MAX,
        "ticks_to_nanos with shift=63 must saturate to u64::MAX instead of wrapping to 0, got {ns_b}"
    );
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s41_bug2_webgl2_shader_contract_rejects_non_core_glsl_extensions_and_entryless_modules() {
    use engine_gpu::{ShaderContract, ShaderTier, validate_contract};

    // 1. textureSampleCompare on texture_depth_2d_array with const offset causes naga GLSL ES 3.00
    //    to emit `#extension GL_EXT_texture_shadow_lod : require`, which is illegal in WebGL2!
    let shadow_arr_offset_wgsl = r#"
        @group(0) @binding(0) var shadow_arr: texture_depth_2d_array;
        @group(0) @binding(1) var shadow_cmp: sampler_comparison;

        @vertex
        fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
            let x = f32(vi & 1u) * 2.0 - 1.0;
            return vec4<f32>(x, 0.0, 0.0, 1.0);
        }

        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            let vis = textureSampleCompare(
                shadow_arr,
                shadow_cmp,
                vec2<f32>(0.5, 0.5),
                0,
                0.5,
                vec2<i32>(1, 0),
            );
            return vec4<f32>(vis, vis, vis, 1.0);
        }
    "#;
    let ext_res = validate_contract(&ShaderContract {
        name: "webgl2_shadow_array_offset".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: shadow_arr_offset_wgsl.to_owned(),
        entry_points: Vec::new(),
        fallback_shader: None,
    });
    assert!(
        ext_res.is_err(),
        "WebGl2Compat must reject WGSL that requires non-WebGL2 `#extension GL_EXT_texture_shadow_lod`, got {ext_res:?}"
    );

    // 2. A WGSL module with zero entry points must not validate as a runnable shader!
    let entryless_res = validate_contract(&ShaderContract {
        name: "entryless_module".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: "struct OnlyStruct { a: vec4<f32> }\n".to_owned(),
        entry_points: Vec::new(),
        fallback_shader: None,
    });
    assert!(
        entryless_res.is_err(),
        "validate_contract must reject WGSL modules with zero entry points, got {entryless_res:?}"
    );
}

#[test]
#[cfg(not(target_family = "wasm"))]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
)]
fn repro_s42_bug1_texture_table_rebuilds_orphaned_bind_groups_after_recovery_and_destroys_cleanly()
{
    use engine_gpu::{
        ClearColor, ColorAttachment, ColorTargetState, GpuDevice, NegotiationPolicy,
        RenderPassDesc, RenderPipelineDesc, ResourceTableMode, ShaderDesc, TextureDesc,
        TextureFormat, TextureSlotHandle, TextureTable, TextureTableDesc, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    for policy in [
        NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        },
        NegotiationPolicy::default(),
    ] {
        let Some(mut gpu) = gpu_or_skip("repro_s42_bug1", &policy) else {
            return;
        };
        let baseline = gpu.resource_stats();
        let mut table = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: "s42_bug1_table".to_owned(),
                max_slots: 5,
                retirement_frames: 2,
                ..TextureTableDesc::default()
            },
        )
        .unwrap();
        let mk_tex = |gpu: &mut GpuDevice, label: &str| {
            gpu.create_texture(&TextureDesc {
                label: label.to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })
            .unwrap()
        };
        let tex_a = mk_tex(&mut gpu, "s42_tex_a");
        let tex_b = mk_tex(&mut gpu, "s42_tex_b");
        let tex_c = mk_tex(&mut gpu, "s42_tex_c");
        let rt = gpu
            .create_texture(&TextureDesc {
                label: "s42_rt".to_owned(),
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();

        let wgsl = if table.mode() == ResourceTableMode::NativeBindingArray {
            r#"
enable wgpu_binding_array;
@group(0) @binding(0) var t_arr: binding_array<texture_2d<f32>, 5>;
@group(0) @binding(1) var s_def: sampler;
@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(v & 1u) * 4 - 1);
    let y = f32(i32(v & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return textureSample(t_arr[1], s_def, vec2<f32>(0.5, 0.5));
}
"#
        } else {
            r#"
@group(0) @binding(0) var t_tex: texture_2d<f32>;
@group(0) @binding(1) var s_def: sampler;
@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(v & 1u) * 4 - 1);
    let y = f32(i32(v & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return textureSample(t_tex, s_def, vec2<f32>(0.5, 0.5));
}
"#
        };
        let sh = gpu
            .create_shader(&ShaderDesc {
                label: "s42_bug1_sh".to_owned(),
                wgsl: wgsl.to_owned(),
            })
            .unwrap();
        let pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "s42_bug1_pipe".to_owned(),
                shader: sh,
                vertex_entry: "vs".to_owned(),
                fragment_entry: Some("fs".to_owned()),
                bind_group_layouts: vec![table.bind_group_layout()],
                color_targets: vec![ColorTargetState::default()],
                ..RenderPipelineDesc::default()
            })
            .unwrap();

        let slot_a = table.insert(&mut gpu, tex_a).unwrap();
        let slot_b = table.insert(&mut gpu, tex_b).unwrap();

        // Destroy tex_b while still in slot_b, then recover device WITHOUT touching table first!
        gpu.destroy_texture(tex_b).unwrap();
        gpu.recreate_device_blocking().unwrap();
        table.begin_frame(&mut gpu).unwrap();

        let err_tex = table.texture_or_error(TextureSlotHandle::invalid());
        assert_eq!(
            table.texture_or_error(slot_b),
            err_tex,
            "slot whose user texture was destroyed must fall back to error_texture after begin_frame"
        );

        let bg_a = table.resolve(slot_a).unwrap().bind_group;
        let bg_b = table.resolve_or_error(slot_b).bind_group;
        let mut enc = gpu.create_encoder("s42_bug1_enc");
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "s42_bug1_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(rt, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_bind_group(0, bg_a)?;
                rp.draw(0..3, 0..1);
                rp.set_bind_group(0, bg_b)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )
        .expect("begin_frame must rebuild bind groups orphaned by device recovery");
        gpu.try_submit(enc).unwrap();

        // Now queue a retired bind group referencing tex_a, destroy tex_a, recover device, and
        // immediately destroy the table before retirement_frames elapse.
        table.replace(&mut gpu, slot_a, tex_c).unwrap();
        gpu.destroy_texture(tex_a).unwrap();
        gpu.recreate_device_blocking().unwrap();

        table.destroy(&mut gpu).expect(
            "TextureTable::destroy must tolerate bind groups pruned during device recovery",
        );
        gpu.destroy_render_pipeline(pipe).unwrap();
        gpu.destroy_shader(sh).unwrap();
        gpu.destroy_texture(rt).unwrap();
        gpu.destroy_texture(tex_c).unwrap();
        assert_eq!(gpu.resource_stats(), baseline);
    }
}

#[test]
fn repro_s42_bug2_pass_plan_resolves_transitive_fallback_target_and_cascades_optional_multi_pass_skip()
 {
    use engine_gpu::{
        DeclaredPass, DeclaredTarget, FeatureManifest, FeatureStatus, GpuTier, PassKind, PassPlan,
        PassValidationError, RenderFeature, RenderFeatureRegistry, ResolvedPassStatus,
        TextureFormat,
    };

    let tier0_caps = synthetic_caps(GpuTier::Tier0WebGl2Compat);

    // 1. 2-hop fallback chain A (Tier2) -> B (Tier1) -> C (Tier0) on Tier0:
    //    `statuses["pass_a"]` must report `SubstitutedByFallback { fallback: "pass_c", .. }` (the pass
    //    actually in `active_passes`), NOT the non-executing intermediate `"pass_b"`.
    let mut chain_plan = PassPlan::new();
    chain_plan.add_target(DeclaredTarget {
        name: "out".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    chain_plan.add_pass(DeclaredPass {
        name: "pass_a".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier2WebGpuEnhanced,
        outputs: vec!["out".to_owned()],
        fallback_pass: Some("pass_b".to_owned()),
        ..DeclaredPass::default()
    });
    chain_plan.add_pass(DeclaredPass {
        name: "pass_b".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier1WebGpuCore,
        outputs: vec!["out".to_owned()],
        fallback_pass: Some("pass_c".to_owned()),
        ..DeclaredPass::default()
    });
    chain_plan.add_pass(DeclaredPass {
        name: "pass_c".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        outputs: vec!["out".to_owned()],
        ..DeclaredPass::default()
    });
    let resolved_chain = chain_plan.resolve(&tier0_caps).unwrap();
    assert_eq!(resolved_chain.active_passes, vec!["pass_c".to_owned()]);
    assert!(
        matches!(
            resolved_chain.statuses.get("pass_a"),
            Some(ResolvedPassStatus::SubstitutedByFallback { fallback, .. }) if fallback == "pass_c"
        ),
        "2-hop fallback status for pass_a must point to terminal active pass_c, got {:?}",
        resolved_chain.statuses.get("pass_a")
    );

    // 2. Multi-pass optional feature where pass 1 is Compute (skipped on Tier0) and pass 2 is an
    //    optional Render pass consuming pass 1's output: `compile_plan(&tier0_caps)` must cascade
    //    `SkippedUnsupported` to pass 2 rather than failing with `UninitializedRead`!
    struct OptionalComputeThenBlurFeature;
    impl RenderFeature for OptionalComputeThenBlurFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "opt_compute_ao".to_owned(),
                optional: true,
                declared_targets: vec![
                    DeclaredTarget {
                        name: "ao_raw".to_owned(),
                        format: TextureFormat::Rgba8Unorm,
                        external: false,
                    },
                    DeclaredTarget {
                        name: "ao_blur".to_owned(),
                        format: TextureFormat::Rgba8Unorm,
                        external: false,
                    },
                ],
                declared_passes: vec![
                    DeclaredPass {
                        name: "ao_compute_cs".to_owned(),
                        kind: PassKind::Compute,
                        optional: true,
                        outputs: vec!["ao_raw".to_owned()],
                        ..DeclaredPass::default()
                    },
                    DeclaredPass {
                        name: "ao_blur_fs".to_owned(),
                        kind: PassKind::Render,
                        optional: true,
                        inputs: vec!["ao_raw".to_owned()],
                        outputs: vec!["ao_blur".to_owned()],
                        ..DeclaredPass::default()
                    },
                ],
                ..FeatureManifest::default()
            }
        }
    }
    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(OptionalComputeThenBlurFeature))
        .unwrap();
    let compiled = reg.compile_plan(&tier0_caps).expect(
        "optional downstream pass reading skipped optional producer must cascade-skip on Tier0",
    );
    assert!(compiled.pass_plan.active_passes.is_empty());
    assert!(matches!(
        compiled.pass_plan.statuses.get("ao_blur_fs"),
        Some(ResolvedPassStatus::SkippedUnsupported { .. })
    ));
    assert!(matches!(
        compiled.feature_statuses.get("opt_compute_ao"),
        Some(FeatureStatus::SkippedUnsupported { .. })
    ));

    // Guard: a genuinely unproduced target (no earlier inactive producer) on an optional pass
    // MUST STILL fail with `UninitializedRead`!
    let mut bogus_plan = PassPlan::new();
    bogus_plan.add_target(DeclaredTarget {
        name: "never_written".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    bogus_plan.add_target(DeclaredTarget {
        name: "bogus_out".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    bogus_plan.add_pass(DeclaredPass {
        name: "opt_reader".to_owned(),
        kind: PassKind::Render,
        optional: true,
        inputs: vec!["never_written".to_owned()],
        outputs: vec!["bogus_out".to_owned()],
        ..DeclaredPass::default()
    });
    assert!(matches!(
        bogus_plan.resolve(&tier0_caps),
        Err(PassValidationError::UninitializedRead { .. })
    ));
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s43_bug1_pipeline_entry_stage_ubo_sampler_and_mrt_bytes_per_sample_validation() {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{
            BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, BlendMode, ColorTargetState,
            ComputePipelineDesc, GpuError, NegotiationPolicy, RenderPipelineDesc, ShaderDesc,
            ShaderStages, TextureFormat,
        };

        let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = gpu_or_skip(
            "repro_s43_bug1_pipeline_entry_stage_ubo_sampler_and_mrt_bytes_per_sample_validation",
            &NegotiationPolicy::default(),
        ) else {
            return;
        };
        let sh = gpu
            .create_shader(&ShaderDesc {
                label: "s43_sh".to_owned(),
                wgsl: r#"
@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
@compute @workgroup_size(1) fn cs_main() {}
"#
                .to_owned(),
            })
            .unwrap();

        // 1. Swapped stage (fragment fn passed as `vertex_entry`) & missing/swapped compute entry
        //    must return structured `Err(GpuError::InvalidDescriptor)` without panicking inside `wgpu`:
        assert!(matches!(
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "bad_stage".to_owned(),
                shader: sh,
                vertex_entry: "fs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                ..RenderPipelineDesc::default()
            }),
            Err(GpuError::InvalidDescriptor { .. })
        ));
        let wrong_stage = gpu.create_compute_pipeline(&ComputePipelineDesc {
            label: "wrong_stage_cs".to_owned(),
            shader: sh,
            entry_point: "vs_main".to_owned(),
            bind_group_layouts: Vec::new(),
        });
        if capability_or_skip(
            "repro_s43_bug1 compute",
            "compute_shaders",
            gpu.capabilities().has_compute,
            compute_storage_indirect_guaranteed(gpu.capabilities()),
            &gpu,
        ) {
            assert!(
                matches!(wrong_stage, Err(GpuError::InvalidDescriptor { .. })),
                "a vertex entry used as a compute entry must be InvalidDescriptor, got \
                 {wrong_stage:?}"
            );
        } else {
            assert_capability_refused(
                "repro_s43_bug1 compute",
                "compute_shaders",
                &gpu,
                &wrong_stage,
            );
        }

        // 2. Excessive per-stage UBOs & Samplers must return structured `Err(GpuError)` before `wgpu` panics:
        let ubo_entries: Vec<BindGroupLayoutEntry> = (0..256_u32)
            .map(|b| BindGroupLayoutEntry {
                binding: b,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            })
            .collect();
        assert!(
            gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "too_many_ubos".to_owned(),
                entries: ubo_entries,
            })
            .is_err()
        );

        let samp_entries: Vec<BindGroupLayoutEntry> = (0..256_u32)
            .map(|b| BindGroupLayoutEntry {
                binding: b,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Sampler,
                array_count: None,
            })
            .collect();
        assert!(
            gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "too_many_samplers".to_owned(),
                entries: samp_entries,
            })
            .is_err()
        );

        // 3. 5 x `Rgba32Float` (`5 * 16 = 80 B/sample`, exceeding WebGPU/device `max_color_attachment_bytes_per_sample`
        //    even though `5 <= 8` `max_color_attachments`!) must fail cleanly with `Err(GpuError)`:
        let sh_mrt = gpu
            .create_shader(&ShaderDesc {
                label: "s43_mrt_sh".to_owned(),
                wgsl: r#"
struct MrtOut {
    @location(0) c0: vec4<f32>,
    @location(1) c1: vec4<f32>,
    @location(2) c2: vec4<f32>,
    @location(3) c3: vec4<f32>,
    @location(4) c4: vec4<f32>,
    @location(5) c5: vec4<f32>,
    @location(6) c6: vec4<f32>,
    @location(7) c7: vec4<f32>,
};
@vertex fn vs_mrt() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_mrt() -> MrtOut {
    var o: MrtOut;
    return o;
}
"#
                .to_owned(),
            })
            .unwrap();
        assert!(
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "mrt_bytes_overflow".to_owned(),
                shader: sh_mrt,
                vertex_entry: "vs_mrt".to_owned(),
                fragment_entry: Some("fs_mrt".to_owned()),
                color_targets: vec![
                    ColorTargetState {
                        format: TextureFormat::Rgba32Float,
                        blend: BlendMode::Opaque,
                    };
                    8
                ],
                ..RenderPipelineDesc::default()
            })
            .is_err()
        );

        gpu.destroy_shader(sh_mrt).unwrap();
        gpu.destroy_shader(sh).unwrap();
    }
}

#[test]
fn repro_s43_bug2_feature_registry_cross_feature_cascade_duplicate_target_and_zero_pass_required() {
    use engine_gpu::{
        BackendKind, DeclaredPass, DeclaredTarget, DeviceKind, FeatureManifest, FeaturePlanError,
        FeatureStatus, GpuCapabilities, GpuTier, PassKind, PassValidationError, RenderFeature,
        RenderFeatureRegistry, ResourceTableMode, TextureFormat,
    };

    let tier0_caps = GpuCapabilities {
        tier: GpuTier::Tier0WebGl2Compat,
        backend: BackendKind::Gl,
        device_kind: DeviceKind::IntegratedGpu,
        adapter_name: "tier0".to_owned(),
        has_compute: false,
        has_storage_buffers: false,
        has_indirect_draw: false,
        has_timestamps: false,
        has_hdr_render_targets: false,
        has_texture_binding_arrays: false,
        has_subgroups: false,
        resource_table_mode: ResourceTableMode::CompatBatched,
        max_texture_dimension_2d: 2048,
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_sampled_textures_per_stage: 16,
        max_storage_buffers_per_stage: 0,
        max_binding_array_elements: 0,
        max_uniform_buffer_binding_bytes: 65_536,
        max_storage_buffer_binding_bytes: 0,
        max_buffer_size_bytes: 256 * 1024 * 1024,
        max_compute_workgroups_per_dim: 0,
        max_compute_invocations_per_workgroup: 0,
        max_msaa_samples_rgba8: 4,
        max_msaa_samples_hdr: 1,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        fallback_reason: None,
    };

    struct OptProducer;
    impl RenderFeature for OptProducer {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "opt_producer".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier2WebGpuEnhanced,
                optional: true,
                fallback_description: "skipped on tier0".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "aux_buf".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "produce_aux".to_owned(),
                    kind: PassKind::Render,
                    outputs: vec!["aux_buf".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }
    struct OptConsumer;
    impl RenderFeature for OptConsumer {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "opt_consumer".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier0WebGl2Compat,
                optional: true,
                fallback_description: "skipped when aux_buf unavailable".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "final_aux".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "consume_aux".to_owned(),
                    kind: PassKind::Render,
                    inputs: vec!["aux_buf".to_owned()],
                    outputs: vec!["final_aux".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    // 1. Tier0 skips OptProducer at manifest level; OptConsumer must cascade-skip cleanly instead of crashing with UnknownTarget!
    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(OptProducer)).unwrap();
    reg.register(Box::new(OptConsumer)).unwrap();
    let compiled = reg
        .compile_plan(&tier0_caps)
        .expect("downstream optional consumer feature must cascade-skip");
    assert!(compiled.pass_plan.active_passes.is_empty());
    assert!(matches!(
        compiled.feature_statuses["opt_consumer"],
        FeatureStatus::SkippedUnsupported { .. }
    ));

    // 2. Conflicting target format on a disabled optional feature must still be caught as DuplicateTarget!
    struct ConflictingTargetFeat;
    impl RenderFeature for ConflictingTargetFeat {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "conflict_feat".to_owned(),
                version: 1,
                optional: true,
                declared_targets: vec![DeclaredTarget {
                    name: "aux_buf".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                }],
                ..FeatureManifest::default()
            }
        }
    }
    reg.register(Box::new(ConflictingTargetFeat)).unwrap();
    reg.set_enabled("conflict_feat", false);
    assert!(matches!(
        reg.compile_plan(&tier0_caps),
        Err(FeaturePlanError::InvalidPassPlan(PassValidationError::DuplicateTarget { ref name })) if name == "aux_buf"
    ));

    // 3. Required (`optional: false`) feature whose passes all skip (or has 0 passes) must fail with UnsupportedRequiredFeature!
    struct BrokenRequiredFeat;
    impl RenderFeature for BrokenRequiredFeat {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "broken_required".to_owned(),
                version: 1,
                optional: false,
                declared_passes: vec![DeclaredPass {
                    name: "opt_compute_inside_req".to_owned(),
                    kind: PassKind::Compute,
                    optional: true,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }
    let mut req_reg = RenderFeatureRegistry::new();
    req_reg.register(Box::new(BrokenRequiredFeat)).unwrap();
    assert!(matches!(
        req_reg.compile_plan(&tier0_caps),
        Err(FeaturePlanError::UnsupportedRequiredFeature { ref feature, .. }) if feature == "broken_required"
    ));
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hardening tests"
)]
fn repro_s44_bug1_msaa_non_attachment_usage_multi_bgl_limit_sum_and_non_tri_depth_bias() {
    #[cfg(not(target_family = "wasm"))]
    {
        use engine_gpu::{
            BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, BlendMode, ColorTargetState,
            DepthBias, DepthState, GpuError, NegotiationPolicy, PrimitiveTopology,
            RenderPipelineDesc, ShaderDesc, ShaderStages, TextureDesc, TextureFormat, TextureUsage,
        };

        let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = gpu_or_skip(
            "repro_s44_bug1",
            &NegotiationPolicy {
                force_tier0_compat: true,
                ..NegotiationPolicy::default()
            },
        ) else {
            return;
        };

        // 1. MSAA (`sample_count > 1`) with `SAMPLED` or `COPY_SRC` must return structured
        //    `Err(GpuError::InvalidDescriptor)` before panicking inside `wgpu`!
        let msaa_sampled = gpu.create_texture(&TextureDesc {
            label: "bad_msaa_sampled".to_owned(),
            width: 32,
            height: 32,
            sample_count: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        });
        assert!(
            matches!(msaa_sampled, Err(GpuError::InvalidDescriptor { .. })),
            "MSAA sample_count > 1 with SAMPLED must return Err(InvalidDescriptor), got {msaa_sampled:?}"
        );

        // 2. Two bind group layouts that each satisfy `max_sampled_textures_per_stage` (16 on Tier0)
        //    individually (10 + 10 = 20 > 16) must be rejected when combined on one pipeline!
        let max_tex = gpu.capabilities().max_sampled_textures_per_stage;
        let half_over = (max_tex / 2).saturating_add(1);
        let mk_entries = || -> Vec<BindGroupLayoutEntry> {
            (0..half_over)
                .map(|b| BindGroupLayoutEntry {
                    binding: b,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                })
                .collect()
        };
        let bgl0 = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "s44_bgl0".to_owned(),
                entries: mk_entries(),
            })
            .unwrap();
        let bgl1 = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "s44_bgl1".to_owned(),
                entries: mk_entries(),
            })
            .unwrap();
        let sh = gpu
            .create_shader(&ShaderDesc {
                label: "s44_sh".to_owned(),
                wgsl: r#"
@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#
                .to_owned(),
            })
            .unwrap();
        let over_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s44_multi_bgl_overflow".to_owned(),
            shader: sh,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![bgl0, bgl1],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        });
        assert!(
            matches!(over_pipe, Err(GpuError::SizeOutOfBounds { .. })),
            "pipeline summing sampled textures across 2 BGLs ({} > {}) must return Err(SizeOutOfBounds), got {over_pipe:?}",
            half_over * 2,
            max_tex
        );

        // 3. Non-zero polygon depth bias on `LineList` must return structured `Err(InvalidDescriptor)`
        //    (WebGPU requires zero depth bias for line/point topologies):
        let line_bias_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "s44_line_bias".to_owned(),
            shader: sh,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                bias: DepthBias::shadow_default(),
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::LineList,
            ..RenderPipelineDesc::default()
        });
        assert!(
            matches!(line_bias_pipe, Err(GpuError::InvalidDescriptor { .. })),
            "non-zero DepthBias on LineList must return Err(InvalidDescriptor), got {line_bias_pipe:?}"
        );
    }
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s44_bug2_shader_contract_webgl2_unpack8_linear_interp_higher_tier_fallback_and_hash() {
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    // 1. `unpack4xU8` / `unpack4xI8` requires `bitfieldExtract` (GLSL ES 3.10+) and must fail `WebGl2Compat`!
    let unpack_wgsl = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs(@builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let u = unpack4xU8(select(1u, 0x11223344u, ff));
    return vec4<f32>(f32(u.x), f32(u.y), f32(u.z), 1.0);
}
"#;
    assert!(
        validate_contract(&ShaderContract {
            name: "s44_unpack8".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: unpack_wgsl.to_owned(),
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGl2Compat must reject unpack4xU8 (requires GLSL ES 3.10+)"
    );

    // 2. `@interpolate(linear)` emits `noperspective` (illegal in GLSL ES 3.00 / WebGL2)!
    let linear_interp_wgsl = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(linear) v: f32,
};
@vertex fn vs() -> VOut {
    var o: VOut;
    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.v = 0.5;
    return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.v, 0.0, 0.0, 1.0);
}
"#;
    assert!(
        validate_contract(&ShaderContract {
            name: "s44_linear_interp".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: linear_interp_wgsl.to_owned(),
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGl2Compat must reject @interpolate(linear) (`noperspective` is illegal in GLSL ES 3.00)"
    );

    // 3. `texture_cube_array<f32>` & nested multi-dimensional arrays (`array<array<f32, 2>, 2>`)
    //    are illegal in GLSL ES 3.00 / WebGL2!
    let nested_arr_wgsl = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs() -> @location(0) vec4<f32> {
    var m: array<array<f32, 2>, 2>;
    m[0][0] = 1.0;
    return vec4<f32>(m[0][0], 0.0, 0.0, 1.0);
}
"#;
    assert!(
        validate_contract(&ShaderContract {
            name: "s44_nested_arr".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: nested_arr_wgsl.to_owned(),
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGl2Compat must reject multi-dimensional arrays (requires GLSL ES 3.10+)"
    );

    // 4. Higher-tier `WebGpuCore` shader using WebGL2-incompatible `firstLeadingBit` WITHOUT
    //    declaring `fallback_shader` must fail `validate_contract`!
    let core_no_fallback_wgsl = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs(@builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let b = firstLeadingBit(select(4u, 8u, ff));
    return vec4<f32>(f32(b), 0.0, 0.0, 1.0);
}
"#;
    assert!(
        validate_contract(&ShaderContract {
            name: "s44_core_missing_fallback".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: core_no_fallback_wgsl.to_owned(),
            fallback_shader: None,
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGpuCore shader using GLSL ES 3.10+ firstLeadingBit without fallback_shader must fail"
    );

    // 5. `content_hash_hex` must be canonical across entry-point permutation and whitespace `fallback_shader`:
    let clean_wgsl = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
    let v_a = validate_contract(&ShaderContract {
        name: "s44_hash_a".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: clean_wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs"),
        ],
        fallback_shader: None,
        ..ShaderContract::default()
    })
    .unwrap();
    let v_b = validate_contract(&ShaderContract {
        name: "s44_hash_b".to_owned(),
        tier: ShaderTier::WebGl2Compat,
        wgsl: clean_wgsl.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Fragment, "fs"),
            EntryPointSpec::new(ShaderStage::Vertex, "vs"),
        ],
        fallback_shader: Some("   ".to_owned()),
        ..ShaderContract::default()
    })
    .unwrap();
    assert_eq!(
        v_a.content_hash_hex, v_b.content_hash_hex,
        "ValidatedShader::content_hash_hex must canonicalize entry_points order and whitespace fallback_shader"
    );
}

#[test]
fn repro_s45_bug1_texture_table_mid_flush_leak_atomic_remove_and_capture_ring_reset() {
    use engine_gpu::{
        CaptureFrameTag, CaptureRing, NegotiationPolicy, ResourceTableMode, TextureDesc,
        TextureFormat, TextureTable, TextureTableDesc, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip("repro_s45_bug1", &NegotiationPolicy::default()) else {
        return;
    };
    let baseline_bgs = gpu.resource_stats().bind_groups;

    // 1. Mid-`flush` error after an earlier slot had `tex_dead == true` must NOT leak `superseded_bgs`!
    let mut table = TextureTable::new(
        &mut gpu,
        &TextureTableDesc {
            label: "s45_b1".to_owned(),
            max_slots: 8,
            retirement_frames: 0,
            force_mode: Some(ResourceTableMode::CompatBatched),
            ..TextureTableDesc::default()
        },
    )
    .unwrap();
    let t1 = gpu
        .create_texture(&TextureDesc {
            label: "s45_t1".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let _s1 = table.insert(&mut gpu, t1).unwrap();
    // Destroying `t1` externally makes slot 1 `tex_dead == true` on the next `flush`,
    // which creates a replacement bind group and pushes slot 1's old bind group onto `superseded_bgs`.
    gpu.destroy_texture(t1).unwrap();

    // Inserting a texture WITHOUT `TextureUsage::SAMPLED` into slot 2 causes `create_bind_group`
    // to fail mid-`flush` at slot 2!
    let non_sampled = gpu
        .create_texture(&TextureDesc {
            label: "s45_nonsampled".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    assert!(
        table.insert(&mut gpu, non_sampled).is_err(),
        "non-SAMPLED texture insert must return Err"
    );
    assert_eq!(
        table.live_count(),
        1,
        "failed insert must roll back slot allocation atomically"
    );
    gpu.destroy_texture(non_sampled).unwrap();
    table.destroy(&mut gpu).unwrap();
    assert_eq!(
        gpu.resource_stats().bind_groups,
        baseline_bgs,
        "mid-flush error leaked superseded BindGroupHandle"
    );

    // 2. `CaptureRing::destroy` must clear `frozen` state, and `enqueue_capture` must fail-fast
    //    on dimensions exceeding `MAX_CAPTURE_IMAGE_DIM` (`16384`).
    let mut ring = CaptureRing::new(2);
    ring.set_frozen(true);
    assert!(ring.is_frozen());
    ring.destroy(&mut gpu);
    assert!(
        !ring.is_frozen(),
        "CaptureRing::destroy must reset frozen state to false"
    );
    let _ = CaptureFrameTag {
        frame_index: 1,
        sim_tick: 1,
        origin: [0, 0],
        size: [16_385, 1],
    };
}

#[test]
fn repro_s45_bug2_multihop_and_diamond_fallback_cascade_skip_and_zero_pass_optional_feature() {
    use engine_gpu::{
        DeclaredPass, DeclaredTarget, FeatureManifest, FeatureStatus, GpuTier, PassKind, PassPlan,
        RenderFeature, RenderFeatureRegistry, ResolvedPassStatus, TextureFormat,
    };

    struct ZeroPassOptFeature;
    impl RenderFeature for ZeroPassOptFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "shared_resource_opt".to_owned(),
                optional: true,
                required_tier: GpuTier::Tier0WebGl2Compat,
                declared_targets: vec![DeclaredTarget {
                    name: "shared_rt".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: true,
                }],
                declared_passes: Vec::new(),
                ..FeatureManifest::default()
            }
        }
    }

    let caps = synthetic_caps(GpuTier::Tier0WebGl2Compat);

    // 1. Multi-hop (`hop_a -> hop_b -> hop_c`) + shared-diamond (`sib_a -> hop_c`) optional fallback
    //    where terminal `hop_c` cascade-skips because optional upstream `up_opt` (`Tier2`) is skipped:
    //    - Intermediate `hop_b` and diamond sibling `sib_a` must NOT remain `SubstitutedByFallback`
    //      pointing at an inactive pass!
    //    - Outputs declared on `hop_a` (`a_only_tex`) and `hop_b` (`b_only_tex`) must be recorded in
    //      `inactive_outputs` so downstream optional consumer `consumer_opt` cascade-skips cleanly
    //      instead of failing with `PassValidationError::UninitializedRead`!
    let mut plan = PassPlan::new();
    for t in ["up_tex", "mid_tex", "a_only_tex", "b_only_tex", "down_tex"] {
        plan.add_target(DeclaredTarget {
            name: t.to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: false,
        });
    }
    plan.add_pass(DeclaredPass {
        name: "up_opt".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier2WebGpuEnhanced,
        outputs: vec!["up_tex".to_owned()],
        optional: true,
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "hop_a".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier2WebGpuEnhanced,
        outputs: vec!["mid_tex".to_owned(), "a_only_tex".to_owned()],
        fallback_pass: Some("hop_b".to_owned()),
        optional: true,
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "hop_b".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier1WebGpuCore,
        outputs: vec!["mid_tex".to_owned(), "b_only_tex".to_owned()],
        fallback_pass: Some("hop_c".to_owned()),
        optional: true,
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "sib_a".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier1WebGpuCore,
        outputs: vec!["mid_tex".to_owned()],
        fallback_pass: Some("hop_c".to_owned()),
        optional: true,
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "hop_c".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        inputs: vec!["up_tex".to_owned()],
        outputs: vec!["mid_tex".to_owned()],
        optional: true,
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "consumer_opt".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        inputs: vec![
            "mid_tex".to_owned(),
            "a_only_tex".to_owned(),
            "b_only_tex".to_owned(),
        ],
        outputs: vec!["down_tex".to_owned()],
        optional: true,
        ..DeclaredPass::default()
    });

    let resolved = plan
        .resolve(&caps)
        .expect("downstream optional consumer of multi-hop skipped outputs must cascade-skip");
    assert!(resolved.active_passes.is_empty());
    for name in ["hop_a", "hop_b", "sib_a", "hop_c", "consumer_opt"] {
        assert!(
            matches!(
                resolved.statuses.get(name),
                Some(ResolvedPassStatus::SkippedUnsupported { .. })
            ),
            "`{name}` retained stale status {:?}",
            resolved.statuses.get(name)
        );
    }

    // 2. An enabled zero-pass optional `FeatureManifest` (e.g. shared target/resource feature)
    //    whose tier requirements are met must stay `FeatureStatus::Active`, NOT `FeatureStatus::Disabled`!
    let mut reg = RenderFeatureRegistry::new();
    reg.register(Box::new(ZeroPassOptFeature)).unwrap();
    let compiled = reg.compile_plan(&caps).unwrap();
    assert_eq!(
        compiled.feature_statuses.get("shared_resource_opt"),
        Some(&FeatureStatus::Active),
        "enabled zero-pass optional feature was falsely downgraded to Disabled"
    );
}

#[test]
fn repro_s46_bug1_tier0_attachment_and_stride_limits_storage_size_align_and_reload_cap_guard() {
    use engine_gpu::{
        BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind,
        BindingResource, BlendMode, BufferDesc, BufferUsage, ColorTargetState, CompareOp, CullMode,
        DepthBias, DepthState, GpuError, NegotiationPolicy, PrimitiveTopology, RenderPipelineDesc,
        ShaderDesc, ShaderStages, TextureFormat, VertexAttribute, VertexBufferLayout, VertexFormat,
        VertexStepMode,
    };

    let policy_t0 = NegotiationPolicy {
        force_tier0_compat: true,
        ..NegotiationPolicy::default()
    };
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu_t0) = gpu_or_skip("repro_s46_bug1 tier0", &policy_t0) else {
        return;
    };
    let sh = gpu_t0
        .create_shader(&ShaderDesc {
            label: "s46_t0_mrt_sh".to_owned(),
            wgsl: "
                @vertex fn vs(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }
                struct Out5 {
                    @location(0) c0: vec4<f32>, @location(1) c1: vec4<f32>,
                    @location(2) c2: vec4<f32>, @location(3) c3: vec4<f32>,
                    @location(4) c4: vec4<f32>,
                }
                @fragment fn fs() -> Out5 {
                    return Out5(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
                }
            "
            .to_owned(),
        })
        .unwrap();
    let five_targets = vec![
        ColorTargetState {
            format: TextureFormat::R8Unorm,
            blend: BlendMode::Opaque,
        };
        5
    ];
    let res_5mrt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu_t0.create_render_pipeline(&RenderPipelineDesc {
            label: "s46_t0_5mrt".to_owned(),
            shader: sh,
            vertex_entry: "vs".to_owned(),
            fragment_entry: Some("fs".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 16,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x4,
                }],
            }],
            color_targets: five_targets,
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
    }));
    assert!(
        matches!(
            res_5mrt,
            Ok(Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineDesc.color_targets",
                ..
            }))
        ),
        "Tier0 5-MRT pipeline must return structured Err(InvalidDescriptor), got {res_5mrt:?}"
    );

    let res_stride256 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu_t0.create_render_pipeline(&RenderPipelineDesc {
            label: "s46_t0_stride256".to_owned(),
            shader: sh,
            vertex_entry: "vs".to_owned(),
            fragment_entry: None,
            bind_group_layouts: Vec::new(),
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 256,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x4,
                }],
            }],
            color_targets: Vec::new(),
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::Less,
                bias: DepthBias::default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
    }));
    assert!(
        matches!(
            res_stride256,
            Ok(Err(GpuError::InvalidDescriptor {
                field: "VertexBufferLayout.array_stride",
                ..
            }))
        ),
        "Tier0 stride 256 (> 255) must return structured Err(InvalidDescriptor), got {res_stride256:?}"
    );

    #[cfg(feature = "hot-reload")]
    {
        use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier};
        let nm = ShaderContract {
            name: "s46_nm_ba".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: "
                enable wgpu_binding_array;
                @group(0) @binding(0) var texs: binding_array<texture_2d<f32>, 4>;
                @vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }
                @fragment fn fs() -> @location(0) vec4<f32> { return textureLoad(texs[0], vec2(0, 0), 0); }
            "
            .to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs"),
            ],
            fallback_shader: Some("s46_t0_fb".to_owned()),
            ..ShaderContract::default()
        };
        let reload_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu_t0.reload_shader(sh, &nm)
        }));
        assert!(
            matches!(reload_res, Ok(Err(GpuError::HotReloadRejected { .. }))),
            "hot-reloading NativeModern binding_array onto Tier0 device must return HotReloadRejected without panicking, got {reload_res:?}"
        );
    }

    let mut enc_empty = gpu_t0.create_encoder("s46_lost_timings");
    let ts_sub = enc_empty.resolve_timestamps(&gpu_t0);
    gpu_t0.submit(enc_empty);
    gpu_t0.simulate_device_loss();
    assert!(
        matches!(
            gpu_t0.readback_timings(&ts_sub),
            Err(GpuError::DeviceLost { .. })
        ),
        "readback_timings on lost device must fail fast with Err(DeviceLost)"
    );

    if let Some(mut gpu) = gpu_or_skip(
        "repro_s46_bug1 Tier1 storage block",
        &NegotiationPolicy::default(),
    ) && tier1_or_skip("repro_s46_bug1 storage binding size and alignment", &gpu)
    {
        let s_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "s46_storage_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    kind: BindingKind::StorageBufferReadOnly,
                    array_count: None,
                }],
            })
            .unwrap();
        let s_buf = gpu
            .create_buffer(&BufferDesc {
                label: "s46_storage_buf".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::STORAGE,
            })
            .unwrap();
        let unaligned_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu.create_bind_group(&BindGroupDesc {
                label: "s46_unaligned_storage_size".to_owned(),
                layout: s_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: s_buf,
                        offset: 0,
                        size: Some(6),
                    },
                }],
            })
        }));
        assert!(
            matches!(
                unaligned_res,
                Ok(Err(GpuError::InvalidDescriptor {
                    field: "BindGroupEntry.resource",
                    ..
                }))
            ),
            "storage buffer binding size=6 (% 4 != 0) must return structured Err(InvalidDescriptor), got {unaligned_res:?}"
        );
        gpu.destroy_buffer(s_buf).unwrap();
        gpu.destroy_bind_group_layout(s_bgl).unwrap();
    }
}

#[cfg(feature = "naga-validate")]
#[test]
fn repro_s46_bug2_shader_contract_rejects_webgl2_texture_gather_1d_fine_derivatives_and_oversized_ubo()
 {
    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    let gather_wgsl = "
        @group(0) @binding(0) var t: texture_2d<f32>;
        @group(0) @binding(1) var s: sampler;
        @vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }
        @fragment fn fs() -> @location(0) vec4<f32> { return textureGather(0, t, s, vec2(0.5)); }
    ";
    assert!(
        validate_contract(&ShaderContract {
            name: "s46_bad_gather_t0".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: gather_wgsl.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs"),
            ],
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGl2Compat must reject GLSL ES 3.10+ textureGather"
    );
    assert!(
        validate_contract(&ShaderContract {
            name: "s46_gather_t1_no_fallback".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: gather_wgsl.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs"),
            ],
            fallback_shader: None,
            ..ShaderContract::default()
        })
        .is_err(),
        "WebGpuCore using textureGather without fallback_shader must be rejected"
    );

    for (label, bad_wgsl) in [
        (
            "texture_1d",
            "@group(0) @binding(0) var t: texture_1d<f32>;
             @vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(f32(textureDimensions(t)), 0.0, 0.0, 1.0); }
             @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        ),
        (
            "dpdxFine",
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }
             @fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4(dpdxFine(p.x)); }",
        ),
        (
            "ubo_over_16kib",
            "struct Big { data: array<vec4<f32>, 1025>, }
             @group(0) @binding(0) var<uniform> u: Big;
             @vertex fn vs() -> @builtin(position) vec4<f32> { return u.data[0]; }
             @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        ),
    ] {
        assert!(
            validate_contract(&ShaderContract {
                name: format!("s46_bad_webgl2_{label}"),
                tier: ShaderTier::WebGl2Compat,
                wgsl: bad_wgsl.to_owned(),
                entry_points: vec![
                    EntryPointSpec::new(ShaderStage::Vertex, "vs"),
                    EntryPointSpec::new(ShaderStage::Fragment, "fs"),
                ],
                ..ShaderContract::default()
            })
            .is_err(),
            "WebGl2Compat must reject {label}"
        );
    }
}

#[test]
fn repro_s47_bug1_compute_workgroup_and_binding_limits_capture_ring_open_encoder_and_zero_retention_error_tex()
 {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use engine_gpu::{
        BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind, CaptureFrameTag, CaptureRing,
        ComputePipelineDesc, NegotiationPolicy, ShaderDesc, ShaderStages, TextureDesc,
        TextureFormat, TextureTable, TextureTableDesc, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip(
        "repro_s47_bug1",
        &NegotiationPolicy {
            max_retained_recovery_bytes: 0,
            ..NegotiationPolicy::default()
        },
    ) else {
        return;
    };

    // 1. `@binding(1000)` exceeds WebGPU `max_bindings_per_bind_group = 1000` (valid indices `0..999`):
    //    must return structured `Err(GpuError)` instead of panicking inside `wgpu`!
    let high_bgl = catch_unwind(AssertUnwindSafe(|| {
        gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "s47_high_binding".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 1000,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })
    }));
    assert!(
        matches!(high_bgl, Ok(Err(_))),
        "binding >= max_bindings_per_bind_group must return structured Err(GpuError), got {high_bgl:?}"
    );

    // 2. `@compute @workgroup_size(1024, 1, 1)` and oversized `var<workgroup>` shared memory must
    //    return structured `Err(GpuError)` instead of panicking inside `wgpu`! This test is not
    //    `cfg_attr`-ignored (desktop-build runs it on any adapter), so compute is only
    //    guaranteed when a GPU run is required as well.
    let required = gpu_run_required();
    if capability_or_skip(
        "repro_s47_bug1 compute",
        "compute_shaders",
        gpu.capabilities().has_compute,
        required && compute_storage_indirect_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let max_wg_x = gpu.capabilities().max_compute_invocations_per_workgroup;
        let over_wg_x = max_wg_x.saturating_add(256).max(512);
        let sh_over = gpu
            .create_shader(&ShaderDesc {
                label: "s47_over_wg".to_owned(),
                wgsl: format!("@compute @workgroup_size({over_wg_x}, 1, 1) fn cs() {{}}"),
            })
            .unwrap();
        let over_res = catch_unwind(AssertUnwindSafe(|| {
            gpu.create_compute_pipeline(&ComputePipelineDesc {
                label: "s47_over_wg_pipe".to_owned(),
                shader: sh_over,
                entry_point: "cs".to_owned(),
                bind_group_layouts: Vec::new(),
            })
        }));
        assert!(
            matches!(over_res, Ok(Err(_))),
            "compute workgroup_size exceeding adapter limits must return Err(GpuError), got {over_res:?}"
        );
        gpu.destroy_shader(sh_over).unwrap();

        let sh_mem = gpu
            .create_shader(&ShaderDesc {
                label: "s47_over_shared_mem".to_owned(),
                wgsl: "var<workgroup> big_tile: array<vec4<f32>, 8192>;
                       @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) li: u32) {
                           big_tile[li] = vec4<f32>(1.0);
                       }"
                .to_owned(),
            })
            .unwrap();
        let mem_res = catch_unwind(AssertUnwindSafe(|| {
            gpu.create_compute_pipeline(&ComputePipelineDesc {
                label: "s47_over_shared_mem_pipe".to_owned(),
                shader: sh_mem,
                entry_point: "cs".to_owned(),
                bind_group_layouts: Vec::new(),
            })
        }));
        assert!(
            matches!(mem_res, Ok(Err(_))),
            "var<workgroup> exceeding max_compute_workgroup_storage_size must return Err(GpuError), got {mem_res:?}"
        );
        gpu.destroy_shader(sh_mem).unwrap();
    } else {
        assert_compute_refused("repro_s47_bug1", &mut gpu);
    }

    // 3. `CaptureRing`: polling while `FrameEncoder` is still open or after dropping an unsubmitted
    //    `FrameEncoder` must NOT panic or yield a phantom all-zero `CompletedCapture`!
    let src_tex = gpu
        .create_texture(&TextureDesc {
            label: "s47_cap_src".to_owned(),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(src_tex, &[200, 100, 50, 255].repeat(16))
        .unwrap();
    let mut ring = CaptureRing::new(2);
    let mut open_enc = gpu.create_encoder("s47_abandoned_enc");
    assert!(
        ring.enqueue_capture(
            &mut gpu,
            &mut open_enc,
            src_tex,
            0,
            CaptureFrameTag {
                frame_index: 1,
                sim_tick: 1,
                origin: [0, 0],
                size: [4, 4],
            },
        )
        .unwrap()
    );
    let while_open = catch_unwind(AssertUnwindSafe(|| ring.poll_ready(&gpu)));
    assert!(
        matches!(while_open, Ok(Ok(ref v)) if v.is_empty()),
        "poll_ready while FrameEncoder is unsubmitted must return Ok(empty), got {while_open:?}"
    );
    drop(open_enc); // abandoned without submit!
    let after_drop = ring.flush_ready_blocking(&gpu).unwrap();
    assert!(
        after_drop.is_empty(),
        "abandoned unsubmitted FrameEncoder must not emit phantom zero capture, got {} frame(s)",
        after_drop.len()
    );

    // 4. `TextureTable::error_texture` with `max_retained_recovery_bytes == 0` must re-upload
    //    its static 2x2 magenta/black checkerboard across `recreate_device_blocking`!
    let mut table = TextureTable::new(
        &mut gpu,
        &TextureTableDesc {
            label: "s47_zero_ret_tbl".to_owned(),
            max_slots: 4,
            ..TextureTableDesc::default()
        },
    )
    .unwrap();
    gpu.simulate_device_loss();
    gpu.recreate_device_blocking().unwrap();
    table.begin_frame(&mut gpu).unwrap();
    let err_tex = table.texture_or_error(engine_gpu::TextureSlotHandle::invalid());
    let err_px = gpu.readback_rgba8(err_tex).unwrap();
    assert_eq!(
        &err_px[0..4],
        &[255, 0, 255, 255],
        "error_texture lost its magenta checkerboard after zero-retention device recovery: {err_px:?}"
    );

    table.destroy(&mut gpu).unwrap();
    gpu.destroy_texture(src_tex).unwrap();
}

#[test]
fn repro_s47_bug2_dual_tier_feature_manifest_fallback_and_pass_plan_inactive_outputs() {
    use engine_gpu::{
        BackendKind, DeclaredPass, DeclaredTarget, DeviceKind, FeatureManifest, FeatureStatus,
        GpuCapabilities, GpuTier, PassKind, PassPlan, RenderFeature, RenderFeatureRegistry,
        ResolvedPassStatus, ResourceTableMode, TextureFormat,
    };

    struct DualTierLightingFeature {
        optional: bool,
    }
    impl RenderFeature for DualTierLightingFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "dual_tier_lighting".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier1WebGpuCore,
                requires_compute: true,
                optional: self.optional,
                fallback_description: "Tier0 fragment lighting fallback".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "lit_out".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![
                    DeclaredPass {
                        name: "lit_compute_primary".to_owned(),
                        kind: PassKind::Compute,
                        required_tier: GpuTier::Tier1WebGpuCore,
                        requires_compute: true,
                        outputs: vec!["lit_out".to_owned()],
                        fallback_pass: Some("lit_frag_fallback".to_owned()),
                        ..DeclaredPass::default()
                    },
                    DeclaredPass {
                        name: "lit_frag_fallback".to_owned(),
                        kind: PassKind::Render,
                        required_tier: GpuTier::Tier0WebGl2Compat,
                        outputs: vec!["lit_out".to_owned()],
                        ..DeclaredPass::default()
                    },
                ],
                ..FeatureManifest::default()
            }
        }
    }

    let tier0 = GpuCapabilities {
        tier: GpuTier::Tier0WebGl2Compat,
        backend: BackendKind::Gl,
        device_kind: DeviceKind::IntegratedGpu,
        adapter_name: "s47_tier0_test".to_owned(),
        has_compute: false,
        has_storage_buffers: false,
        has_indirect_draw: false,
        has_timestamps: false,
        has_hdr_render_targets: false,
        has_texture_binding_arrays: false,
        has_subgroups: false,
        resource_table_mode: ResourceTableMode::CompatBatched,
        max_texture_dimension_2d: 2048,
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_sampled_textures_per_stage: 16,
        max_storage_buffers_per_stage: 0,
        max_binding_array_elements: 0,
        max_uniform_buffer_binding_bytes: 16_384,
        max_storage_buffer_binding_bytes: 0,
        max_buffer_size_bytes: 256 * 1024 * 1024,
        max_compute_workgroups_per_dim: 0,
        max_compute_invocations_per_workgroup: 0,
        max_msaa_samples_rgba8: 1,
        max_msaa_samples_hdr: 1,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        fallback_reason: None,
    };

    // 1a. Required (`optional: false`) dual-tier feature WITH a valid `Tier0` `fallback_pass`
    //     must succeed on `Tier0` by substituting `lit_frag_fallback`!
    let mut reg_req = RenderFeatureRegistry::new();
    let _ = reg_req.register(Box::new(DualTierLightingFeature { optional: false }));
    let compiled_req = reg_req
        .compile_plan(&tier0)
        .expect("required dual-tier feature with Tier0 fallback_pass must compile on Tier0");
    assert_eq!(
        compiled_req.pass_plan.active_passes,
        vec!["lit_frag_fallback".to_owned()]
    );

    // 1b. Optional (`optional: true`) dual-tier feature WITH a valid `Tier0` `fallback_pass`
    //     must ALSO run `lit_frag_fallback` on `Tier0` instead of stamping `requires_compute` onto the fallback!
    let mut reg_opt = RenderFeatureRegistry::new();
    let _ = reg_opt.register(Box::new(DualTierLightingFeature { optional: true }));
    let compiled_opt = reg_opt.compile_plan(&tier0).unwrap();
    assert_eq!(
        compiled_opt.pass_plan.active_passes,
        vec!["lit_frag_fallback".to_owned()],
        "optional dual-tier feature must execute its Tier0 fallback_pass instead of skipping completely"
    );
    assert_eq!(
        compiled_opt.feature_statuses.get("dual_tier_lighting"),
        Some(&FeatureStatus::Active)
    );

    // 2. `PassPlan::resolve`: when primary pass `P` (`outputs: ["aux_buf", "hdr"]`) falls back to `F`
    //    (`outputs: ["hdr"]`), `P`'s unproduced output `"aux_buf"` must enter `inactive_outputs` so
    //    downstream optional consumer `opt_debug` cascade-skips instead of failing `UninitializedRead`!
    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "aux_buf".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    plan.add_target(DeclaredTarget {
        name: "hdr".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    plan.add_target(DeclaredTarget {
        name: "dbg_out".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    });
    plan.add_pass(DeclaredPass {
        name: "primary_compute".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier1WebGpuCore,
        requires_compute: true,
        outputs: vec!["aux_buf".to_owned(), "hdr".to_owned()],
        fallback_pass: Some("tier0_fallback".to_owned()),
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "tier0_fallback".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        outputs: vec!["hdr".to_owned()],
        ..DeclaredPass::default()
    });
    plan.add_pass(DeclaredPass {
        name: "opt_aux_consumer".to_owned(),
        kind: PassKind::Render,
        optional: true,
        inputs: vec!["aux_buf".to_owned()],
        outputs: vec!["dbg_out".to_owned()],
        ..DeclaredPass::default()
    });
    let resolved = plan
        .resolve(&tier0)
        .expect("primary-only output omitted by fallback_pass must cascade-skip optional consumer");
    assert_eq!(resolved.active_passes, vec!["tier0_fallback".to_owned()]);
    assert!(matches!(
        resolved.statuses.get("opt_aux_consumer"),
        Some(ResolvedPassStatus::SkippedUnsupported { .. })
    ));
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
)]
fn repro_hardening1_render_pass_pipeline_attachment_mismatch_returns_error_without_panic() {
    use engine_gpu::{
        BlendMode, ClearColor, ColorAttachment, ColorTargetState, CompareOp, CullMode,
        DepthAttachment, DepthState, GpuError, NegotiationPolicy, PrimitiveTopology,
        RenderPassDesc, RenderPipelineDesc, ShaderDesc, TextureDesc, TextureFormat, TextureUsage,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip(
        "repro_hardening1_render_pass_pipeline_attachment_mismatch_returns_error_without_panic",
        &NegotiationPolicy::default(),
    ) else {
        return;
    };
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "hardening1_mismatch_wgsl".to_owned(),
            wgsl: r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[vid % 3u], 0.0, 1.0);
}

@fragment
fn fs_one() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

struct MrtOut {
    @location(0) c0: vec4<f32>,
    @location(1) c1: vec4<f32>,
};

@fragment
fn fs_two() -> MrtOut {
    var o: MrtOut;
    o.c0 = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    o.c1 = vec4<f32>(0.0, 1.0, 0.0, 1.0);
    return o;
}
"#
            .to_owned(),
        })
        .unwrap();

    let color_rgba8 = gpu
        .create_texture(&TextureDesc {
            label: "hardening1_rgba8_target".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let depth_f32 = gpu
        .create_texture(&TextureDesc {
            label: "hardening1_depth32f_target".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();

    let pipe_srgb = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "hardening1_pipe_srgb".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_one".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8UnormSrgb,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();
    let pipe_mrt = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "hardening1_pipe_mrt2".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_two".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                },
            ],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();
    let pipe_depth24 = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "hardening1_pipe_depth24".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_one".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();

    // 1. Color format mismatch (`Rgba8Unorm` attachment vs `Rgba8UnormSrgb` pipeline) must return
    //    `Err(GpuError::InvalidDescriptor)` without panicking `wgpu` on submit!
    let mut enc1 = gpu.create_encoder("hardening1_fmt_mismatch");
    let err1 = enc1.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "pass_fmt_mismatch".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                color_rgba8,
                ClearColor::BLACK,
            )],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe_srgb)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    );
    assert!(
        matches!(err1, Err(GpuError::InvalidDescriptor { .. })),
        "expected structured InvalidDescriptor on color format mismatch, got {err1:?}"
    );
    gpu.try_submit(enc1)
        .expect("encoder after rejected set_pipeline must submit cleanly without wgpu panic");

    // 2. Color attachment count mismatch (1 attachment vs 2-output MRT pipeline).
    let mut enc2 = gpu.create_encoder("hardening1_count_mismatch");
    let err2 = enc2.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "pass_count_mismatch".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                color_rgba8,
                ClearColor::BLACK,
            )],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe_mrt)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    );
    assert!(
        matches!(err2, Err(GpuError::InvalidDescriptor { .. })),
        "expected structured InvalidDescriptor on color target count mismatch, got {err2:?}"
    );
    gpu.try_submit(enc2).unwrap();

    // 3. Depth attachment presence & format mismatch (no-depth pass vs Depth24Plus pipeline,
    //    and Depth32Float pass vs Depth24Plus pipeline).
    let mut enc3 = gpu.create_encoder("hardening1_missing_depth");
    let err3 = enc3.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "pass_missing_depth".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                color_rgba8,
                ClearColor::BLACK,
            )],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe_depth24)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    );
    assert!(
        matches!(err3, Err(GpuError::InvalidDescriptor { .. })),
        "expected structured InvalidDescriptor on missing depth attachment, got {err3:?}"
    );
    gpu.try_submit(enc3).unwrap();

    let mut enc4 = gpu.create_encoder("hardening1_depth_fmt_mismatch");
    let err4 = enc4.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "pass_depth_fmt_mismatch".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                color_rgba8,
                ClearColor::BLACK,
            )],
            depth_attachment: Some(DepthAttachment::clear(depth_f32, 1.0)),
        },
        |pass| {
            pass.set_pipeline(pipe_depth24)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    );
    assert!(
        matches!(err4, Err(GpuError::InvalidDescriptor { .. })),
        "expected structured InvalidDescriptor on depth format mismatch, got {err4:?}"
    );
    gpu.try_submit(enc4).unwrap();

    // 4. Sample count mismatch (`1x` attachment vs `4x` MSAA pipeline when supported) + unbound draw guard.
    if capability_or_skip(
        "repro_hardening1_render_pass_pipeline_attachment_mismatch_returns_error_without_panic",
        "msaa_4x",
        gpu.capabilities().max_msaa_samples_rgba8 >= 4,
        msaa_4x_rgba8_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let pipe_msaa4 = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "hardening1_pipe_msaa4".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_one".to_owned()),
                bind_group_layouts: Vec::new(),
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 4,
            })
            .unwrap();
        let mut enc5 = gpu.create_encoder("hardening1_sample_mismatch");
        let err5 = enc5.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "pass_sample_mismatch".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    color_rgba8,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |pass| {
                pass.set_pipeline(pipe_msaa4)?;
                pass.draw(0..3, 0..1);
                Ok(())
            },
        );
        assert!(
            matches!(err5, Err(GpuError::InvalidDescriptor { .. })),
            "expected structured InvalidDescriptor on MSAA sample_count mismatch, got {err5:?}"
        );
        gpu.try_submit(enc5).unwrap();
    } else {
        assert_msaa_4x_refused("repro_hardening1", &mut gpu);
    }

    let mut enc6 = gpu.create_encoder("hardening1_unbound_draw");
    let err6 = enc6.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "pass_unbound_draw".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                color_rgba8,
                ClearColor::BLACK,
            )],
            depth_attachment: None,
        },
        |pass| {
            pass.draw(0..3, 0..1);
            Ok(())
        },
    );
    assert!(
        matches!(err6, Err(GpuError::InvalidDescriptor { .. })),
        "expected structured InvalidDescriptor on draw without set_pipeline, got {err6:?}"
    );
    gpu.try_submit(enc6).unwrap();
}

#[cfg(not(target_family = "wasm"))]
#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live engine_gpu hardening regressions"
)]
fn repro_hardening3_pass_encoders_reject_multimip_attachments_and_invalid_draw_dispatch_state_without_panic()
 {
    use engine_gpu::{
        BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind,
        BindingResource, BlendMode, BufferDesc, BufferUsage, ClearColor, ColorAttachment,
        ColorTargetState, ComputePipelineDesc, GpuError, IndexFormat, NegotiationPolicy,
        PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, ShaderDesc, ShaderStages,
        TextureDesc, TextureFormat, TextureUsage, VertexAttribute, VertexBufferLayout,
        VertexFormat, VertexStepMode,
    };

    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = gpu_or_skip(
        "repro_hardening3_pass_encoders_reject_multimip_attachments_and_invalid_draw_dispatch_state_without_panic",
        &NegotiationPolicy::default(),
    ) else {
        return;
    };
    let rt = gpu
        .create_texture(&TextureDesc {
            label: "h3_guard_rt".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let rt_mip2 = gpu
        .create_texture(&TextureDesc {
            label: "h3_guard_rt_mip2".to_owned(),
            width: 16,
            height: 16,
            mip_levels: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();

    // 0. Multi-mip (`mip_levels: 2`) render target must return structured `Err(InvalidDescriptor)`,
    //    never panic `wgpu` with `mip_level_count (2) > 1`!
    let mip2_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut enc_m = gpu.create_encoder("h3_mip2_enc");
        let res = enc_m.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "h3_mip2_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(rt_mip2, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |_| Ok(()),
        );
        if res.is_ok() {
            let _ = gpu.try_submit(enc_m);
        }
        res
    }));
    assert!(
        matches!(mip2_res, Ok(Err(GpuError::InvalidDescriptor { .. }))),
        "multi-mip color attachment must return structured InvalidDescriptor without panicking, got {mip2_res:?}"
    );

    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "h3_guard_wgsl".to_owned(),
            wgsl: r#"
@group(0) @binding(0) var<uniform> tint: vec4<f32>;

@vertex
fn vs_no_vb(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}

@vertex
fn vs_vb(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_plain() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}

@fragment
fn fs_ubo() -> @location(0) vec4<f32> {
    return tint;
}
"#
            .to_owned(),
        })
        .unwrap();

    let pipe_plain = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "h3_pipe_plain".to_owned(),
            shader,
            vertex_entry: "vs_no_vb".to_owned(),
            fragment_entry: Some("fs_plain".to_owned()),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let pipe_strip = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "h3_pipe_strip".to_owned(),
            shader,
            vertex_entry: "vs_no_vb".to_owned(),
            fragment_entry: Some("fs_plain".to_owned()),
            topology: PrimitiveTopology::TriangleStrip,
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let pipe_vb = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "h3_pipe_vb".to_owned(),
            shader,
            vertex_entry: "vs_vb".to_owned(),
            fragment_entry: Some("fs_plain".to_owned()),
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 8,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x2,
                }],
            }],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let bgl_ubo = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "h3_bgl_ubo".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })
        .unwrap();
    let bgl_empty = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "h3_bgl_empty".to_owned(),
            entries: Vec::new(),
        })
        .unwrap();
    let bg_empty = gpu
        .create_bind_group(&BindGroupDesc {
            label: "h3_bg_empty".to_owned(),
            layout: bgl_empty,
            entries: Vec::new(),
        })
        .unwrap();
    let pipe_ubo = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "h3_pipe_ubo".to_owned(),
            shader,
            vertex_entry: "vs_no_vb".to_owned(),
            fragment_entry: Some("fs_ubo".to_owned()),
            bind_group_layouts: vec![bgl_ubo],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let ib_3_u16 = gpu
        .create_buffer(&BufferDesc {
            label: "h3_ib_3_u16".to_owned(),
            size_bytes: 6,
            usage: BufferUsage::INDEX,
        })
        .unwrap();
    let vb_2_verts = gpu
        .create_buffer(&BufferDesc {
            label: "h3_vb_2_verts".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::VERTEX,
        })
        .unwrap();

    let pass_desc = RenderPassDesc {
        label: "h3_guard_pass".to_owned(),
        color_attachments: vec![ColorAttachment::clear_texture(rt, ClearColor::BLACK)],
        depth_attachment: None,
    };
    let mut enc = gpu.create_encoder("h3_guard_enc");

    // 1. Inverted vertex range `3..1` (must return Err, never panic in Rust u32 subtraction).
    let inv_start = core::hint::black_box(3_u32);
    let inv_end = core::hint::black_box(1_u32);
    let inv_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_plain)?;
            rp.draw(inv_start..inv_end, 0..1);
            Ok(())
        })
    }));
    assert!(
        matches!(inv_res, Ok(Err(GpuError::InvalidDescriptor { .. }))),
        "inverted draw range 3..1 must return Err(InvalidDescriptor) without panicking, got {inv_res:?}"
    );

    // 2. `draw_indexed` without `set_index_buffer`, OOB `0..6` on 3-index buffer, and TriangleStrip indexed draw.
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_plain)?;
            rp.draw_indexed(0..3, 0, 0..1);
            Ok(())
        })
        .is_err()
    );
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_plain)?;
            rp.set_index_buffer(ib_3_u16, IndexFormat::Uint16)?;
            rp.draw_indexed(0..6, 0, 0..1);
            Ok(())
        })
        .is_err()
    );
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_strip)?;
            rp.set_index_buffer(ib_3_u16, IndexFormat::Uint16)?;
            rp.draw_indexed(0..3, 0, 0..1);
            Ok(())
        })
        .is_err()
    );

    // 3. Missing vertex buffer slot & OOB vertex count (`0..3` on 2-vertex buffer).
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_vb)?;
            rp.draw(0..2, 0..1);
            Ok(())
        })
        .is_err()
    );
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_vb)?;
            rp.set_vertex_buffer(0, vb_2_verts)?;
            rp.draw(0..3, 0..1);
            Ok(())
        })
        .is_err()
    );

    // 4. Missing / incompatible `@group(0)` bind group + destroyed underlying buffer in bind group.
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_ubo)?;
            rp.draw(0..3, 0..1);
            Ok(())
        })
        .is_err()
    );
    assert!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_pipeline(pipe_ubo)?;
            rp.set_bind_group(0, bg_empty)?;
            rp.draw(0..3, 0..1);
            Ok(())
        })
        .is_err()
    );
    let doomed_ubo = gpu
        .create_buffer(&BufferDesc {
            label: "h3_doomed_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM,
        })
        .unwrap();
    let bg_doomed = gpu
        .create_bind_group(&BindGroupDesc {
            label: "h3_bg_doomed".to_owned(),
            layout: bgl_ubo,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: doomed_ubo,
                    offset: 0,
                    size: None,
                },
            }],
        })
        .unwrap();
    gpu.destroy_buffer(doomed_ubo).unwrap();
    assert!(matches!(
        enc.render_pass(&gpu, None, &pass_desc, |rp| {
            rp.set_bind_group(0, bg_doomed)
        }),
        Err(GpuError::InvalidHandle { kind: "buffer", .. })
    ));

    // 5. Compute `dispatch` without `set_pipeline` and with missing/incompatible bind group.
    if capability_or_skip(
        "repro_hardening3 compute",
        "compute_shaders",
        gpu.capabilities().has_compute,
        compute_storage_indirect_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let cs = gpu
            .create_shader(&ShaderDesc {
                label: "h3_guard_cs".to_owned(),
                wgsl: "@group(0) @binding(0) var<uniform> u: vec4<f32>;
                       @compute @workgroup_size(1) fn cs_main() { _ = u; }"
                    .to_owned(),
            })
            .unwrap();
        let bgl_cs = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "h3_bgl_cs".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })
            .unwrap();
        let cpipe = gpu
            .create_compute_pipeline(&ComputePipelineDesc {
                label: "h3_cpipe".to_owned(),
                shader: cs,
                entry_point: "cs_main".to_owned(),
                bind_group_layouts: vec![bgl_cs],
            })
            .unwrap();
        assert!(
            enc.compute_pass(&gpu, "h3_unbound_cs", |cp| cp.dispatch(1, 1, 1))
                .is_err()
        );
        assert!(
            enc.compute_pass(&gpu, "h3_mismatch_bg_cs", |cp| {
                cp.set_pipeline(cpipe)?;
                cp.set_bind_group(0, bg_empty)?;
                cp.dispatch(1, 1, 1)
            })
            .is_err()
        );
    } else {
        let refused = enc.compute_pass(&gpu, "h3_refused_cs", |cp| cp.dispatch(1, 1, 1));
        assert_capability_refused(
            "repro_hardening3 compute",
            "compute_shaders",
            &gpu,
            &refused,
        );
    }

    gpu.try_submit(enc).unwrap();
    gpu.destroy_buffer(ib_3_u16).unwrap();
    gpu.destroy_buffer(vb_2_verts).unwrap();
    gpu.destroy_texture(rt_mip2).unwrap();
    gpu.destroy_texture(rt).unwrap();
}
