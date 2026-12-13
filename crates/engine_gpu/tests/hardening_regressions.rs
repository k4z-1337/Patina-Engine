//! Regression tests for `engine_gpu` pointer-width and dimension bounds.

use engine_gpu::{MipFilterMode, generate_rgba8_mip_chain};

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
