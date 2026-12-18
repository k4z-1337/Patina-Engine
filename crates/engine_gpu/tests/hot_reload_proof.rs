//! Live GPU proof for opt-in `hot-reload` and `naga-validate`:
//! - Validates WGSL + GLSL ES 3.00 + CPU/WGSL struct layout before compiling.
//! - Rejects syntax-broken WGSL and missing entry points cleanly while keeping the last-good
//!   shader and dependent pipeline rendering unchanged pixels.
//! - Atomically swaps valid updated WGSL behind the exact same stable `RenderPipelineHandle`.
#![cfg(all(not(target_family = "wasm"), feature = "hot-reload"))]

use std::mem::offset_of;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind,
    BindingResource, BlendMode, BufferUsage, ClearColor, ColorAttachment, ColorTargetState,
    CullMode, EntryPointSpec, GpuDevice, GpuError, NegotiationPolicy, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, ShaderContract, ShaderStage, ShaderStages, ShaderTier,
    TextureDesc, TextureFormat, TextureUsage,
};

const SIZE: u32 = 32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TintUniform {
    tint: [f32; 4],
    gain_pad: [f32; 4],
}

const WGSL_CORAL: &str = r#"
struct TintUniform {
    tint: vec4<f32>,
    gain_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_tint: TintUniform;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(u_tint.tint.rgb * u_tint.gain_pad.x, 1.0);
}
"#;

const WGSL_MINT_RELOADED: &str = r#"
struct TintUniform {
    tint: vec4<f32>,
    gain_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_tint: TintUniform;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    // Swizzle + fixed mint override to prove the new shader body is genuinely executing.
    let _keep = u_tint.gain_pad.x;
    return vec4<f32>(64.0 / 255.0, 224.0 / 255.0, 144.0 / 255.0, 1.0);
}
"#;

const WGSL_MISSING_ENTRY: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_renamed() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
"#;

fn draw_and_sample_center(
    gpu: &GpuDevice,
    target: engine_gpu::TextureHandle,
    pipe: engine_gpu::RenderPipelineHandle,
    bg: engine_gpu::BindGroupHandle,
) -> [u8; 4] {
    let mut enc = gpu.create_encoder("hot_reload_frame");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "hot_reload_pass".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe)?;
            pass.set_bind_group(0, bg)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    )
    .unwrap();
    gpu.submit(enc);
    let pixels = gpu.readback_rgba8(target).unwrap();
    let idx = usize::try_from(((SIZE / 2) * SIZE + (SIZE / 2)) * 4).unwrap();
    [
        pixels[idx],
        pixels[idx + 1],
        pixels[idx + 2],
        pixels[idx + 3],
    ]
}

/// Opens the headless device for a live proof in this file. Every caller is ignored unless
/// `cfg(engine_gpu_tests)` is on, so a run that reaches this always requires a GPU.
///
/// - A set but blank or non-UTF-8 `PATINA_EXPECT_GPU_BACKEND` panics.
/// - No adapter panics, naming the expected backend and the device error.
/// - On success it prints the `[gpu_backend]` evidence line and fails closed when the adapter is
///   not the backend `PATINA_EXPECT_GPU_BACKEND` names.
fn require_gpu(site: &str, policy: &NegotiationPolicy) -> GpuDevice {
    let named = std::env::var_os("PATINA_EXPECT_GPU_BACKEND").map(|raw| {
        raw.to_str()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                panic!(
                    "[gpu_required] {site}: PATINA_EXPECT_GPU_BACKEND is set but blank or not \
                     UTF-8 ({raw:?}); name vulkan or gl, or unset it"
                )
            })
            .to_owned()
    });
    let gpu = GpuDevice::new_headless_blocking(policy).unwrap_or_else(|err| {
        panic!(
            "[gpu_required] {site}: expected a headless GPU device for \
             PATINA_EXPECT_GPU_BACKEND={named:?}, got error: {err}. Fix: install Mesa lavapipe \
             (vulkan) or llvmpipe EGL (gl) and set WGPU_BACKEND to the same backend"
        )
    });
    let caps = gpu.capabilities();
    println!(
        "[gpu_backend] backend={:?} name={} driver={}",
        caps.backend,
        caps.adapter_name,
        gpu.diagnostic_report().driver
    );
    if let Err(err) =
        engine_gpu::validate_expected_backend(caps.backend, &caps.adapter_name, named.as_deref())
    {
        panic!(
            "[gpu_required] {site}: adapter does not match PATINA_EXPECT_GPU_BACKEND={named:?}: \
             got {:?} ({}): {err}. Fix: set WGPU_BACKEND to the backend PATINA_EXPECT_GPU_BACKEND \
             names",
            caps.backend, caps.adapter_name
        );
    }
    gpu
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU hot-reload proof"
)]
fn hot_reload_preserves_last_good_on_error_and_swaps_in_place_on_valid_wgsl() {
    let mut gpu = require_gpu(
        "hot_reload_preserves_last_good_on_error_and_swaps_in_place_on_valid_wgsl",
        &NegotiationPolicy::default(),
    );

    let initial_contract = ShaderContract {
        name: "live_tint".to_owned(),
        contract_version: 1,
        tier: ShaderTier::WebGl2Compat,
        wgsl: WGSL_CORAL.to_owned(),
        entry_points: vec![
            EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
            EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
        ],
        fallback_shader: None,
    };
    let (shader, validated) = gpu.create_shader_validated(&initial_contract).unwrap();
    validated
        .assert_struct_layout::<TintUniform>(
            "TintUniform",
            &[
                ("tint", offset_of!(TintUniform, tint)),
                ("gain_pad", offset_of!(TintUniform, gain_pad)),
            ],
        )
        .unwrap();

    let ubo = gpu
        .create_buffer_init(
            "tint_ubo",
            BufferUsage::UNIFORM,
            bytemuck::bytes_of(&TintUniform {
                tint: [224.0 / 255.0, 80.0 / 255.0, 64.0 / 255.0, 1.0],
                gain_pad: [1.0, 0.0, 0.0, 0.0],
            }),
        )
        .unwrap();
    let bgl = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "tint_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })
        .unwrap();
    let bg = gpu
        .create_bind_group(&BindGroupDesc {
            label: "tint_bg".to_owned(),
            layout: bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: ubo,
                    offset: 0,
                    size: None,
                },
            }],
        })
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "hot_reload_target".to_owned(),
            width: SIZE,
            height: SIZE,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "live_tint_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![bgl],
            vertex_buffers: vec![],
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

    // Frame 1: initial coral shader renders [224, 80, 64, 255].
    let frame1 = draw_and_sample_center(&gpu, target, pipe, bg);
    assert_eq!(frame1, [224, 80, 64, 255]);

    // Attempt 1: syntax-broken WGSL must be rejected while keeping Frame 2 exact coral.
    let broken_err = gpu
        .reload_shader(
            shader,
            &ShaderContract {
                wgsl: "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4(1.0; }"
                    .to_owned(),
                ..initial_contract.clone()
            },
        )
        .unwrap_err();
    assert!(matches!(broken_err, GpuError::HotReloadRejected { .. }));
    assert_eq!(
        draw_and_sample_center(&gpu, target, pipe, bg),
        [224, 80, 64, 255]
    );

    // Attempt 2: valid WGSL that renamed `fs_main` -> `fs_renamed` must be rejected because
    // the dependent pipeline requires `fs_main`. Frame 3 stays exact coral!
    let missing_ep_err = gpu
        .reload_shader(
            shader,
            &ShaderContract {
                wgsl: WGSL_MISSING_ENTRY.to_owned(),
                entry_points: vec![
                    EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                    EntryPointSpec::new(ShaderStage::Fragment, "fs_renamed"),
                ],
                ..initial_contract.clone()
            },
        )
        .unwrap_err();
    assert!(
        matches!(missing_ep_err, GpuError::HotReloadRejected { ref detail, .. } if detail.contains("fs_main")),
        "unexpected error: {missing_ep_err:?}"
    );
    assert_eq!(
        draw_and_sample_center(&gpu, target, pipe, bg),
        [224, 80, 64, 255]
    );

    // Attempt 3: valid updated WGSL swaps in-place behind the exact same `pipe` handle!
    let report = gpu
        .reload_shader(
            shader,
            &ShaderContract {
                wgsl: WGSL_MINT_RELOADED.to_owned(),
                ..initial_contract
            },
        )
        .unwrap();
    assert_eq!(report.shader, shader);
    assert_eq!(report.rebuilt_render_pipelines, 1);
    assert_eq!(report.rebuilt_compute_pipelines, 0);
    assert_ne!(report.content_hash_hex, validated.content_hash_hex);

    // Frame 4: exact same `pipe` handle now renders mint green [64, 224, 144, 255]!
    let frame4 = draw_and_sample_center(&gpu, target, pipe, bg);
    assert_eq!(frame4, [64, 224, 144, 255]);
}
