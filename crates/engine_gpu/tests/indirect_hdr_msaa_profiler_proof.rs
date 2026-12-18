//! Live GPU proof for Slice 4 capabilities:
//! 1. GPU-driven compute culling + `draw_indexed_indirect` on `Tier1+` vs CPU fallback on `Tier0`,
//!    proving bit-identical output and structured `UnsupportedCapability` rejection on `Tier0`.
//! 2. Real HDR `Rgba16Float` offscreen target (> 1.0 radiance preserved!) + tonemap resolve.
//! 3. Real MSAA 4× multisampled render target + hardware resolve anti-aliasing on a diagonal edge.
//! 4. Aligned multi-frame `DynamicBufferRing` serving distinct uniform slices without buffer churn.
//! 5. Honest GPU timestamp query readback (`TimingSource::GpuTimestamp` on Vulkan vs `CpuOnly` on GL).
#![cfg(not(target_family = "wasm"))]

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BackendKind, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindingKind, BindingResource, BlendMode, BufferDesc, BufferRingDesc, BufferUsage, ClearColor,
    ColorAttachment, ColorTargetState, ComputePipelineDesc, CullMode, DrawIndexedIndirectArgs,
    DynamicBufferRing, FilterMode, GpuDevice, GpuError, GpuTier, IndexFormat, NegotiationPolicy,
    PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, SamplerDesc, ShaderDesc, ShaderStages,
    TextureDesc, TextureFormat, TextureUsage, TimingSource, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};

const CULL_COMPUTE_WGSL: &str = r#"
struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<storage, read> visible_flags: array<u32, 3>;
@group(0) @binding(1) var<storage, read_write> draw_args: array<DrawIndexedIndirect, 3>;

@compute @workgroup_size(3)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < 3u) {
        draw_args[i].index_count = 6u;
        draw_args[i].instance_count = visible_flags[i];
        draw_args[i].first_index = i * 6u;
        draw_args[i].base_vertex = 0;
        draw_args[i].first_instance = 0u;
    }
}
"#;

const SOLID_COLOR_WGSL: &str = r#"
struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(v.pos, 0.0, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

const HDR_TONEMAP_WGSL: &str = r#"
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_tonemap(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, hdr_samp, in.uv).rgb;
    let mapped = hdr / (vec3<f32>(1.0) + hdr);
    return vec4<f32>(mapped, 1.0);
}
"#;

const RING_UBO_WGSL: &str = r#"
struct Tint {
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_tint: Tint;

@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u_tint.color;
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ColorVert {
    pos: [f32; 2],
    color: [f32; 4],
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = usize::try_from((y * width + x) * 4).unwrap();
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

/// Whether a live `engine_gpu` check must fail closed instead of skipping.
///
/// A GPU is required when `PATINA_EXPECT_GPU_BACKEND` is present at all (CI's `gpu-tests`
/// legs set it; a blank or non-UTF-8 value still counts), when `ENGINE_GPU_TESTS` is `1` or
/// `true` in any case (the same test `build.rs` uses), or when this test binary was built
/// with `cfg(engine_gpu_tests)`. Same contract as `tests/hardening_regressions.rs`.
fn gpu_required() -> bool {
    std::env::var_os("PATINA_EXPECT_GPU_BACKEND").is_some()
        || cfg!(engine_gpu_tests)
        || std::env::var_os("ENGINE_GPU_TESTS")
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Opens a headless `engine_gpu` device with `policy`, failing closed when a GPU is required.
///
/// - When [`gpu_required`] holds, any device error panics with the expected backend named.
/// - Otherwise it prints exactly `skipped: no GPU adapter` to stderr, then one indented
///   detail line with the device error, and returns `None`; the caller returns.
/// - On success it prints the `[gpu_backend]` evidence line and checks the adapter against
///   `PATINA_EXPECT_GPU_BACKEND` with [`engine_gpu::validate_expected_backend`].
fn gpu_or_skip(site: &str, policy: &NegotiationPolicy) -> Option<GpuDevice> {
    if let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") {
        // A set variable always names a backend; a blank one would otherwise pass anywhere.
        assert!(
            raw.to_str().is_some_and(|v| !v.trim().is_empty()),
            "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it"
        );
    }
    let expect = std::env::var_os("PATINA_EXPECT_GPU_BACKEND");
    let required = gpu_required();
    let wanted = expect.as_deref().map_or_else(
        || "any backend (PATINA_EXPECT_GPU_BACKEND unset)".to_owned(),
        |raw| format!("PATINA_EXPECT_GPU_BACKEND={:?}", raw.to_string_lossy()),
    );
    let gpu = match GpuDevice::new_headless_blocking(policy) {
        Ok(gpu) => gpu,
        Err(err) => {
            assert!(
                !required,
                "[gpu_required] {site}: expected an engine_gpu headless device for {wanted} \
                 (ENGINE_GPU_TESTS={:?}, cfg(engine_gpu_tests)={}), got error: {err}. Fix: \
                 provide that adapter (Mesa lavapipe for vulkan, llvmpipe EGL for gl) with \
                 WGPU_BACKEND set to the same backend, or unset both PATINA_EXPECT_GPU_BACKEND \
                 and ENGINE_GPU_TESTS for a deliberate no-GPU run",
                std::env::var_os("ENGINE_GPU_TESTS"),
                cfg!(engine_gpu_tests)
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

/// The backend this run expects: `PATINA_EXPECT_GPU_BACKEND` when it is set, else
/// `WGPU_BACKEND`, trimmed and lowercased. `None` when neither names one.
///
/// It fails closed on its own: a set but blank or non-UTF-8 `PATINA_EXPECT_GPU_BACKEND`
/// panics, and so does a value in either variable that is not one exact backend name (the
/// aliases `vk`, `gles` and `opengl`, or a comma list such as `vulkan,gl`). wgpu accepts those,
/// but engine_render's `resolve_expected_backend` rejects them in both variables and
/// engine_gpu's `validate_expected_backend` rejects the aliases in `PATINA_EXPECT_GPU_BACKEND`,
/// so neither can silently turn a required capability check off here.
fn expected_backend() -> Option<String> {
    let (source, raw) = if let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") {
        let raw = raw
            .to_str()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| {
                panic!(
                    "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name \
                     vulkan or gl, or unset it"
                )
            })
            .to_owned();
        ("PATINA_EXPECT_GPU_BACKEND", raw)
    } else {
        let raw = std::env::var("WGPU_BACKEND")
            .ok()
            .filter(|v| !v.trim().is_empty())?;
        ("WGPU_BACKEND", raw)
    };
    let name = raw.trim().to_ascii_lowercase();
    assert!(
        !name.contains(',') && !matches!(name.as_str(), "vk" | "gles" | "opengl"),
        "{source}={raw:?} is not one exact backend name: Patina's GPU gates reject the aliases \
         vk, gles and opengl and multi-backend lists; name exactly vulkan or gl"
    );
    Some(name)
}

/// Capability ruling R1: compute, storage buffers and indirect draws are guaranteed when the
/// actual adapter is not GL and either no fallback profile was negotiated or the run expects
/// vulkan (CI's lavapipe leg must never pass vacuously on a reduced profile).
fn compute_storage_indirect_guaranteed(caps: &engine_gpu::GpuCapabilities) -> bool {
    caps.backend != BackendKind::Gl
        && (caps.fallback_reason.is_none() || expected_backend().as_deref() == Some("vulkan"))
}

/// Gates a capability block under the capability rulings.
///
/// - `present`: returns `true`, and the caller runs the block.
/// - Absent but `guaranteed`: panics with the adapter, tier, fallback reason and report.
/// - Absent and not guaranteed: prints exactly `skipped capability: <capability> unsupported
///   on <backend:?>` to stderr and returns `false`; the caller then asserts the structured
///   refusal where `engine_gpu` returns one.
fn capability_or_skip(
    site: &str,
    capability: &str,
    present: bool,
    guaranteed: bool,
    gpu: &GpuDevice,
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

/// Asserts that `result` is `Err(GpuError::UnsupportedCapability)` naming `capability`.
fn assert_capability_refused<T: std::fmt::Debug>(
    site: &str,
    capability: &str,
    gpu: &GpuDevice,
    result: &Result<T, GpuError>,
) {
    assert!(
        matches!(
            result,
            Err(GpuError::UnsupportedCapability { capability: got, .. }) if *got == capability
        ),
        "[capability_refusal] {site}: expected Err(GpuError::UnsupportedCapability {{ \
         capability: {capability:?}, .. }}) on {:?} without {capability}, got {result:?}. Fix: \
         the device must refuse the request with a structured error instead of creating it",
        gpu.capabilities().backend
    );
}

/// Capability ruling R2: 4x MSAA on `Rgba8Unorm` is guaranteed on Vulkan (required sample
/// counts include 4) and on GL (wgpu-hal gles always grants 4x).
fn msaa_4x_rgba8_guaranteed(caps: &engine_gpu::GpuCapabilities) -> bool {
    matches!(caps.backend, BackendKind::Vulkan | BackendKind::Gl)
}

/// Capability ruling R2: renderable `Rgba16Float` is mandatory in Vulkan; elsewhere
/// (including GL, where it is an extension) it is a printed skip.
fn hdr_render_targets_guaranteed(caps: &engine_gpu::GpuCapabilities) -> bool {
    caps.backend == BackendKind::Vulkan
}

/// Renders three strips culled by `visible` and returns the pixels plus `used_gpu_path`:
/// `true` when the compute-cull + `draw_indexed_indirect` path ran, `false` for the CPU
/// draw-list fallback.
fn render_culled_strips(gpu: &mut GpuDevice, visible: [u32; 3]) -> (Vec<u8>, bool) {
    let w = 96u32;
    let h = 32u32;
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let colors = [
        [224.0 / 255.0, 64.0 / 255.0, 64.0 / 255.0, 1.0],
        [64.0 / 255.0, 224.0 / 255.0, 96.0 / 255.0, 1.0],
        [64.0 / 255.0, 128.0 / 255.0, 240.0 / 255.0, 1.0],
    ];
    let ranges = [
        (-1.0f32, -1.0 / 3.0),
        (-1.0 / 3.0, 1.0 / 3.0),
        (1.0 / 3.0, 1.0),
    ];
    for (i, ((x0, x1), color)) in ranges.into_iter().zip(colors).enumerate() {
        let base = u16::try_from(i * 4).unwrap();
        verts.extend_from_slice(&[
            ColorVert {
                pos: [x0, -1.0],
                color,
            },
            ColorVert {
                pos: [x1, -1.0],
                color,
            },
            ColorVert {
                pos: [x1, 1.0],
                color,
            },
            ColorVert {
                pos: [x0, 1.0],
                color,
            },
        ]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let vb = gpu
        .create_buffer_init("cull_vb", BufferUsage::VERTEX, bytemuck::cast_slice(&verts))
        .unwrap();
    let ib = gpu
        .create_buffer_init(
            "cull_ib",
            BufferUsage::INDEX,
            bytemuck::cast_slice(&indices),
        )
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "cull_target".to_owned(),
            width: w,
            height: h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "solid_color".to_owned(),
            wgsl: SOLID_COLOR_WGSL.to_owned(),
        })
        .unwrap();
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "cull_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![],
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<ColorVert>()).unwrap(),
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 8,
                        shader_location: 1,
                        format: VertexFormat::Float32x4,
                    },
                ],
            }],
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

    let used_gpu_path = gpu.capabilities().has_compute && gpu.capabilities().has_indirect_draw;
    if used_gpu_path {
        let flags_buf = gpu
            .create_buffer_init(
                "cull_flags",
                BufferUsage::STORAGE,
                bytemuck::cast_slice(&visible),
            )
            .unwrap();
        let stride = u64::try_from(std::mem::size_of::<DrawIndexedIndirectArgs>()).unwrap();
        let indirect_buf = gpu
            .create_buffer(&BufferDesc {
                label: "cull_indirect".to_owned(),
                size_bytes: stride * 3,
                usage: BufferUsage::STORAGE | BufferUsage::INDIRECT,
            })
            .unwrap();
        let cbgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "cull_cbgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadOnly,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        kind: BindingKind::StorageBufferReadWrite,
                        array_count: None,
                    },
                ],
            })
            .unwrap();
        let cbg = gpu
            .create_bind_group(&BindGroupDesc {
                label: "cull_cbg".to_owned(),
                layout: cbgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: flags_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: indirect_buf,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })
            .unwrap();
        let cshader = gpu
            .create_shader(&ShaderDesc {
                label: "cull_compute".to_owned(),
                wgsl: CULL_COMPUTE_WGSL.to_owned(),
            })
            .unwrap();
        let cpipe = gpu
            .create_compute_pipeline(&ComputePipelineDesc {
                label: "cull_cpipe".to_owned(),
                shader: cshader,
                entry_point: "cs_cull".to_owned(),
                bind_group_layouts: vec![cbgl],
            })
            .unwrap();

        let mut enc = gpu.create_encoder("gpu_indirect_cull");
        enc.compute_pass(gpu, "cs_cull", |cpass| {
            cpass.set_pipeline(cpipe)?;
            cpass.set_bind_group(0, cbg)?;
            cpass.dispatch(1, 1, 1)
        })
        .unwrap();
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "indirect_draw_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |rpass| {
                rpass.set_pipeline(pipe)?;
                rpass.set_vertex_buffer(0, vb)?;
                rpass.set_index_buffer(ib, IndexFormat::Uint16)?;
                for i in 0..3u64 {
                    rpass.draw_indexed_indirect(indirect_buf, i * stride)?;
                }
                Ok(())
            },
        )
        .unwrap();
        gpu.submit(enc);
    } else {
        // Tier0WebGl2Compat CPU fallback: zero compute, zero indirect buffer!
        let mut enc = gpu.create_encoder("cpu_cull_fallback");
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "cpu_draw_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |rpass| {
                rpass.set_pipeline(pipe)?;
                rpass.set_vertex_buffer(0, vb)?;
                rpass.set_index_buffer(ib, IndexFormat::Uint16)?;
                for (i, &vis) in visible.iter().enumerate() {
                    if vis != 0 {
                        let start = u32::try_from(i * 6).unwrap();
                        rpass.draw_indexed(start..start + 6, 0, 0..1);
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        gpu.submit(enc);
    }

    (gpu.readback_rgba8(target).unwrap(), used_gpu_path)
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU indirect/HDR/MSAA/profiler proof"
)]
fn gpu_indirect_culling_matches_cpu_fallback_and_tier0_rejects_indirect() {
    const SITE: &str = "gpu_indirect_culling_matches_cpu_fallback_and_tier0_rejects_indirect";
    let Some(mut gpu) = gpu_or_skip(SITE, &NegotiationPolicy::default()) else {
        return;
    };
    let visible = [1u32, 0u32, 1u32]; // Middle strip culled!
    let (pixels, used_gpu_path) = render_culled_strips(&mut gpu, visible);
    capability_or_skip(
        &format!("{SITE} gpu cull path"),
        "compute_shaders+indirect_draw",
        used_gpu_path,
        compute_storage_indirect_guaranteed(gpu.capabilities()),
        &gpu,
    );

    assert_eq!(pixel_at(&pixels, 96, 16, 16), [224, 64, 64, 255]);
    assert_eq!(pixel_at(&pixels, 96, 48, 16), [0, 0, 0, 255]); // Culled!
    assert_eq!(pixel_at(&pixels, 96, 80, 16), [64, 128, 240, 255]);

    if capability_or_skip(
        SITE,
        "indirect_draw",
        gpu.capabilities().has_indirect_draw,
        compute_storage_indirect_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let Some(mut tier0) = gpu_or_skip(
            &format!("{SITE} tier0"),
            &NegotiationPolicy {
                force_tier0_compat: true,
                ..NegotiationPolicy::default()
            },
        ) else {
            return;
        };
        assert_eq!(tier0.capabilities().tier, GpuTier::Tier0WebGl2Compat);
        assert!(matches!(
            tier0.create_buffer(&BufferDesc {
                label: "bad_indirect".to_owned(),
                size_bytes: 20,
                usage: BufferUsage::INDIRECT,
            }),
            Err(GpuError::UnsupportedCapability {
                capability: "indirect_draw",
                ..
            })
        ));
        let (fallback_pixels, tier0_gpu_path) = render_culled_strips(&mut tier0, visible);
        assert!(
            !tier0_gpu_path,
            "[capability_refusal] {SITE}: expected the forced Tier0WebGl2Compat device to take \
             the CPU draw-list path, got the GPU compute+indirect path on {:?}",
            tier0.capabilities().backend
        );
        assert_eq!(pixels, fallback_pixels);
    } else {
        let refused = gpu.create_buffer(&BufferDesc {
            label: "refused_indirect".to_owned(),
            size_bytes: 20,
            usage: BufferUsage::INDIRECT,
        });
        assert_capability_refused(SITE, "indirect_draw", &gpu, &refused);
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU indirect/HDR/MSAA/profiler proof"
)]
fn hdr_rgba16f_preserves_super_white_radiance_and_msaa4_smooths_diagonal_edge() {
    const SITE: &str = "hdr_rgba16f_preserves_super_white_radiance_and_msaa4_smooths_diagonal_edge";
    let Some(mut gpu) = gpu_or_skip(SITE, &NegotiationPolicy::default()) else {
        return;
    };

    // 1. HDR Rgba16Float (> 1.0 radiance) -> Reinhard tonemap -> Rgba8Unorm.
    if capability_or_skip(
        &format!("{SITE} hdr"),
        "hdr_render_targets",
        gpu.capabilities().has_hdr_render_targets,
        hdr_render_targets_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let hdr_tex = gpu
            .create_texture(&TextureDesc {
                label: "hdr_scene".to_owned(),
                width: 16,
                height: 16,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })
            .unwrap();
        let ldr_tex = gpu
            .create_texture(&TextureDesc {
                label: "ldr_out".to_owned(),
                width: 16,
                height: 16,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let samp = gpu
            .create_sampler(&SamplerDesc {
                label: "hdr_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                ..SamplerDesc::default()
            })
            .unwrap();
        let bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "tonemap_bgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })
            .unwrap();
        let bg = gpu
            .create_bind_group(&BindGroupDesc {
                label: "tonemap_bg".to_owned(),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(hdr_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(samp),
                    },
                ],
            })
            .unwrap();
        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "tonemap_wgsl".to_owned(),
                wgsl: HDR_TONEMAP_WGSL.to_owned(),
            })
            .unwrap();
        let pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "tonemap_pipe".to_owned(),
                shader,
                vertex_entry: "vs_fullscreen".to_owned(),
                fragment_entry: Some("fs_tonemap".to_owned()),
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

        let mut enc = gpu.create_encoder("hdr_tonemap");
        // Clear HDR target directly to super-white radiance (4.0, 2.0, 0.5, 1.0)!
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "hdr_clear".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    hdr_tex,
                    ClearColor::new(4.0, 2.0, 0.5, 1.0),
                )],
                depth_attachment: None,
            },
            |_pass| Ok(()),
        )
        .unwrap();
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "tonemap_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(ldr_tex, ClearColor::BLACK)],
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

        let ldr = gpu.readback_rgba8(ldr_tex).unwrap();
        let c = pixel_at(&ldr, 16, 8, 8);
        // Reinhard: 4/(1+4)=0.80 -> 204; 2/(1+2)=0.667 -> 170; 0.5/(1+0.5)=0.333 -> 85.
        // If HDR had clamped to 1.0, R would be 128 instead of 204!
        assert!(c[0].abs_diff(204) <= 2, "HDR red expected ~204, got {c:?}");
        assert!(
            c[1].abs_diff(170) <= 2,
            "HDR green expected ~170, got {c:?}"
        );
        assert!(c[2].abs_diff(85) <= 2, "HDR blue expected ~85, got {c:?}");
    } else {
        let refused = gpu.create_texture(&TextureDesc {
            label: "refused_hdr_scene".to_owned(),
            width: 16,
            height: 16,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        });
        assert_capability_refused(SITE, "hdr_render_targets", &gpu, &refused);
    }

    // 2. MSAA 4x resolve anti-aliasing proof on a diagonal triangle edge.
    if capability_or_skip(
        &format!("{SITE} msaa"),
        "msaa_4x",
        gpu.capabilities().max_msaa_samples_rgba8 >= 4,
        msaa_4x_rgba8_guaranteed(gpu.capabilities()),
        &gpu,
    ) {
        let size = 32u32;
        let msaa_tex = gpu
            .create_texture(&TextureDesc {
                label: "msaa_color".to_owned(),
                width: size,
                height: size,
                sample_count: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })
            .unwrap();
        let resolve_tex = gpu
            .create_texture(&TextureDesc {
                label: "msaa_resolve".to_owned(),
                width: size,
                height: size,
                sample_count: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })
            .unwrap();
        let tri = [
            ColorVert {
                pos: [-0.9, -0.9],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            ColorVert {
                pos: [0.9, -0.9],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            ColorVert {
                pos: [-0.9, 0.9],
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ];
        let vb = gpu
            .create_buffer_init("msaa_vb", BufferUsage::VERTEX, bytemuck::cast_slice(&tri))
            .unwrap();
        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "msaa_solid".to_owned(),
                wgsl: SOLID_COLOR_WGSL.to_owned(),
            })
            .unwrap();
        let pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "msaa_pipe".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![],
                vertex_buffers: vec![VertexBufferLayout {
                    array_stride: u64::try_from(std::mem::size_of::<ColorVert>()).unwrap(),
                    step_mode: VertexStepMode::Vertex,
                    attributes: vec![
                        VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: VertexFormat::Float32x2,
                        },
                        VertexAttribute {
                            offset: 8,
                            shader_location: 1,
                            format: VertexFormat::Float32x4,
                        },
                    ],
                }],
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

        let mut enc = gpu.create_encoder("msaa4_draw");
        enc.render_pass(
            &gpu,
            None,
            &RenderPassDesc {
                label: "msaa4_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture_msaa(
                    msaa_tex,
                    resolve_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |pass| {
                pass.set_pipeline(pipe)?;
                pass.set_vertex_buffer(0, vb)?;
                pass.draw(0..3, 0..1);
                Ok(())
            },
        )
        .unwrap();
        gpu.submit(enc);

        let resolved = gpu.readback_rgba8(resolve_tex).unwrap();
        let intermediate_edge_pixels = resolved
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 0 && px[0] < 255)
            .count();
        assert!(
            intermediate_edge_pixels >= 8,
            "MSAA 4x resolve must produce anti-aliased intermediate edge pixels, found {intermediate_edge_pixels}"
        );
    } else {
        let refused = gpu.create_texture(&TextureDesc {
            label: "refused_msaa_color".to_owned(),
            width: 32,
            height: 32,
            sample_count: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        });
        assert_capability_refused(SITE, "msaa_4x", &gpu, &refused);
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU indirect/HDR/MSAA/profiler proof"
)]
fn dynamic_buffer_ring_and_honest_gpu_timestamp_profiler_work_across_tiers() {
    const SITE: &str = "dynamic_buffer_ring_and_honest_gpu_timestamp_profiler_work_across_tiers";
    let Some(mut gpu) = gpu_or_skip(
        SITE,
        &NegotiationPolicy {
            request_timestamps: true,
            ..NegotiationPolicy::default()
        },
    ) else {
        return;
    };

    let mut ring = DynamicBufferRing::new(
        &mut gpu,
        &BufferRingDesc {
            label: "frame_ubo_ring".to_owned(),
            bytes_per_frame: 2048,
            frames_in_flight: 2,
            usage: BufferUsage::UNIFORM,
        },
    )
    .unwrap();

    let slice_a = ring
        .write_pod(
            &mut gpu,
            &[224.0f32 / 255.0, 48.0 / 255.0, 96.0 / 255.0, 1.0],
        )
        .unwrap();
    let slice_b = ring
        .write_pod(
            &mut gpu,
            &[48.0f32 / 255.0, 208.0 / 255.0, 192.0 / 255.0, 1.0],
        )
        .unwrap();
    assert!(slice_b.offset >= u64::from(gpu.capabilities().min_uniform_buffer_offset_alignment));

    let bgl = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "ring_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })
        .unwrap();
    let bg_a = gpu
        .create_bind_group(&BindGroupDesc {
            label: "ring_bg_a".to_owned(),
            layout: bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: slice_a.buffer,
                    offset: slice_a.offset,
                    size: Some(slice_a.size_bytes),
                },
            }],
        })
        .unwrap();
    let bg_b = gpu
        .create_bind_group(&BindGroupDesc {
            label: "ring_bg_b".to_owned(),
            layout: bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: slice_b.buffer,
                    offset: slice_b.offset,
                    size: Some(slice_b.size_bytes),
                },
            }],
        })
        .unwrap();

    let left_quad: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [0.0, -1.0],
        [0.0, 1.0],
        [-1.0, -1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
    ];
    let right_quad: [[f32; 2]; 6] = [
        [0.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    let mut vring = DynamicBufferRing::new(
        &mut gpu,
        &BufferRingDesc {
            label: "frame_vb_ring".to_owned(),
            bytes_per_frame: 1024,
            frames_in_flight: 2,
            usage: BufferUsage::VERTEX,
        },
    )
    .unwrap();
    let va = vring.write_slice(&mut gpu, &left_quad).unwrap();
    let vb = vring.write_slice(&mut gpu, &right_quad).unwrap();

    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "ring_shader".to_owned(),
            wgsl: RING_UBO_WGSL.to_owned(),
        })
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "ring_target".to_owned(),
            width: 64,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "ring_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![bgl],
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
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();

    let mut enc = gpu.create_encoder("ring_and_timestamps");
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "ring_split_pass".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe)?;
            pass.set_bind_group(0, bg_a)?;
            pass.set_vertex_buffer_slice(0, va.buffer, va.offset, Some(va.size_bytes))?;
            pass.draw(0..6, 0..1);

            pass.set_bind_group(0, bg_b)?;
            pass.set_vertex_buffer_slice(0, vb.buffer, vb.offset, Some(vb.size_bytes))?;
            pass.draw(0..6, 0..1);
            Ok(())
        },
    )
    .unwrap();
    let submission = enc.resolve_timestamps(&gpu);
    gpu.submit(enc);

    let pixels = gpu.readback_rgba8(target).unwrap();
    assert_eq!(pixel_at(&pixels, 64, 16, 16), [224, 48, 96, 255]);
    assert_eq!(pixel_at(&pixels, 64, 48, 16), [48, 208, 192, 255]);

    let timings = gpu.readback_timings(&submission).unwrap();
    assert_eq!(timings.passes.len(), 1);
    assert_eq!(timings.passes[0].pass_name, "ring_split_pass");
    if gpu.capabilities().has_timestamps {
        assert_eq!(timings.source, TimingSource::GpuTimestamp);
        assert!(timings.timestamp_period_ns > 0.0);
        assert!(timings.passes[0].gpu_ns.is_some());
    } else {
        let backend = gpu.capabilities().backend;
        assert_eq!(
            backend,
            BackendKind::Gl,
            "[gpu_required] {SITE}: expected GPU timestamps on every backend but GL, got \
             has_timestamps=false on {backend:?} adapter {:?}. Fix: check that the Vulkan ICD \
             is Mesa lavapipe (VK_DRIVER_FILES/VK_ICD_FILENAMES) and that TIMESTAMP_QUERY was \
             requested; diagnostic report:\n{}",
            gpu.capabilities().adapter_name,
            gpu.diagnostic_report()
        );
        eprintln!("skipped capability: timestamps unsupported on {backend:?}");
        assert_eq!(timings.source, TimingSource::CpuOnly);
        assert_eq!(timings.passes[0].gpu_ns, None);
    }

    // Advance ring partition cleanly without allocating any new GPU buffer.
    let buf_count_before = gpu.resource_stats().buffers;
    ring.begin_frame();
    vring.begin_frame();
    let next_slice = ring.write_pod(&mut gpu, &[1.0f32, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(next_slice.offset, ring.bytes_per_frame());
    assert_eq!(gpu.resource_stats().buffers, buf_count_before);
}
