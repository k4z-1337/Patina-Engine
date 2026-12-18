//! Live GPU proof for `engine_gpu` formats and blend states that `engine_render` needs
//! (`BlendMode::Custom` Max and two-channel additive, unfilterable float texture bindings with a
//! non-filtering sampler, `Rgba32Float` / `Rgb10a2Unorm` render targets, `Depth16Unorm` depth
//! testing, `Float32` / `Uint32x4` vertex attributes, and padded sub-region texture uploads that
//! survive device-loss recovery).
//!
//! ```sh
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=vulkan VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//!     cargo test -p engine_gpu --test render_formats_proof -- --test-threads=1 --show-output
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
//!     cargo test -p engine_gpu --test render_formats_proof -- --test-threads=1 --show-output
//! ```
#![cfg(not(target_family = "wasm"))]

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindingKind, BindingResource, BlendComponent, BlendFactor, BlendMode, BlendOperation,
    BlendState, BufferUsage, ClearColor, ColorAttachment, ColorTargetState, CompareOp, CullMode,
    DepthAttachment, DepthState, FilterMode, FrontFace, GpuDevice, GpuError, NegotiationPolicy,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineExt, SamplerDesc, ShaderDesc, ShaderStages,
    TextureDesc, TextureFormat, TextureHandle, TextureUsage, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};

const SIZE: u32 = 8;

const COLOR_WGSL: &str = r"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(pos, 1.0);
    out.color = color;
    return out;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
";

const SAMPLE_WGSL: &str = r"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = p.xy / 8.0;
    let v = textureSampleLevel(tex, samp, uv, 0.0);
    return vec4<f32>(v.x / 4.0, v.y / 4.0, v.z / 4.0, 1.0);
}
";

const ATTR_WGSL: &str = r"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) u: vec4<u32>, @location(2) a: f32) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(pos, 0.5, 1.0);
    out.color = vec4<f32>(f32(u.x) / 255.0, f32(u.y) / 255.0, f32(u.z + u.w) / 255.0, a);
    return out;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
";

const HDR_WGSL: &str = r"
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(3.5, -2.0, 0.125, 1.0);
}
";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ColorVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AttrVertex {
    pos: [f32; 2],
    u: [u32; 4],
    a: f32,
}

fn full_quad(z: f32, color: [f32; 4]) -> Vec<ColorVertex> {
    [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ]
    .iter()
    .map(|p| ColorVertex {
        pos: [p[0], p[1], z],
        color,
    })
    .collect()
}

fn full_quad_cw(z: f32, color: [f32; 4]) -> Vec<ColorVertex> {
    [
        [-1.0, -1.0],
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
    ]
    .iter()
    .map(|p| ColorVertex {
        pos: [p[0], p[1], z],
        color,
    })
    .collect()
}

fn color_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: 28,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: VertexFormat::Float32x3,
            },
            VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: VertexFormat::Float32x4,
            },
        ],
    }
}

fn target(gpu: &mut GpuDevice, format: TextureFormat, label: &str) -> TextureHandle {
    gpu.create_texture(&TextureDesc {
        label: label.to_owned(),
        width: SIZE,
        height: SIZE,
        format,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
        ..TextureDesc::default()
    })
    .unwrap()
}

fn draw_color(
    gpu: &mut GpuDevice,
    tex: TextureHandle,
    clear: ClearColor,
    blend: BlendMode,
    color: [f32; 4],
) -> Vec<u8> {
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "color".to_owned(),
            wgsl: COLOR_WGSL.to_owned(),
        })
        .unwrap();
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "blend".to_owned(),
            shader,
            vertex_buffers: vec![color_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let vb = gpu
        .create_buffer_init(
            "quad",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&full_quad(0.5, color)),
        )
        .unwrap();
    let mut enc = gpu.create_encoder("blend");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "blend".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(tex, clear)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe)?;
            pass.set_vertex_buffer(0, vb)?;
            pass.draw(0..6, 0..1);
            Ok(())
        },
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    gpu.readback_rgba8(tex).unwrap()
}

fn near(got: [u8; 4], want: [u8; 4]) -> bool {
    got.iter()
        .zip(want.iter())
        .all(|(a, b)| a.abs_diff(*b) <= 1)
}

fn first_px(bytes: &[u8]) -> [u8; 4] {
    [bytes[0], bytes[1], bytes[2], bytes[3]]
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
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU proof"
)]
fn custom_blends_unfilterable_floats_new_formats_vertex_attrs_and_region_uploads() {
    let mut gpu = require_gpu(
        "custom_blends_unfilterable_floats_new_formats_vertex_attrs_and_region_uploads",
        &NegotiationPolicy::default(),
    );
    let rgba = target(&mut gpu, TextureFormat::Rgba8Unorm, "rgba");

    // 1. Custom Max blend on colour and alpha (engine_render's shadow mask).
    let max = BlendMode::Custom(BlendState {
        color: BlendComponent::MAX,
        alpha: BlendComponent::MAX,
    });
    let max_px = first_px(&draw_color(
        &mut gpu,
        rgba,
        ClearColor {
            r: 0.5,
            g: 0.2,
            b: 0.8,
            a: 1.0,
        },
        max,
        [0.3, 0.6, 0.4, 0.2],
    ));
    assert!(
        near(max_px, [128, 153, 204, 255]),
        "Max blend got {max_px:?}"
    );

    // 2. Additive One/One on both colour and alpha (engine_render's light accumulation).
    let add = BlendMode::Custom(BlendState {
        color: BlendComponent::ADD,
        alpha: BlendComponent::ADD,
    });
    let add_px = first_px(&draw_color(
        &mut gpu,
        rgba,
        ClearColor {
            r: 0.25,
            g: 0.25,
            b: 0.0,
            a: 0.25,
        },
        add,
        [0.25, 0.5, 0.25, 0.5],
    ));
    assert!(
        near(add_px, [128, 191, 64, 191]),
        "additive blend got {add_px:?}"
    );

    // Max with non-One factors is refused before reaching wgpu.
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "color_bad".to_owned(),
            wgsl: COLOR_WGSL.to_owned(),
        })
        .unwrap();
    let bad_blend = gpu.create_render_pipeline(&RenderPipelineDesc {
        shader,
        vertex_buffers: vec![color_layout()],
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Custom(BlendState {
                color: BlendComponent {
                    src_factor: BlendFactor::SrcAlpha,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Max,
                },
                alpha: BlendComponent::OVER,
            }),
        }],
        ..RenderPipelineDesc::default()
    });
    assert!(matches!(
        bad_blend,
        Err(GpuError::InvalidDescriptor {
            field: "ColorTargetState.blend",
            ..
        })
    ));

    // 3. Rgba32Float sampled through an unfilterable binding + non-filtering sampler.
    let float_tex = gpu
        .create_texture(&TextureDesc {
            label: "float_src".to_owned(),
            width: SIZE,
            height: SIZE,
            format: TextureFormat::Rgba32Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let texels: Vec<f32> = (0..SIZE * SIZE)
        .flat_map(|_| [1.0f32, 2.0, 3.0, 1.0])
        .collect();
    gpu.write_texture_2d_mip(float_tex, 0, bytemuck::cast_slice(&texels))
        .unwrap();
    let nearest = gpu
        .create_sampler(&SamplerDesc {
            label: "nearest".to_owned(),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
            address_w: AddressMode::Repeat,
            ..SamplerDesc::default()
        })
        .unwrap();
    let layout_for = |gpu: &mut GpuDevice, tex_kind, samp_kind| {
        gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "float_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: tex_kind,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: samp_kind,
                    array_count: None,
                },
            ],
        })
        .unwrap()
    };
    let bg_desc = |layout| BindGroupDesc {
        label: "float_bg".to_owned(),
        layout,
        entries: vec![
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Texture(float_tex),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(nearest),
            },
        ],
    };
    let filterable_layout = layout_for(&mut gpu, BindingKind::Texture2d, BindingKind::Sampler);
    assert!(matches!(
        gpu.create_bind_group(&bg_desc(filterable_layout)),
        Err(GpuError::InvalidDescriptor {
            field: "BindGroupEntry.resource",
            ..
        })
    ));
    let unfilterable_layout = layout_for(
        &mut gpu,
        BindingKind::Texture2dUnfilterable,
        BindingKind::NonFilteringSampler,
    );
    let float_bg = gpu
        .create_bind_group(&bg_desc(unfilterable_layout))
        .unwrap();
    let sample_shader = gpu
        .create_shader(&ShaderDesc {
            label: "sample".to_owned(),
            wgsl: SAMPLE_WGSL.to_owned(),
        })
        .unwrap();
    let sample_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "sample".to_owned(),
            shader: sample_shader,
            bind_group_layouts: vec![unfilterable_layout],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let mut enc = gpu.create_encoder("sample");
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "sample".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(rgba, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(sample_pipe)?;
            pass.set_bind_group(0, float_bg)?;
            pass.draw(0..3, 0..1);
            Ok(())
        },
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    let sampled = first_px(&gpu.readback_rgba8(rgba).unwrap());
    assert!(
        near(sampled, [64, 128, 191, 255]),
        "float sample got {sampled:?}"
    );

    // 4. Rgba32Float render target holds exact HDR values (when the adapter can render to it).
    let float_target = gpu.create_texture(&TextureDesc {
        label: "hdr32".to_owned(),
        width: SIZE,
        height: SIZE,
        format: TextureFormat::Rgba32Float,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
        ..TextureDesc::default()
    });
    let hdr_result = match float_target {
        Ok(tex) => {
            let hdr_shader = gpu
                .create_shader(&ShaderDesc {
                    label: "hdr".to_owned(),
                    wgsl: HDR_WGSL.to_owned(),
                })
                .unwrap();
            let hdr_pipe = gpu
                .create_render_pipeline(&RenderPipelineDesc {
                    label: "hdr".to_owned(),
                    shader: hdr_shader,
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba32Float,
                        blend: BlendMode::Opaque,
                    }],
                    ..RenderPipelineDesc::default()
                })
                .unwrap();
            let mut enc = gpu.create_encoder("hdr");
            enc.render_pass(
                &gpu,
                None,
                &RenderPassDesc {
                    label: "hdr".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(tex, ClearColor::BLACK)],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(hdr_pipe)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )
            .unwrap();
            gpu.try_submit(enc).unwrap();
            let bytes = gpu.readback_texture_bytes(tex).unwrap();
            assert_eq!(bytes.len(), usize::try_from(SIZE * SIZE * 16).unwrap());
            let px: &[f32] = bytemuck::cast_slice(&bytes[..16]);
            assert_eq!(
                px,
                &[3.5, -2.0, 0.125, 1.0],
                "Rgba32Float must keep exact HDR values"
            );
            // Blending into a float32 target is refused.
            let blended = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "hdr_blend".to_owned(),
                shader: hdr_shader,
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba32Float,
                    blend: BlendMode::Additive,
                }],
                ..RenderPipelineDesc::default()
            });
            assert!(matches!(blended, Err(GpuError::InvalidDescriptor { .. })));
            "exact"
        }
        Err(GpuError::UnsupportedCapability { capability, .. }) => {
            assert_eq!(capability, "rgba32float_render_target");
            // Measured on Mesa: lavapipe (Vulkan) renders to Rgba32Float, llvmpipe (GL) does
            // not. So a Vulkan run must have it; elsewhere it is a reported capability skip.
            let backend = gpu.capabilities().backend;
            let expected = expected_backend();
            assert!(
                expected.as_deref() != Some("vulkan"),
                "expected backend {expected:?} must render to Rgba32Float (lavapipe does), but \
                 the {backend:?} adapter refused it: check the Vulkan ICD is lavapipe \
                 (VK_ICD_FILENAMES)"
            );
            eprintln!("skipped capability: Rgba32Float render target unsupported on {backend:?}");
            "unsupported_by_adapter"
        }
        Err(other) => panic!("unexpected Rgba32Float error: {other:?}"),
    };

    // 5. Rgb10a2Unorm render target packs 10/10/10/2 bits.
    let rgb10 = target(&mut gpu, TextureFormat::Rgb10a2Unorm, "rgb10a2");
    let mut enc = gpu.create_encoder("rgb10a2");
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "rgb10a2".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                rgb10,
                ClearColor {
                    r: 1.0,
                    g: 0.5,
                    b: 0.0,
                    a: 1.0,
                },
            )],
            depth_attachment: None,
        },
        |_| Ok(()),
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    let packed_bytes = gpu.readback_texture_bytes(rgb10).unwrap();
    let packed = u32::from_le_bytes([
        packed_bytes[0],
        packed_bytes[1],
        packed_bytes[2],
        packed_bytes[3],
    ]);
    let (r10, g10, b10, a2) = (
        packed & 0x3ff,
        (packed >> 10) & 0x3ff,
        (packed >> 20) & 0x3ff,
        packed >> 30,
    );
    assert_eq!((r10, b10, a2), (1023, 0, 3));
    assert!((511..=512).contains(&g10), "Rgb10a2 green got {g10}");

    // 6. Depth16Unorm depth test: the near quad drawn first hides the far quad drawn second.
    let depth16 = gpu
        .create_texture(&TextureDesc {
            label: "depth16".to_owned(),
            width: SIZE,
            height: SIZE,
            format: TextureFormat::Depth16Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let color_shader = gpu
        .create_shader(&ShaderDesc {
            label: "color_depth".to_owned(),
            wgsl: COLOR_WGSL.to_owned(),
        })
        .unwrap();
    let depth_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "depth16".to_owned(),
            shader: color_shader,
            vertex_buffers: vec![color_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth16Unorm,
                depth_write: true,
                depth_compare: CompareOp::Less,
                ..DepthState::default()
            }),
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let mut verts = full_quad(0.25, [0.0, 1.0, 0.0, 1.0]);
    verts.extend(full_quad(0.75, [1.0, 0.0, 0.0, 1.0]));
    let depth_vb = gpu
        .create_buffer_init(
            "depth_quads",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&verts),
        )
        .unwrap();
    let mut enc = gpu.create_encoder("depth16");
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "depth16".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(rgba, ClearColor::BLACK)],
            depth_attachment: Some(DepthAttachment::clear(depth16, 1.0)),
        },
        |pass| {
            pass.set_pipeline(depth_pipe)?;
            pass.set_vertex_buffer(0, depth_vb)?;
            pass.draw(0..12, 0..1);
            Ok(())
        },
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    assert_eq!(
        first_px(&gpu.readback_rgba8(rgba).unwrap()),
        [0, 255, 0, 255]
    );

    // 7. Uint32x4 + Float32 vertex attributes.
    let attr_shader = gpu
        .create_shader(&ShaderDesc {
            label: "attrs".to_owned(),
            wgsl: ATTR_WGSL.to_owned(),
        })
        .unwrap();
    let attr_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "attrs".to_owned(),
            shader: attr_shader,
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: 28,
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
                        format: VertexFormat::Uint32x4,
                    },
                    VertexAttribute {
                        offset: 24,
                        shader_location: 2,
                        format: VertexFormat::Float32,
                    },
                ],
            }],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            ..RenderPipelineDesc::default()
        })
        .unwrap();
    let attr_verts: Vec<AttrVertex> = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ]
    .iter()
    .map(|p| AttrVertex {
        pos: *p,
        u: [200, 40, 60, 20],
        a: 0.5,
    })
    .collect();
    let attr_vb = gpu
        .create_buffer_init(
            "attr_quad",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&attr_verts),
        )
        .unwrap();
    let mut enc = gpu.create_encoder("attrs");
    enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "attrs".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(rgba, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(attr_pipe)?;
            pass.set_vertex_buffer(0, attr_vb)?;
            pass.draw(0..6, 0..1);
            Ok(())
        },
    )
    .unwrap();
    gpu.try_submit(enc).unwrap();
    let attr_px = first_px(&gpu.readback_rgba8(rgba).unwrap());
    assert!(
        near(attr_px, [200, 40, 80, 128]),
        "vertex attrs got {attr_px:?}"
    );

    // 8. Padded sub-region upload, bounds checks, and recovery restoring the patched texels.
    let canvas = gpu
        .create_texture(&TextureDesc {
            label: "region".to_owned(),
            width: SIZE,
            height: SIZE,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let base = vec![10u8; usize::try_from(SIZE * SIZE * 4).unwrap()];
    gpu.write_texture_2d_mip(canvas, 0, &base).unwrap();
    // 2x2 red block, rows padded to 16 bytes (8 bytes of texels + 8 of padding).
    let mut region = vec![0u8; 16 + 8];
    for row in 0..2 {
        for col in 0..2 {
            let i = row * 16 + col * 4;
            region[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }
    gpu.write_texture_region(canvas, 0, [3, 4], [2, 2], 16, &region)
        .unwrap();
    let check = |bytes: &[u8]| {
        let at = |x: u32, y: u32| {
            let i = usize::try_from((y * SIZE + x) * 4).unwrap();
            [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
        };
        assert_eq!(at(3, 4), [255, 0, 0, 255]);
        assert_eq!(at(4, 5), [255, 0, 0, 255]);
        assert_eq!(at(2, 4), [10; 4]);
        assert_eq!(at(5, 4), [10; 4]);
        assert_eq!(at(3, 6), [10; 4]);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| **p == [255, 0, 0, 255])
            .count()
    };
    assert_eq!(check(&gpu.readback_rgba8(canvas).unwrap()), 4);
    assert!(matches!(
        gpu.write_texture_region(canvas, 0, [7, 7], [2, 1], 8, &region),
        Err(GpuError::InvalidDescriptor {
            field: "region",
            ..
        })
    ));
    assert!(matches!(
        gpu.write_texture_region(canvas, 0, [0, 0], [2, 2], 4, &region),
        Err(GpuError::InvalidDescriptor {
            field: "bytes_per_row",
            ..
        })
    ));
    assert!(matches!(
        gpu.write_texture_region(canvas, 0, [0, 0], [2, 2], 16, &region[..20]),
        Err(GpuError::InvalidDescriptor {
            field: "data.len()",
            ..
        })
    ));
    // 9. FrontFace::Cw vs FrontFace::Ccw with CullMode::Back, before and after device recovery.
    let cull_shader = gpu
        .create_shader(&ShaderDesc {
            label: "cull_winding".to_owned(),
            wgsl: COLOR_WGSL.to_owned(),
        })
        .unwrap();
    let cull_desc = RenderPipelineDesc {
        label: "cull_back".to_owned(),
        shader: cull_shader,
        vertex_buffers: vec![color_layout()],
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }],
        cull_mode: CullMode::Back,
        ..RenderPipelineDesc::default()
    };
    let ccw_pipe = gpu.create_render_pipeline(&cull_desc).unwrap();
    let cw_pipe = gpu
        .create_render_pipeline_ext(
            &cull_desc,
            &RenderPipelineExt {
                front_face: FrontFace::Cw,
                ..RenderPipelineExt::default()
            },
        )
        .unwrap();
    let ccw_vb = gpu
        .create_buffer_init(
            "ccw_quad",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&full_quad(0.5, [0.2, 0.9, 0.4, 1.0])),
        )
        .unwrap();
    let cw_vb = gpu
        .create_buffer_init(
            "cw_quad",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&full_quad_cw(0.5, [0.9, 0.3, 0.8, 1.0])),
        )
        .unwrap();
    let verify_winding = |gpu: &mut GpuDevice| {
        let draw_one = |gpu: &mut GpuDevice, pipe, vb| {
            let mut enc = gpu.create_encoder("winding");
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "winding".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        rgba,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(pipe)?;
                    pass.set_vertex_buffer(0, vb)?;
                    pass.draw(0..6, 0..1);
                    Ok(())
                },
            )
            .unwrap();
            gpu.try_submit(enc).unwrap();
            first_px(&gpu.readback_rgba8(rgba).unwrap())
        };
        assert!(
            near(draw_one(gpu, ccw_pipe, ccw_vb), [51, 230, 102, 255]),
            "FrontFace::Ccw + CullMode::Back must draw CCW triangles"
        );
        assert_eq!(
            draw_one(gpu, ccw_pipe, cw_vb),
            [0, 0, 0, 255],
            "FrontFace::Ccw + CullMode::Back must cull CW triangles"
        );
        assert_eq!(
            draw_one(gpu, cw_pipe, ccw_vb),
            [0, 0, 0, 255],
            "FrontFace::Cw + CullMode::Back must cull CCW triangles"
        );
        assert!(
            near(draw_one(gpu, cw_pipe, cw_vb), [230, 77, 204, 255]),
            "FrontFace::Cw + CullMode::Back must draw CW triangles"
        );
    };
    verify_winding(&mut gpu);

    gpu.recreate_device_blocking().expect("device recovery");
    assert_eq!(
        check(&gpu.readback_rgba8(canvas).unwrap()),
        4,
        "recovery must restore the region-patched texels"
    );
    verify_winding(&mut gpu);

    eprintln!(
        "[render_formats_proof] ok: backend={:?} tier={:?} max={max_px:?} add={add_px:?} float_sample={sampled:?} \
         rgba32float_target={hdr_result} rgb10a2=({r10},{g10},{b10},{a2}) depth16=true attrs={attr_px:?} \
         front_face_cw=true region_recovery=true",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
    );
}
