//! Live GPU proof for hardware stencil masks in `engine_gpu` (`Depth24PlusStencil8`, stencil-only
//! writers with no colour writes, `Equal` mask tests with a stencil reference, stencil load across
//! passes, structured errors, and device-loss recovery keeping each pipeline's stencil state).
//!
//! ```sh
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=vulkan VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//!     cargo test -p engine_gpu --test stencil_proof -- --test-threads=1 --show-output
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
//!     cargo test -p engine_gpu --test stencil_proof -- --test-threads=1 --show-output
//! ```
#![cfg(not(target_family = "wasm"))]

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BlendMode, BufferUsage, ClearColor, ColorAttachment, ColorTargetState, ColorWriteMask,
    CompareOp, DepthAttachment, DepthState, GpuDevice, GpuError, NegotiationPolicy, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineExt, RenderPipelineHandle, ShaderDesc, StencilFaceState,
    StencilOperation, StencilState, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};

const SIZE: u32 = 64;

const SHADER: &str = r"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) color: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(pos, 0.5, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 4],
}

fn quad(x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4], out: &mut Vec<Vertex>) {
    for p in [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]] {
        out.push(Vertex { pos: p, color });
    }
}

struct Scene {
    color: TextureHandle,
    depth: TextureHandle,
    plain_depth: TextureHandle,
    vbuf: engine_gpu::BufferHandle,
    write_ch1: RenderPipelineHandle,
    write_ch2: RenderPipelineHandle,
    test_ch1: RenderPipelineHandle,
    test_ch2: RenderPipelineHandle,
    outside_ch1: RenderPipelineHandle,
}

// Vertex ranges inside the shared buffer.
const MASK1: std::ops::Range<u32> = 0..6;
const MASK2: std::ops::Range<u32> = 6..12;
const RED: std::ops::Range<u32> = 12..18;
const BLUE: std::ops::Range<u32> = 18..24;
const GREEN: std::ops::Range<u32> = 24..30;
const GRAY: std::ops::Range<u32> = 30..36;

fn build(gpu: &mut GpuDevice) -> Result<Scene, GpuError> {
    let color = gpu.create_texture(&TextureDesc {
        label: "stencil_color".to_owned(),
        width: SIZE,
        height: SIZE,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
        ..TextureDesc::default()
    })?;
    let depth = gpu.create_texture(&TextureDesc {
        label: "stencil_depth".to_owned(),
        width: SIZE,
        height: SIZE,
        format: TextureFormat::Depth24PlusStencil8,
        usage: TextureUsage::RENDER_ATTACHMENT,
        ..TextureDesc::default()
    })?;
    let plain_depth = gpu.create_texture(&TextureDesc {
        label: "plain_depth".to_owned(),
        width: SIZE,
        height: SIZE,
        format: TextureFormat::Depth24Plus,
        usage: TextureUsage::RENDER_ATTACHMENT,
        ..TextureDesc::default()
    })?;

    let mut verts = Vec::new();
    // Mask 1: left half, middle band. Mask 2: whole top half.
    quad(-1.0, -0.5, 0.0, 0.5, [1.0; 4], &mut verts);
    quad(-1.0, 0.0, 1.0, 1.0, [1.0; 4], &mut verts);
    let full = |c: [f32; 4], v: &mut Vec<Vertex>| quad(-1.0, -1.0, 1.0, 1.0, c, v);
    full([1.0, 0.0, 0.0, 1.0], &mut verts);
    full([0.0, 0.0, 1.0, 1.0], &mut verts);
    full([0.0, 1.0, 0.0, 1.0], &mut verts);
    full([0.5, 0.5, 0.5, 1.0], &mut verts);
    let vbuf = gpu.create_buffer_init(
        "stencil_quads",
        BufferUsage::VERTEX,
        bytemuck::cast_slice(&verts),
    )?;

    let shader = gpu.create_shader(&ShaderDesc {
        label: "stencil_proof".to_owned(),
        wgsl: SHADER.to_owned(),
    })?;
    let desc = RenderPipelineDesc {
        label: "stencil_pipe".to_owned(),
        shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: Some("fs_main".to_owned()),
        bind_group_layouts: Vec::new(),
        vertex_buffers: vec![VertexBufferLayout {
            array_stride: 24,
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
        depth: Some(DepthState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write: false,
            depth_compare: CompareOp::Always,
            ..DepthState::default()
        }),
        ..RenderPipelineDesc::default()
    };
    let writer = |bits| RenderPipelineExt {
        stencil: StencilState::write_reference(bits),
        color_write_mask: ColorWriteMask::NONE,
        ..RenderPipelineExt::default()
    };
    let tester = |bits| RenderPipelineExt {
        stencil: StencilState::test_equal(bits),
        color_write_mask: ColorWriteMask::ALL,
        ..RenderPipelineExt::default()
    };
    let outside = StencilFaceState {
        compare: CompareOp::NotEqual,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };
    Ok(Scene {
        color,
        depth,
        plain_depth,
        vbuf,
        write_ch1: gpu.create_render_pipeline_ext(&desc, &writer(0x01))?,
        write_ch2: gpu.create_render_pipeline_ext(&desc, &writer(0x02))?,
        test_ch1: gpu.create_render_pipeline_ext(&desc, &tester(0x01))?,
        test_ch2: gpu.create_render_pipeline_ext(&desc, &tester(0x02))?,
        outside_ch1: gpu.create_render_pipeline_ext(
            &desc,
            &RenderPipelineExt {
                stencil: StencilState {
                    front: outside,
                    back: outside,
                    read_mask: 0x01,
                    write_mask: 0,
                },
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )?,
    })
}

/// Pass A: write both masks (no colour), then red where bit 1, blue where bit 2.
/// Returns `(after_masks_only, after_pass_a, after_pass_b)` readbacks.
fn render(gpu: &mut GpuDevice, s: &Scene) -> Result<[Vec<u8>; 3], GpuError> {
    let color_clear = ColorAttachment::clear_texture(s.color, ClearColor::BLACK);
    let mut enc = gpu.create_encoder("stencil_masks_only");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "masks_only".to_owned(),
            color_attachments: vec![color_clear],
            depth_attachment: Some(DepthAttachment::clear_depth_stencil(s.depth, 1.0, 0)),
        },
        |pass| {
            pass.set_vertex_buffer(0, s.vbuf)?;
            pass.set_pipeline(s.write_ch1)?;
            pass.set_stencil_reference(0x01);
            pass.draw(MASK1, 0..1);
            pass.set_pipeline(s.write_ch2)?;
            pass.set_stencil_reference(0x02);
            pass.draw(MASK2, 0..1);
            Ok(())
        },
    )?;
    gpu.try_submit(enc)?;
    let masks_only = gpu.readback_rgba8(s.color)?;

    let mut enc = gpu.create_encoder("stencil_pass_a");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "pass_a".to_owned(),
            color_attachments: vec![color_clear],
            depth_attachment: Some(DepthAttachment::clear_depth_stencil(s.depth, 1.0, 0)),
        },
        |pass| {
            pass.set_vertex_buffer(0, s.vbuf)?;
            pass.set_pipeline(s.write_ch1)?;
            pass.set_stencil_reference(0x01);
            pass.draw(MASK1, 0..1);
            pass.set_pipeline(s.write_ch2)?;
            pass.set_stencil_reference(0x02);
            pass.draw(MASK2, 0..1);
            pass.set_pipeline(s.test_ch1)?;
            pass.set_stencil_reference(0x01);
            pass.draw(RED, 0..1);
            pass.set_pipeline(s.test_ch2)?;
            pass.set_stencil_reference(0x02);
            pass.draw(BLUE, 0..1);
            Ok(())
        },
    )?;
    gpu.try_submit(enc)?;
    let pass_a = gpu.readback_rgba8(s.color)?;

    // Pass B loads colour and stencil from pass A: green inside mask 1, gray outside it.
    let mut load_color = color_clear;
    load_color.load = engine_gpu::LoadOp::Load;
    let mut enc = gpu.create_encoder("stencil_pass_b");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "pass_b".to_owned(),
            color_attachments: vec![load_color],
            depth_attachment: Some(DepthAttachment {
                texture: s.depth,
                load: engine_gpu::LoadOp::Load,
                store: engine_gpu::StoreOp::Store,
                stencil: None,
            }),
        },
        |pass| {
            pass.set_vertex_buffer(0, s.vbuf)?;
            pass.set_pipeline(s.test_ch1)?;
            pass.set_stencil_reference(0x01);
            pass.draw(GREEN, 0..1);
            pass.set_pipeline(s.outside_ch1)?;
            pass.set_stencil_reference(0x01);
            pass.draw(GRAY, 0..1);
            Ok(())
        },
    )?;
    gpu.try_submit(enc)?;
    let pass_b = gpu.readback_rgba8(s.color)?;
    Ok([masks_only, pass_a, pass_b])
}

fn px(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = usize::try_from((y * SIZE + x) * 4).unwrap();
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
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
fn stencil_masks_write_without_colour_test_by_reference_load_across_passes_and_survive_recovery() {
    let mut gpu = require_gpu(
        "stencil_masks_write_without_colour_test_by_reference_load_across_passes_and_survive_recovery",
        &NegotiationPolicy::default(),
    );
    let scene = build(&mut gpu).expect("stencil scene");
    let [masks_only, pass_a, pass_b] = render(&mut gpu, &scene).expect("stencil render");

    // Stencil-only writers never touch colour.
    assert!(
        masks_only
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [0, 0, 0, 255]),
        "mask writers with ColorWriteMask::NONE must leave colour untouched"
    );

    const BLACK: [u8; 4] = [0, 0, 0, 255];
    const R: [u8; 4] = [255, 0, 0, 255];
    const B: [u8; 4] = [0, 0, 255, 255];
    const G: [u8; 4] = [0, 255, 0, 255];
    const GRAY_PX: [u8; 4] = [128, 128, 128, 255];
    // (x, y) from the top-left; NDC y is up.
    let mid_left = (16, 40); // mask 1 only
    let top_right = (48, 16); // mask 2 only
    let top_left = (16, 16); // both masks
    let bottom_right = (48, 48); // neither
    let bottom_left = (16, 60); // neither
    assert_eq!(px(&pass_a, mid_left.0, mid_left.1), R);
    assert_eq!(px(&pass_a, top_right.0, top_right.1), B);
    assert_eq!(px(&pass_a, top_left.0, top_left.1), B);
    assert_eq!(px(&pass_a, bottom_right.0, bottom_right.1), BLACK);
    assert_eq!(px(&pass_a, bottom_left.0, bottom_left.1), BLACK);

    // Pass B loaded the stencil: mask 1 turns green, everything outside it turns gray.
    assert_eq!(px(&pass_b, mid_left.0, mid_left.1), G);
    assert_eq!(px(&pass_b, top_left.0, top_left.1), G);
    assert_eq!(px(&pass_b, top_right.0, top_right.1), GRAY_PX);
    assert_eq!(px(&pass_b, bottom_right.0, bottom_right.1), GRAY_PX);
    let red_px = pass_a
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == R)
        .count();
    let green_px = pass_b
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == G)
        .count();
    // Mask 1 covers 32x32 texels, half of which mask 2 overrides with blue in pass A.
    assert_eq!(green_px, 32 * 32);
    assert_eq!(red_px, 32 * 16);

    // Structured errors: stencil on a depth-only format, and stencil ops on a depth-only texture.
    let bad_pipe = {
        let shader = gpu
            .create_shader(&ShaderDesc {
                label: "bad".to_owned(),
                wgsl: SHADER.to_owned(),
            })
            .unwrap();
        gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                shader,
                vertex_buffers: vec![VertexBufferLayout {
                    array_stride: 24,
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
                depth: Some(DepthState::default()),
                ..RenderPipelineDesc::default()
            },
            &RenderPipelineExt {
                stencil: StencilState::test_equal(1),
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )
    };
    assert!(matches!(
        bad_pipe,
        Err(GpuError::InvalidDescriptor {
            field: "RenderPipelineExt.stencil",
            ..
        })
    ));
    let mut enc = gpu.create_encoder("bad_stencil_ops");
    let bad_pass = enc.render_pass(
        &gpu,
        None,
        &RenderPassDesc {
            label: "bad".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                scene.color,
                ClearColor::BLACK,
            )],
            depth_attachment: Some(DepthAttachment::clear_depth_stencil(
                scene.plain_depth,
                1.0,
                0,
            )),
        },
        |_| Ok(()),
    );
    assert!(matches!(
        bad_pass,
        Err(GpuError::InvalidDescriptor {
            field: "DepthAttachment.stencil",
            ..
        })
    ));
    drop(enc);

    // Device-loss recovery rebuilds every pipeline with its stencil state.
    gpu.recreate_device_blocking().expect("device recovery");
    let [_, pass_a2, pass_b2] = render(&mut gpu, &scene).expect("render after recovery");
    assert_eq!(pass_a2, pass_a, "stencil pass A must match after recovery");
    assert_eq!(pass_b2, pass_b, "stencil pass B must match after recovery");

    eprintln!(
        "[stencil_proof] ok: backend={:?} tier={:?} red_px={red_px} green_px={green_px} \
         colour_untouched_by_writers=true load_across_passes=true recovery_exact=true",
        gpu.capabilities().backend,
        gpu.capabilities().tier,
    );
}
