//! Standalone native + browser (WebGPU primary / WebGL2 fallback) proof rendered 100% through
//! `engine_gpu` with zero direct `wgpu` imports.
//!
//! - Native: renders the dual-tier scene offscreen (compute+storage on Tier1+, CPU raster fallback
//!   on Tier0), verifies rendered pixels, prints the structured [`DiagnosticReport`], and writes
//!   a PNG when an output path is supplied as the first CLI argument.
//! - Browser (`wasm32-unknown-unknown`): attaches to `<canvas id="engine-canvas">`, runs WebGPU
//!   primary or WebGL2 fallback automatically, renders the same scene visibly to the canvas, and
//!   publishes the JSON report to `console.info` and `canvas.dataset.patinaGpuReport`.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindingKind, BindingResource, BlendComponent, BlendMode, BlendState, BufferDesc, BufferUsage,
    ClearColor, ColorAttachment, ColorTargetState, ColorWriteMask, CompareOp, ComputePipelineDesc,
    CullMode, DeclaredPass, DeclaredTarget, DepthAttachment, DepthState, FilterMode, FrontFace,
    GpuDevice, GpuTier, IndexFormat, NegotiationPolicy, PassKind, PassPlan, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineExt, SamplerDesc, ShaderDesc, ShaderStages,
    StencilState, TextureDesc, TextureFormat, TextureUsage, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};

/// Colour the stencil-tested quad writes, only where the mask set stencil bit 1.
const STENCIL_RGBA: [u8; 4] = [232, 64, 200, 255];

/// Stencil mask demo: a stencil-only writer (no colour) marks the left half of a small centre
/// square, then an `Equal` test fills the whole square, so only the left half turns magenta.
const STENCIL_WGSL: &str = r"
@vertex
fn vs_stencil(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.5, 1.0);
}

@fragment
fn fs_stencil() -> @location(0) vec4<f32> {
    return vec4<f32>(232.0 / 255.0, 64.0 / 255.0, 200.0 / 255.0, 1.0);
}

@fragment
fn fs_max() -> @location(0) vec4<f32> {
    return vec4<f32>(77.0 / 255.0, 230.0 / 255.0, 10.0 / 255.0, 1.0);
}
";

const PROOF_SIZE: u32 = 256;

const CLEAR_RGBA: [u8; 4] = [18, 24, 38, 255];
const CORAL_RGBA: [u8; 4] = [224, 80, 64, 255];
const CYAN_RGBA: [u8; 4] = [48, 192, 224, 255];
const ORANGE_RGBA: [u8; 4] = [240, 144, 32, 255];
const GOLD_ALPHA_RGBA: [u8; 4] = [240, 208, 48, 128];
const TEX_EMERALD: [u8; 4] = [32, 208, 112, 255];
const TEX_GOLD: [u8; 4] = [240, 224, 64, 255];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ProofVertex {
    pos: [f32; 3],
    uv: [f32; 2],
    palette_idx: u32,
    use_tex: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PaletteUniform {
    colors: [[f32; 4]; 4],
}

fn cpu_palette() -> PaletteUniform {
    let norm = |c: [u8; 4]| {
        [
            f32::from(c[0]) / 255.0,
            f32::from(c[1]) / 255.0,
            f32::from(c[2]) / 255.0,
            f32::from(c[3]) / 255.0,
        ]
    };
    PaletteUniform {
        colors: [
            norm(CORAL_RGBA),
            norm(CYAN_RGBA),
            norm(ORANGE_RGBA),
            norm(GOLD_ALPHA_RGBA),
        ],
    }
}

const COMPUTE_WGSL: &str = r#"
struct Palette {
    colors: array<vec4<f32>, 4>,
};

@group(0) @binding(0)
var<storage, read_write> out_palette: Palette;

@compute @workgroup_size(4)
fn cs_fill_palette(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx == 0u) {
        out_palette.colors[0] = vec4<f32>(224.0 / 255.0, 80.0 / 255.0, 64.0 / 255.0, 1.0);
    } else if (idx == 1u) {
        out_palette.colors[1] = vec4<f32>(48.0 / 255.0, 192.0 / 255.0, 224.0 / 255.0, 1.0);
    } else if (idx == 2u) {
        out_palette.colors[2] = vec4<f32>(240.0 / 255.0, 144.0 / 255.0, 32.0 / 255.0, 1.0);
    } else if (idx == 3u) {
        out_palette.colors[3] = vec4<f32>(240.0 / 255.0, 208.0 / 255.0, 48.0 / 255.0, 128.0 / 255.0);
    }
}
"#;

const SCENE_WGSL: &str = r#"
struct Palette {
    colors: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> palette: Palette;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) palette_idx: u32,
    @location(3) use_tex: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) palette_idx: u32,
    @location(2) @interpolate(flat) use_tex: u32,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(v.pos, 1.0);
    out.uv = v.uv;
    out.palette_idx = v.palette_idx;
    out.use_tex = v.use_tex;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(tex, samp, in.uv);
    if (in.use_tex != 0u) {
        return sampled;
    }
    if (in.palette_idx == 0u) {
        return palette.colors[0];
    } else if (in.palette_idx == 1u) {
        return palette.colors[1];
    } else if (in.palette_idx == 2u) {
        return palette.colors[2];
    }
    return palette.colors[3];
}
"#;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
const PRESENT_WGSL: &str = r#"
@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;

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
fn fs_present(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(scene_tex, scene_samp, in.uv);
}
"#;

struct QuadSpec {
    bounds: [f32; 4],
    z: f32,
    palette_idx: u32,
    use_tex: u32,
}

fn push_quad(verts: &mut Vec<ProofVertex>, indices: &mut Vec<u16>, quad: QuadSpec) {
    let [x0, y0, x1, y1] = quad.bounds;
    let base = u16::try_from(verts.len()).expect("vertex count fits u16");
    verts.extend_from_slice(&[
        ProofVertex {
            pos: [x0, y0, quad.z],
            uv: [0.0, 1.0],
            palette_idx: quad.palette_idx,
            use_tex: quad.use_tex,
        },
        ProofVertex {
            pos: [x1, y0, quad.z],
            uv: [1.0, 1.0],
            palette_idx: quad.palette_idx,
            use_tex: quad.use_tex,
        },
        ProofVertex {
            pos: [x1, y1, quad.z],
            uv: [1.0, 0.0],
            palette_idx: quad.palette_idx,
            use_tex: quad.use_tex,
        },
        ProofVertex {
            pos: [x0, y1, quad.z],
            uv: [0.0, 0.0],
            palette_idx: quad.palette_idx,
            use_tex: quad.use_tex,
        },
    ]);
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn build_plan() -> PassPlan {
    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "scene_color".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    })
    .add_target(DeclaredTarget {
        name: "scene_depth".to_owned(),
        format: TextureFormat::Depth24PlusStencil8,
        external: false,
    })
    .add_pass(DeclaredPass {
        name: "compute_palette".to_owned(),
        kind: PassKind::Compute,
        required_tier: GpuTier::Tier1WebGpuCore,
        requires_compute: true,
        requires_storage_buffers: true,
        fallback_pass: Some("cpu_palette_fallback".to_owned()),
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "cpu_palette_fallback".to_owned(),
        kind: PassKind::Transfer,
        required_tier: GpuTier::Tier0WebGl2Compat,
        ..DeclaredPass::default()
    })
    .add_pass(DeclaredPass {
        name: "scene_raster".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        outputs: vec!["scene_color".to_owned(), "scene_depth".to_owned()],
        ..DeclaredPass::default()
    });
    plan
}

struct RenderedScene {
    scene_color: engine_gpu::TextureHandle,
    sampler: engine_gpu::SamplerHandle,
    used_compute: bool,
}

fn render_offscreen(gpu: &mut GpuDevice) -> Result<RenderedScene, engine_gpu::GpuError> {
    let resolved = build_plan()
        .resolve(gpu.capabilities())
        .expect("proof pass plan resolves on every tier");
    let used_compute = resolved
        .active_passes
        .iter()
        .any(|p| p == "compute_palette");

    let palette_size = u64::try_from(std::mem::size_of::<PaletteUniform>()).unwrap();
    let uniform_buf = gpu.create_buffer(&BufferDesc {
        label: "palette_uniform".to_owned(),
        size_bytes: palette_size,
        usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
    })?;

    let mut tex_bytes = Vec::with_capacity(16);
    tex_bytes.extend_from_slice(&TEX_EMERALD);
    tex_bytes.extend_from_slice(&TEX_GOLD);
    tex_bytes.extend_from_slice(&TEX_GOLD);
    tex_bytes.extend_from_slice(&TEX_EMERALD);

    let checker = gpu.create_texture(&TextureDesc {
        label: "checker_2x2".to_owned(),
        width: 2,
        height: 2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ..TextureDesc::default()
    })?;
    gpu.write_texture_2d(checker, &tex_bytes)?;

    let sampler = gpu.create_sampler(&SamplerDesc {
        label: "nearest".to_owned(),
        min_filter: FilterMode::Nearest,
        mag_filter: FilterMode::Nearest,
        mipmap_filter: FilterMode::Nearest,
        address_u: AddressMode::ClampToEdge,
        address_v: AddressMode::ClampToEdge,
        ..SamplerDesc::default()
    })?;

    let scene_color = gpu.create_texture(&TextureDesc {
        label: "scene_color".to_owned(),
        width: PROOF_SIZE,
        height: PROOF_SIZE,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ..TextureDesc::default()
    })?;
    let scene_depth = gpu.create_texture(&TextureDesc {
        label: "scene_depth".to_owned(),
        width: PROOF_SIZE,
        height: PROOF_SIZE,
        format: TextureFormat::Depth24PlusStencil8,
        usage: TextureUsage::RENDER_ATTACHMENT,
        ..TextureDesc::default()
    })?;

    let mut opaque_verts = Vec::new();
    let mut opaque_indices = Vec::new();
    push_quad(
        &mut opaque_verts,
        &mut opaque_indices,
        QuadSpec {
            bounds: [-0.85, 0.15, -0.15, 0.85],
            z: 0.50,
            palette_idx: 0,
            use_tex: 0,
        },
    );
    push_quad(
        &mut opaque_verts,
        &mut opaque_indices,
        QuadSpec {
            bounds: [0.15, 0.15, 0.85, 0.85],
            z: 0.50,
            palette_idx: 0,
            use_tex: 1,
        },
    );
    push_quad(
        &mut opaque_verts,
        &mut opaque_indices,
        QuadSpec {
            bounds: [-0.85, -0.85, -0.35, -0.15],
            z: 0.25,
            palette_idx: 1,
            use_tex: 0,
        },
    );
    push_quad(
        &mut opaque_verts,
        &mut opaque_indices,
        QuadSpec {
            bounds: [-0.60, -0.75, -0.10, -0.25],
            z: 0.75,
            palette_idx: 2,
            use_tex: 0,
        },
    );
    let opaque_vb = gpu.create_buffer_init(
        "opaque_vb",
        BufferUsage::VERTEX,
        bytemuck::cast_slice(&opaque_verts),
    )?;
    let opaque_ib = gpu.create_buffer_init(
        "opaque_ib",
        BufferUsage::INDEX,
        bytemuck::cast_slice(&opaque_indices),
    )?;

    let mut blend_verts = Vec::new();
    let mut blend_indices = Vec::new();
    push_quad(
        &mut blend_verts,
        &mut blend_indices,
        QuadSpec {
            bounds: [0.15, -0.85, 0.85, -0.15],
            z: 0.50,
            palette_idx: 3,
            use_tex: 0,
        },
    );
    let blend_vb = gpu.create_buffer_init(
        "blend_vb",
        BufferUsage::VERTEX,
        bytemuck::cast_slice(&blend_verts),
    )?;
    let blend_ib = gpu.create_buffer_init(
        "blend_ib",
        BufferUsage::INDEX,
        bytemuck::cast_slice(&blend_indices),
    )?;

    let scene_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
        label: "scene_bgl".to_owned(),
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2d,
                array_count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Sampler,
                array_count: None,
            },
        ],
    })?;
    let scene_bg = gpu.create_bind_group(&BindGroupDesc {
        label: "scene_bg".to_owned(),
        layout: scene_bgl,
        entries: vec![
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: uniform_buf,
                    offset: 0,
                    size: None,
                },
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Texture(checker),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(sampler),
            },
        ],
    })?;

    let shader = gpu.create_shader(&ShaderDesc {
        label: "scene_wgsl".to_owned(),
        wgsl: SCENE_WGSL.to_owned(),
    })?;
    let layout = VertexBufferLayout {
        array_stride: u64::try_from(std::mem::size_of::<ProofVertex>()).unwrap(),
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
                format: VertexFormat::Float32x2,
            },
            VertexAttribute {
                offset: 20,
                shader_location: 2,
                format: VertexFormat::Uint32,
            },
            VertexAttribute {
                offset: 24,
                shader_location: 3,
                format: VertexFormat::Uint32,
            },
        ],
    };

    let opaque_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "opaque".to_owned(),
        shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: Some("fs_main".to_owned()),
        bind_group_layouts: vec![scene_bgl],
        vertex_buffers: vec![layout.clone()],
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }],
        depth: Some(DepthState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write: true,
            depth_compare: CompareOp::LessEqual,
            ..DepthState::default()
        }),
        topology: PrimitiveTopology::TriangleList,
        cull_mode: CullMode::None,
        sample_count: 1,
    })?;
    let blend_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
        label: "blend".to_owned(),
        shader,
        vertex_entry: "vs_main".to_owned(),
        fragment_entry: Some("fs_main".to_owned()),
        bind_group_layouts: vec![scene_bgl],
        vertex_buffers: vec![layout],
        color_targets: vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::AlphaBlend,
        }],
        depth: Some(DepthState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write: false,
            depth_compare: CompareOp::LessEqual,
            ..DepthState::default()
        }),
        topology: PrimitiveTopology::TriangleList,
        cull_mode: CullMode::None,
        sample_count: 1,
    })?;

    let stencil_shader = gpu.create_shader(&ShaderDesc {
        label: "stencil_mask_wgsl".to_owned(),
        wgsl: STENCIL_WGSL.to_owned(),
    })?;
    let stencil_desc = RenderPipelineDesc {
        label: "stencil_mask".to_owned(),
        shader: stencil_shader,
        vertex_entry: "vs_stencil".to_owned(),
        fragment_entry: Some("fs_stencil".to_owned()),
        bind_group_layouts: Vec::new(),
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
        depth: Some(DepthState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write: false,
            depth_compare: CompareOp::Always,
            ..DepthState::default()
        }),
        topology: PrimitiveTopology::TriangleList,
        cull_mode: CullMode::None,
        sample_count: 1,
    };
    let mask_write_pipe = gpu.create_render_pipeline_ext(
        &stencil_desc,
        &RenderPipelineExt {
            stencil: StencilState::write_reference(0x01),
            color_write_mask: ColorWriteMask::NONE,
            ..RenderPipelineExt::default()
        },
    )?;
    let mask_test_pipe = gpu.create_render_pipeline_ext(
        &stencil_desc,
        &RenderPipelineExt {
            stencil: StencilState::test_equal(0x01),
            color_write_mask: ColorWriteMask::ALL,
            ..RenderPipelineExt::default()
        },
    )?;
    // Custom Max blend over the clear colour: max((77, 230, 10), (18, 24, 38)) = (77, 230, 38),
    // paired with FrontFace::Cw + CullMode::Back so the CW quad draws and the CCW quad is culled.
    let max_blend_pipe = gpu.create_render_pipeline_ext(
        &RenderPipelineDesc {
            label: "max_blend_cw".to_owned(),
            fragment_entry: Some("fs_max".to_owned()),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Custom(BlendState {
                    color: BlendComponent::MAX,
                    alpha: BlendComponent::MAX,
                }),
            }],
            cull_mode: CullMode::Back,
            ..stencil_desc.clone()
        },
        &RenderPipelineExt {
            front_face: FrontFace::Cw,
            ..RenderPipelineExt::default()
        },
    )?;
    let stencil_quad = |x0: f32, y0: f32, x1: f32, y1: f32| {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]
    };
    let stencil_quad_cw = |x0: f32, y0: f32, x1: f32, y1: f32| {
        [[x0, y0], [x1, y1], [x1, y0], [x0, y0], [x0, y1], [x1, y1]]
    };
    let mut stencil_verts: Vec<[f32; 2]> = Vec::with_capacity(24);
    stencil_verts.extend_from_slice(&stencil_quad(-0.12, -0.12, 0.0, 0.12));
    stencil_verts.extend_from_slice(&stencil_quad(-0.12, -0.12, 0.12, 0.12));
    stencil_verts.extend_from_slice(&stencil_quad_cw(-0.1, 0.3, 0.1, 0.5));
    stencil_verts.extend_from_slice(&stencil_quad(-0.08, -0.55, 0.08, -0.35));
    let stencil_vb = gpu.create_buffer_init(
        "stencil_vb",
        BufferUsage::VERTEX,
        bytemuck::cast_slice(&stencil_verts),
    )?;
    let _ = STENCIL_RGBA;

    let mut compute_bundle = None;
    if used_compute {
        let storage_buf = gpu.create_buffer(&BufferDesc {
            label: "compute_palette_storage".to_owned(),
            size_bytes: palette_size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        })?;
        let cbgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "compute_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                kind: BindingKind::StorageBufferReadWrite,
                array_count: None,
            }],
        })?;
        let cbg = gpu.create_bind_group(&BindGroupDesc {
            label: "compute_bg".to_owned(),
            layout: cbgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: storage_buf,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        let cshader = gpu.create_shader(&ShaderDesc {
            label: "compute_palette".to_owned(),
            wgsl: COMPUTE_WGSL.to_owned(),
        })?;
        let cpipe = gpu.create_compute_pipeline(&ComputePipelineDesc {
            label: "compute_pipe".to_owned(),
            shader: cshader,
            entry_point: "cs_fill_palette".to_owned(),
            bind_group_layouts: vec![cbgl],
        })?;
        compute_bundle = Some((storage_buf, cbg, cpipe));
    } else {
        gpu.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&cpu_palette()))?;
    }

    let mut encoder = gpu.create_encoder("lean_proof_frame");
    if let Some((storage_buf, cbg, cpipe)) = compute_bundle {
        encoder.compute_pass(gpu, "compute_palette", |pass| {
            pass.set_pipeline(cpipe)?;
            pass.set_bind_group(0, cbg)?;
            pass.dispatch(1, 1, 1)
        })?;
        encoder.copy_buffer_to_buffer(gpu, storage_buf, 0, uniform_buf, 0, palette_size)?;
    }

    let opaque_count = u32::try_from(opaque_indices.len()).unwrap();
    let blend_count = u32::try_from(blend_indices.len()).unwrap();
    encoder.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "scene_raster".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(
                scene_color,
                ClearColor::from_rgba8(CLEAR_RGBA[0], CLEAR_RGBA[1], CLEAR_RGBA[2], CLEAR_RGBA[3]),
            )],
            depth_attachment: Some(DepthAttachment::clear_depth_stencil(scene_depth, 1.0, 0)),
        },
        |pass| {
            pass.set_pipeline(opaque_pipe)?;
            pass.set_bind_group(0, scene_bg)?;
            pass.set_vertex_buffer(0, opaque_vb)?;
            pass.set_index_buffer(opaque_ib, IndexFormat::Uint16)?;
            pass.draw_indexed(0..opaque_count, 0, 0..1);

            pass.set_pipeline(blend_pipe)?;
            pass.set_bind_group(0, scene_bg)?;
            pass.set_vertex_buffer(0, blend_vb)?;
            pass.set_index_buffer(blend_ib, IndexFormat::Uint16)?;
            pass.draw_indexed(0..blend_count, 0, 0..1);

            pass.set_vertex_buffer(0, stencil_vb)?;
            pass.set_pipeline(mask_write_pipe)?;
            pass.set_stencil_reference(0x01);
            pass.draw(0..6, 0..1);
            pass.set_pipeline(mask_test_pipe)?;
            pass.draw(6..12, 0..1);
            pass.set_pipeline(max_blend_pipe)?;
            pass.draw(12..24, 0..1);
            Ok(())
        },
    )?;

    gpu.submit(encoder);
    Ok(RenderedScene {
        scene_color,
        sampler,
        used_compute,
    })
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("failed to initialize headless engine_gpu device");
    println!("{}", gpu.diagnostic_report());
    let rendered = render_offscreen(&mut gpu).expect("offscreen render failed");
    let pixels = gpu
        .readback_rgba8(rendered.scene_color)
        .expect("readback_rgba8 failed");

    let sample = |x: u32, y: u32| {
        let i = usize::try_from((y * PROOF_SIZE + x) * 4).unwrap();
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    println!(
        "path={} clear={:?} coral={:?} tex_emerald={:?} tex_gold={:?} depth_cyan={:?} depth_orange={:?} blend={:?} stencil_in={:?} stencil_out={:?}",
        if rendered.used_compute {
            "compute+storage+raster"
        } else {
            "cpu+raster-fallback"
        },
        sample(4, 4),
        sample(64, 64),
        sample(172, 56),
        sample(212, 56),
        sample(64, 192),
        sample(104, 192),
        sample(192, 192),
        sample(120, 128),
        sample(136, 128),
    );
    assert_eq!(
        sample(128, 77),
        [77, 230, 38, 255],
        "custom Max blend CW quad drawn under FrontFace::Cw + CullMode::Back"
    );
    assert_eq!(
        sample(128, 186),
        CLEAR_RGBA,
        "CCW quad culled under FrontFace::Cw + CullMode::Back"
    );
    assert_eq!(
        sample(120, 128),
        STENCIL_RGBA,
        "stencil-tested quad inside the mask"
    );
    assert_eq!(
        sample(136, 128),
        CLEAR_RGBA,
        "stencil-tested quad outside the mask"
    );

    if let Some(out_path) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out_path).expect("create PNG file");
        let mut encoder = png::Encoder::new(file, PROOF_SIZE, PROOF_SIZE);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("write PNG header");
        writer.write_image_data(&pixels).expect("write PNG pixels");
        println!("wrote PNG proof to {out_path}");
    }
    let _ = rendered.sampler;
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window().expect("browser window");
        let document = window.document().expect("browser document");
        let canvas = document
            .get_element_by_id("engine-canvas")
            .expect("canvas #engine-canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#engine-canvas must be an HTMLCanvasElement");
        canvas.set_width(PROOF_SIZE);
        canvas.set_height(PROOF_SIZE);

        let surface_cfg = engine_gpu::SurfaceConfig {
            width: PROOF_SIZE,
            height: PROOF_SIZE,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) = match GpuDevice::new_for_canvas(
            canvas.clone(),
            &surface_cfg,
            &NegotiationPolicy::default(),
        )
        .await
        {
            Ok(pair) => pair,
            Err(err) => {
                log::error!("engine_gpu init error: {err}");
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        let rendered = match render_offscreen(&mut gpu) {
            Ok(r) => r,
            Err(err) => {
                log::error!("engine_gpu render_offscreen error: {err}");
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        // Blit offscreen Rgba8Unorm scene_color onto the acquired swapchain surface.
        let present_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "present_bgl".to_owned(),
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
            .expect("present_bgl");
        let present_bg = gpu
            .create_bind_group(&BindGroupDesc {
                label: "present_bg".to_owned(),
                layout: present_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(rendered.scene_color),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(rendered.sampler),
                    },
                ],
            })
            .expect("present_bg");
        let present_shader = gpu
            .create_shader(&ShaderDesc {
                label: "present_wgsl".to_owned(),
                wgsl: PRESENT_WGSL.to_owned(),
            })
            .expect("present_shader");
        let present_pipe = gpu
            .create_render_pipeline(&RenderPipelineDesc {
                label: "present_pipe".to_owned(),
                shader: present_shader,
                vertex_entry: "vs_fullscreen".to_owned(),
                fragment_entry: Some("fs_present".to_owned()),
                bind_group_layouts: vec![present_bgl],
                vertex_buffers: vec![],
                color_targets: vec![ColorTargetState {
                    format: surface.format(),
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
            .expect("present_pipe");

        if let Some(frame) = surface.acquire(&gpu).expect("acquire surface frame") {
            let mut enc = gpu.create_encoder("present_to_canvas");
            enc.render_pass(
                &gpu,
                Some(&frame),
                &RenderPassDesc {
                    label: "present_pass".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_surface(ClearColor::BLACK)],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(present_pipe)?;
                    pass.set_bind_group(0, present_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )
            .expect("record present pass");
            gpu.submit(enc);
            gpu.present(frame);
        }

        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute(
            "data-patina-gpu-path",
            if rendered.used_compute {
                "compute+storage+raster"
            } else {
                "cpu+raster-fallback"
            },
        );
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        log::info!("{}", gpu.diagnostic_report().adapter_summary_line());
        log::info!(
            "engine_gpu proof complete: path={}",
            if rendered.used_compute {
                "compute+storage+raster"
            } else {
                "cpu+raster-fallback"
            }
        );
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {
    // Non-browser wasm targets (e.g. wasm32-wasip1) have no browser canvas or GPU surface.
}
