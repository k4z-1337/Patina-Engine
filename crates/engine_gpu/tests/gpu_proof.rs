//! Live GPU proof tests for `engine_gpu` — zero direct `wgpu` imports!
//!
//! Ignored by default when `ENGINE_GPU_TESTS` is unset (CI jobs without GPU drivers).
//! Run against Mesa Vulkan (lavapipe) and Mesa GL (llvmpipe):
//!
//! ```sh
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=vulkan VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//!     cargo test -p engine_gpu --test gpu_proof -- --test-threads=1 --show-output
//! ENGINE_GPU_TESTS=1 WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
//!     cargo test -p engine_gpu --test gpu_proof -- --test-threads=1 --show-output
//! ```
#![cfg(not(target_family = "wasm"))]

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BackendKind, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindingKind, BindingResource, BlendMode, BufferDesc, BufferUsage,
    ClearColor, ColorAttachment, ColorTargetState, CompareOp, ComputePipelineDesc, CullMode,
    DeclaredPass, DeclaredTarget, DepthAttachment, DepthState, FilterMode, GpuDevice, GpuError,
    GpuTier, IndexFormat, NegotiationPolicy, PassKind, PassPlan, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, SamplerDesc, ShaderDesc, ShaderStages, TextureDesc, TextureFormat,
    TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;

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

fn cpu_palette_uniform() -> PaletteUniform {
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

const COMPUTE_PALETTE_WGSL: &str = r#"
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

const SCENE_RASTER_WGSL: &str = r#"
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

const POST_TINT_WGSL: &str = r#"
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
fn fs_post(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(scene_tex, scene_samp, in.uv);
    return vec4<f32>(
        min(c.r + 16.0 / 255.0, 1.0),
        min(c.g + 8.0 / 255.0, 1.0),
        c.b,
        c.a
    );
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
    let base = u16::try_from(verts.len()).expect("quad vertex count fits u16");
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

fn build_pass_plan(enable_post: bool) -> PassPlan {
    let mut plan = PassPlan::new();
    plan.add_target(DeclaredTarget {
        name: "scene_color".to_owned(),
        format: TextureFormat::Rgba8Unorm,
        external: false,
    })
    .add_target(DeclaredTarget {
        name: "scene_depth".to_owned(),
        format: TextureFormat::Depth24Plus,
        external: false,
    })
    .add_target(DeclaredTarget {
        name: "post_color".to_owned(),
        format: TextureFormat::Rgba8Unorm,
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
    })
    .add_pass(DeclaredPass {
        name: "post_tint".to_owned(),
        kind: PassKind::Render,
        required_tier: GpuTier::Tier0WebGl2Compat,
        inputs: vec!["scene_color".to_owned()],
        outputs: vec!["post_color".to_owned()],
        enabled: enable_post,
        optional: true,
        ..DeclaredPass::default()
    });
    plan
}

fn render_dual_tier_scene(gpu: &mut GpuDevice, enable_post: bool) -> (Vec<u8>, bool) {
    let plan = build_pass_plan(enable_post);
    let resolved = plan.resolve(gpu.capabilities()).expect("plan resolves");
    let used_compute = resolved
        .active_passes
        .iter()
        .any(|p| p == "compute_palette");
    let run_post = resolved.active_passes.iter().any(|p| p == "post_tint");

    let palette_size = u64::try_from(std::mem::size_of::<PaletteUniform>()).unwrap();
    let uniform_buf = gpu
        .create_buffer(&BufferDesc {
            label: "palette_uniform".to_owned(),
            size_bytes: palette_size,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })
        .unwrap();

    // 2x2 deterministic checkerboard texture (top-left emerald, top-right gold, bottom-left gold, bottom-right emerald)
    let mut tex_bytes = Vec::with_capacity(16);
    tex_bytes.extend_from_slice(&TEX_EMERALD);
    tex_bytes.extend_from_slice(&TEX_GOLD);
    tex_bytes.extend_from_slice(&TEX_GOLD);
    tex_bytes.extend_from_slice(&TEX_EMERALD);

    let checker_tex = gpu
        .create_texture(&TextureDesc {
            label: "checker_2x2".to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(checker_tex, &tex_bytes).unwrap();

    let sampler = gpu
        .create_sampler(&SamplerDesc {
            label: "nearest_clamp".to_owned(),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            ..SamplerDesc::default()
        })
        .unwrap();

    let scene_color = gpu
        .create_texture(&TextureDesc {
            label: "scene_color".to_owned(),
            width: WIDTH,
            height: HEIGHT,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let scene_depth = gpu
        .create_texture(&TextureDesc {
            label: "scene_depth".to_owned(),
            width: WIDTH,
            height: HEIGHT,
            format: TextureFormat::Depth24Plus,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })
        .unwrap();
    let post_color = gpu
        .create_texture(&TextureDesc {
            label: "post_color".to_owned(),
            width: WIDTH,
            height: HEIGHT,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    // Build opaque geometry (quad 0: top-left coral; quad 1: top-right textured;
    // quad 2: bottom-left near cyan z=0.25; quad 3: bottom-left far orange z=0.75 overlapping cyan)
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

    let opaque_vb = gpu
        .create_buffer_init(
            "opaque_vb",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&opaque_verts),
        )
        .unwrap();
    let opaque_ib = gpu
        .create_buffer_init(
            "opaque_ib",
            BufferUsage::INDEX,
            bytemuck::cast_slice(&opaque_indices),
        )
        .unwrap();

    // Translucent quad in bottom-right (alpha blend over slate background).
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
    let blend_vb = gpu
        .create_buffer_init(
            "blend_vb",
            BufferUsage::VERTEX,
            bytemuck::cast_slice(&blend_verts),
        )
        .unwrap();
    let blend_ib = gpu
        .create_buffer_init(
            "blend_ib",
            BufferUsage::INDEX,
            bytemuck::cast_slice(&blend_indices),
        )
        .unwrap();

    let scene_bgl = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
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
        })
        .unwrap();

    let scene_bg = gpu
        .create_bind_group(&BindGroupDesc {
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
                    resource: BindingResource::Texture(checker_tex),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(sampler),
                },
            ],
        })
        .unwrap();

    let scene_shader = gpu
        .create_shader(&ShaderDesc {
            label: "scene_raster".to_owned(),
            wgsl: SCENE_RASTER_WGSL.to_owned(),
        })
        .unwrap();

    let vertex_layout = VertexBufferLayout {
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

    let opaque_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "opaque_pipe".to_owned(),
            shader: scene_shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![scene_bgl],
            vertex_buffers: vec![vertex_layout.clone()],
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

    let blend_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "blend_pipe".to_owned(),
            shader: scene_shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![scene_bgl],
            vertex_buffers: vec![vertex_layout],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24Plus,
                depth_write: false,
                depth_compare: CompareOp::LessEqual,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })
        .unwrap();

    // Optional post pipeline
    let post_bgl = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "post_bgl".to_owned(),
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
    let post_bg = gpu
        .create_bind_group(&BindGroupDesc {
            label: "post_bg".to_owned(),
            layout: post_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(scene_color),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(sampler),
                },
            ],
        })
        .unwrap();
    let post_shader = gpu
        .create_shader(&ShaderDesc {
            label: "post_tint".to_owned(),
            wgsl: POST_TINT_WGSL.to_owned(),
        })
        .unwrap();
    let post_pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "post_pipe".to_owned(),
            shader: post_shader,
            vertex_entry: "vs_fullscreen".to_owned(),
            fragment_entry: Some("fs_post".to_owned()),
            bind_group_layouts: vec![post_bgl],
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

    // Compute path (Tier1+) vs CPU fallback path (Tier0)
    let mut compute_resources = None;
    if used_compute {
        let storage_buf = gpu
            .create_buffer(&BufferDesc {
                label: "compute_palette_storage".to_owned(),
                size_bytes: palette_size,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            })
            .unwrap();
        let compute_bgl = gpu
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: "compute_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    kind: BindingKind::StorageBufferReadWrite,
                    array_count: None,
                }],
            })
            .unwrap();
        let compute_bg = gpu
            .create_bind_group(&BindGroupDesc {
                label: "compute_bg".to_owned(),
                layout: compute_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: storage_buf,
                        offset: 0,
                        size: None,
                    },
                }],
            })
            .unwrap();
        let compute_shader = gpu
            .create_shader(&ShaderDesc {
                label: "compute_palette_shader".to_owned(),
                wgsl: COMPUTE_PALETTE_WGSL.to_owned(),
            })
            .unwrap();
        let compute_pipe = gpu
            .create_compute_pipeline(&ComputePipelineDesc {
                label: "compute_palette_pipe".to_owned(),
                shader: compute_shader,
                entry_point: "cs_fill_palette".to_owned(),
                bind_group_layouts: vec![compute_bgl],
            })
            .unwrap();
        compute_resources = Some((storage_buf, compute_bg, compute_pipe));
    } else {
        let palette = cpu_palette_uniform();
        gpu.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&palette))
            .unwrap();
    }

    let mut encoder = gpu.create_encoder("dual_tier_proof");
    if let Some((storage_buf, compute_bg, compute_pipe)) = compute_resources {
        encoder
            .compute_pass(gpu, "compute_palette", |cpass| {
                cpass.set_pipeline(compute_pipe)?;
                cpass.set_bind_group(0, compute_bg)?;
                cpass.dispatch(1, 1, 1)
            })
            .unwrap();
        encoder
            .copy_buffer_to_buffer(gpu, storage_buf, 0, uniform_buf, 0, palette_size)
            .unwrap();
    }

    let opaque_index_count = u32::try_from(opaque_indices.len()).unwrap();
    let blend_index_count = u32::try_from(blend_indices.len()).unwrap();
    encoder
        .render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "scene_raster".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    scene_color,
                    ClearColor::from_rgba8(
                        CLEAR_RGBA[0],
                        CLEAR_RGBA[1],
                        CLEAR_RGBA[2],
                        CLEAR_RGBA[3],
                    ),
                )],
                depth_attachment: Some(DepthAttachment::clear(scene_depth, 1.0)),
            },
            |rpass| {
                rpass.set_pipeline(opaque_pipe)?;
                rpass.set_bind_group(0, scene_bg)?;
                rpass.set_vertex_buffer(0, opaque_vb)?;
                rpass.set_index_buffer(opaque_ib, IndexFormat::Uint16)?;
                rpass.draw_indexed(0..opaque_index_count, 0, 0..1);

                rpass.set_pipeline(blend_pipe)?;
                rpass.set_bind_group(0, scene_bg)?;
                rpass.set_vertex_buffer(0, blend_vb)?;
                rpass.set_index_buffer(blend_ib, IndexFormat::Uint16)?;
                rpass.draw_indexed(0..blend_index_count, 0, 0..1);
                Ok(())
            },
        )
        .unwrap();

    if run_post {
        encoder
            .render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "post_tint".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        post_color,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |rpass| {
                    rpass.set_pipeline(post_pipe)?;
                    rpass.set_bind_group(0, post_bg)?;
                    rpass.draw(0..3, 0..1);
                    Ok(())
                },
            )
            .unwrap();
    }

    gpu.submit(encoder);
    let output_tex = if run_post { post_color } else { scene_color };
    let pixels = gpu.readback_rgba8(output_tex).unwrap();
    (pixels, used_compute)
}

fn pixel_at(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let idx = usize::try_from((y * WIDTH + x) * 4).unwrap();
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn assert_rgba_near(label: &str, got: [u8; 4], expected: [u8; 4], tol: u8) {
    for ch in 0..4 {
        assert!(
            got[ch].abs_diff(expected[ch]) <= tol,
            "{label}: channel {ch} got {got:?}, expected {expected:?} (tol {tol})"
        );
    }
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
fn renders_real_scene_and_matches_between_modern_compute_and_tier0_fallback() {
    let mut gpu = require_gpu(
        "renders_real_scene_and_matches_between_modern_compute_and_tier0_fallback",
        &NegotiationPolicy::default(),
    );
    println!("{}", gpu.diagnostic_report());

    // CI names the backend in PATINA_EXPECT_GPU_BACKEND and WGPU_BACKEND alike; pin its tier.
    let expected = expected_backend();
    match expected.as_deref() {
        Some("vulkan") => {
            assert_eq!(gpu.capabilities().backend, BackendKind::Vulkan);
            assert!(
                gpu.capabilities().tier >= GpuTier::Tier1WebGpuCore,
                "Vulkan must negotiate >= Tier1WebGpuCore, got {:?}",
                gpu.capabilities().tier
            );
            assert!(gpu.capabilities().has_compute);
            assert!(gpu.capabilities().has_storage_buffers);
        }
        Some("gl") => {
            assert_eq!(gpu.capabilities().backend, BackendKind::Gl);
            assert_eq!(gpu.capabilities().tier, GpuTier::Tier0WebGl2Compat);
            assert!(!gpu.capabilities().has_compute);
            assert!(!gpu.capabilities().has_storage_buffers);
        }
        other => println!(
            "tier pin skipped: no pinned tier for expected backend {other:?} (pinned: vulkan, gl)"
        ),
    }

    let (base_pixels, used_compute) = render_dual_tier_scene(&mut gpu, false);
    assert_eq!(
        base_pixels.len(),
        usize::try_from(WIDTH * HEIGHT * 4).unwrap()
    );
    assert_eq!(
        used_compute,
        gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers
    );

    // 1. Background clear border at (2, 2)
    assert_rgba_near("clear_corner", pixel_at(&base_pixels, 2, 2), CLEAR_RGBA, 0);
    // 2. Top-left coral quad at (32, 32)
    assert_rgba_near(
        "top_left_coral",
        pixel_at(&base_pixels, 32, 32),
        CORAL_RGBA,
        1,
    );
    // 3. Top-right 2x2 checker texture: (86, 28) is top-left texel (emerald), (106, 28) is top-right texel (gold)
    assert_rgba_near(
        "top_right_tex_emerald",
        pixel_at(&base_pixels, 86, 28),
        TEX_EMERALD,
        1,
    );
    assert_rgba_near(
        "top_right_tex_gold",
        pixel_at(&base_pixels, 106, 28),
        TEX_GOLD,
        1,
    );
    // 4. Bottom-left depth occlusion:
    //    - (32, 96) is inside near cyan (z=0.25) AND overlapped by later-drawn far orange (z=0.75) -> MUST stay cyan!
    assert_rgba_near(
        "depth_overlap_near_cyan_wins",
        pixel_at(&base_pixels, 32, 96),
        CYAN_RGBA,
        1,
    );
    //    - (52, 96) is inside far orange (z=0.75) outside cyan -> MUST be orange!
    assert_rgba_near(
        "depth_far_orange_visible",
        pixel_at(&base_pixels, 52, 96),
        ORANGE_RGBA,
        1,
    );
    // 5. Bottom-right alpha-blended gold (alpha 128/255 ~ 0.502) over slate CLEAR_RGBA:
    let expected_blend = [
        ((f32::from(GOLD_ALPHA_RGBA[0]) * (128.0 / 255.0)
            + f32::from(CLEAR_RGBA[0]) * (127.0 / 255.0))
            .round()) as u8,
        ((f32::from(GOLD_ALPHA_RGBA[1]) * (128.0 / 255.0)
            + f32::from(CLEAR_RGBA[1]) * (127.0 / 255.0))
            .round()) as u8,
        ((f32::from(GOLD_ALPHA_RGBA[2]) * (128.0 / 255.0)
            + f32::from(CLEAR_RGBA[2]) * (127.0 / 255.0))
            .round()) as u8,
        255,
    ];
    assert_rgba_near(
        "bottom_right_alpha_blend",
        pixel_at(&base_pixels, 96, 96),
        expected_blend,
        2,
    );

    // 6. Optional declared post pass toggles visibly (+16 R, +8 G, 0 B)
    let (post_pixels, _) = render_dual_tier_scene(&mut gpu, true);
    let post_corner = pixel_at(&post_pixels, 2, 2);
    assert_rgba_near(
        "post_tint_applied",
        post_corner,
        [CLEAR_RGBA[0] + 16, CLEAR_RGBA[1] + 8, CLEAR_RGBA[2], 255],
        1,
    );

    // 7. Cross-tier parity check: force Tier0WebGl2Compat on the same machine and verify
    //    that the raster-only CPU fallback produces identical pixels to the modern compute path!
    if used_compute {
        let mut fallback_gpu = require_gpu(
            "renders_real_scene_and_matches_between_modern_compute_and_tier0_fallback tier0",
            &NegotiationPolicy {
                force_tier0_compat: true,
                ..NegotiationPolicy::default()
            },
        );
        assert_eq!(fallback_gpu.capabilities().tier, GpuTier::Tier0WebGl2Compat);
        assert!(!fallback_gpu.capabilities().has_compute);

        let (fallback_pixels, fallback_used_compute) =
            render_dual_tier_scene(&mut fallback_gpu, false);
        assert!(!fallback_used_compute);
        let max_channel_diff = base_pixels
            .iter()
            .zip(fallback_pixels.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_channel_diff <= 1,
            "Tier1+ compute path and Tier0WebGl2Compat fallback diverged by max channel diff {max_channel_diff}"
        );
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU proof"
)]
fn stale_handles_and_tier0_compute_rejection_fail_safely_without_panicking() {
    let mut gpu = require_gpu(
        "stale_handles_and_tier0_compute_rejection_fail_safely_without_panicking tier0",
        &NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        },
    );

    // Attempting to allocate a STORAGE buffer on Tier0 must return structured UnsupportedCapability.
    let storage_err = gpu
        .create_buffer(&BufferDesc {
            label: "forbidden_storage".to_owned(),
            size_bytes: 64,
            usage: BufferUsage::STORAGE,
        })
        .unwrap_err();
    assert!(matches!(
        storage_err,
        GpuError::UnsupportedCapability {
            capability: "storage_buffers",
            active_tier: GpuTier::Tier0WebGl2Compat,
            ..
        }
    ));

    // Attempting an oversized buffer > max_buffer_size_bytes must return SizeOutOfBounds cleanly.
    let huge = gpu
        .capabilities()
        .max_buffer_size_bytes
        .saturating_add(4096);
    let oob_err = gpu
        .create_buffer(&BufferDesc {
            label: "too_large".to_owned(),
            size_bytes: huge,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })
        .unwrap_err();
    assert!(matches!(oob_err, GpuError::SizeOutOfBounds { .. }));

    // Destroying a buffer invalidates all copies of that handle.
    let handle = gpu
        .create_buffer(&BufferDesc {
            label: "ephemeral".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })
        .unwrap();
    gpu.destroy_buffer(handle).unwrap();
    let stale_err = gpu.write_buffer(handle, 0, &[0u8; 16]).unwrap_err();
    assert!(matches!(
        stale_err,
        GpuError::InvalidHandle { kind: "buffer", .. }
    ));
}

#[test]
fn captured_image_png_multi_block_roundtrip_and_sha256_parity() {
    use engine_gpu::{CapturedImageRgba8, sha256_hex};

    // 192 x 128 x 4 = 98,304 bytes (> 65,535 B -> exercises multi-block RFC 1951 stored DEFLATE + Adler-32 + CRC-32).
    let (w, h) = (192_u32, 128_u32);
    let mut raw = Vec::with_capacity(usize::try_from(w * h * 4).unwrap());
    for y in 0..h {
        for x in 0..w {
            raw.push(u8::try_from((x * 3 + y) & 0xff).unwrap());
            raw.push(u8::try_from((x + y * 5) & 0xff).unwrap());
            raw.push(u8::try_from((x ^ y) & 0xff).unwrap());
            raw.push(255_u8.wrapping_sub(u8::try_from((x + y) & 0x3f).unwrap()));
        }
    }
    let img = CapturedImageRgba8::new(w, h, raw.clone()).unwrap();
    let digest_a = img.sha256_hex();
    assert_eq!(digest_a.len(), 64);

    let png_bytes = img.encode_png_rgba8().unwrap();
    let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
    let mut reader = decoder
        .read_info()
        .expect("RFC 2083 PNG header must decode");
    let mut decoded_buf = vec![0_u8; reader.output_buffer_size().unwrap()];
    let info = reader
        .next_frame(&mut decoded_buf)
        .expect("RFC 1950/1951 multi-block PNG IDAT must decode");
    assert_eq!(info.width, w);
    assert_eq!(info.height, h);
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    assert_eq!(&decoded_buf[..info.buffer_size()], raw.as_slice());

    let roundtrip_img =
        CapturedImageRgba8::new(w, h, decoded_buf[..info.buffer_size()].to_vec()).unwrap();
    assert_eq!(roundtrip_img.sha256_hex(), digest_a);

    let cropped = img.crop(17, 29, 31, 19).unwrap();
    assert_eq!(cropped.width, 31);
    assert_eq!(cropped.height, 19);
    assert_eq!(cropped.pixel_rgba8(0, 0), img.pixel_rgba8(17, 29));
    assert_eq!(cropped.pixel_rgba8(30, 18), img.pixel_rgba8(47, 47));
    assert_ne!(sha256_hex(&png_bytes), digest_a);
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU proof"
)]
fn live_capture_ring_subrect_bgra_swizzle_fifo_and_debug_pause_gate() {
    use engine_gpu::{CaptureFrameTag, CaptureRing};

    let mut gpu = require_gpu(
        "live_capture_ring_subrect_bgra_swizzle_fifo_and_debug_pause_gate",
        &NegotiationPolicy::default(),
    );
    let baseline = gpu.resource_stats();

    let mut ring = CaptureRing::new(3);
    assert_eq!(ring.slot_count(), 3);
    assert_eq!(
        ring.allocated_buffer_count(),
        0,
        "CaptureRing must allocate zero GPU buffers until first capture"
    );

    let (tw, th) = (16_u32, 16_u32);
    let mut rgba_src = Vec::with_capacity(16 * 16 * 4);
    let mut bgra_src = Vec::with_capacity(16 * 16 * 4);
    for y in 0..th {
        for x in 0..tw {
            let r = u8::try_from(10 + x * 12).unwrap();
            let g = u8::try_from(20 + y * 10).unwrap();
            let b = u8::try_from(200 - x * 5 - y * 3).unwrap();
            let a = 255_u8;
            rgba_src.extend_from_slice(&[r, g, b, a]);
            bgra_src.extend_from_slice(&[b, g, r, a]);
        }
    }

    let rgba_tex = gpu
        .create_texture(&TextureDesc {
            label: "capture_test_rgba8".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    let bgra_tex = gpu
        .create_texture(&TextureDesc {
            label: "capture_test_bgra8".to_owned(),
            width: tw,
            height: th,
            format: TextureFormat::Bgra8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })
        .unwrap();
    gpu.write_texture_2d(rgba_tex, &rgba_src).unwrap();
    gpu.write_texture_2d(bgra_tex, &bgra_src).unwrap();

    // 1. Canonical full & sub-rectangle readbacks must swizzle Bgra8Unorm to match Rgba8Unorm bit-for-bit!
    let full_rgba = gpu.readback_rgba8_canonical(rgba_tex, 0).unwrap();
    let full_bgra = gpu.readback_rgba8_canonical(bgra_tex, 0).unwrap();
    assert_eq!(full_rgba, full_bgra);
    assert_eq!(full_rgba.sha256_hex(), full_bgra.sha256_hex());

    let sub_rgba = gpu
        .readback_rgba8_canonical_region(rgba_tex, 0, [4, 5], [7, 6])
        .unwrap();
    let sub_bgra = gpu
        .readback_rgba8_canonical_region(bgra_tex, 0, [4, 5], [7, 6])
        .unwrap();
    assert_eq!(sub_rgba, sub_bgra);
    assert_eq!(sub_rgba, full_rgba.crop(4, 5, 7, 6).unwrap());

    // 2. Explicit `FrameEncoder::copy_texture_region_to_buffer` sub-rect copy into a 256-byte row-aligned buffer.
    let dst_buf = gpu
        .create_buffer(&BufferDesc {
            label: "subrect_copy_dst".to_owned(),
            size_bytes: 256 * 4,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        })
        .unwrap();
    let mut copy_enc = gpu.create_encoder("subrect_copy_enc");
    copy_enc
        .copy_texture_region_to_buffer(&gpu, rgba_tex, 0, [2, 3], [3, 4], dst_buf, 0, 256)
        .unwrap();
    gpu.try_submit(copy_enc).unwrap();
    let raw_buf = gpu.readback_buffer(dst_buf).unwrap();
    assert_eq!(
        &raw_buf[0..4],
        full_rgba.pixel_rgba8(2, 3).unwrap().as_slice()
    );
    assert_eq!(
        &raw_buf[256..260],
        full_rgba.pixel_rgba8(2, 4).unwrap().as_slice()
    );

    // 3. 3-slot `CaptureRing`: FIFO drain order, full-ring non-stalling `Ok(false)`, and `DebugPause` freeze gate!
    let mut enc = gpu.create_encoder("capture_ring_batch");
    for (i, (tex, orig)) in [
        (rgba_tex, [0_u32, 0_u32]),
        (bgra_tex, [3, 4]),
        (rgba_tex, [8, 9]),
    ]
    .into_iter()
    .enumerate()
    {
        let idx_u64 = u64::try_from(i).unwrap();
        let ok = ring
            .enqueue_capture(
                &mut gpu,
                &mut enc,
                tex,
                0,
                CaptureFrameTag {
                    frame_index: 10 + idx_u64,
                    sim_tick: 100 + idx_u64,
                    origin: orig,
                    size: [5, 4],
                },
            )
            .unwrap();
        assert!(ok, "slot {i} must accept capture");
    }
    assert_eq!(ring.allocated_buffer_count(), 3);
    // 4th enqueue while all 3 slots are occupied returns `Ok(false)` without stalling.
    assert!(
        !ring
            .enqueue_capture(
                &mut gpu,
                &mut enc,
                rgba_tex,
                0,
                CaptureFrameTag {
                    frame_index: 13,
                    sim_tick: 103,
                    origin: [0, 0],
                    size: [5, 4],
                },
            )
            .unwrap()
    );
    gpu.try_submit(enc).unwrap();

    let drained = ring.flush_ready_blocking(&gpu).unwrap();
    assert_eq!(drained.len(), 3);
    assert_eq!(drained[0].tag.frame_index, 10);
    assert_eq!(drained[1].tag.frame_index, 11);
    assert_eq!(drained[2].tag.frame_index, 12);
    assert_eq!(drained[0].image, full_rgba.crop(0, 0, 5, 4).unwrap());
    assert_eq!(drained[1].image, full_rgba.crop(3, 4, 5, 4).unwrap());
    assert_eq!(drained[2].image, full_rgba.crop(8, 9, 5, 4).unwrap());

    // `DebugPause` freeze gate rejects new enqueues cleanly.
    ring.set_frozen(true);
    assert!(ring.is_frozen());
    let mut frozen_enc = gpu.create_encoder("frozen_capture_enc");
    assert!(
        !ring
            .enqueue_capture(
                &mut gpu,
                &mut frozen_enc,
                rgba_tex,
                0,
                CaptureFrameTag {
                    frame_index: 20,
                    sim_tick: 200,
                    origin: [0, 0],
                    size: [4, 4],
                },
            )
            .unwrap()
    );
    gpu.try_submit(frozen_enc).unwrap();

    ring.destroy(&mut gpu);
    assert_eq!(ring.allocated_buffer_count(), 0);
    gpu.destroy_buffer(dst_buf).unwrap();
    gpu.destroy_texture(bgra_tex).unwrap();
    gpu.destroy_texture(rgba_tex).unwrap();
    assert_eq!(gpu.resource_stats(), baseline);
}
