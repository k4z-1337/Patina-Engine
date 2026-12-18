//! Live GPU proof for:
//! 1. Logical `TextureTable` across all three physical lowerings (`CompatBatched`,
//!    `WebGpuBounded`, and `NativeBindingArray` where supported): reserved error slot 0,
//!    deferred slot retirement, capacity exhaustion, hot texture replacement behind unchanged
//!    handles, and bit-identical golden pixels across all 3 lowerings!
//! 2. Device-loss detection + handle-preserving `recreate_device_blocking()` rebuilding all
//!    buffers, textures, samplers, shaders, bind groups, and pipelines behind unchanged handles,
//!    producing bit-identical frames before and after simulated device loss.
#![cfg(not(target_family = "wasm"))]

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingKind,
    BindingResource, BlendMode, BufferUsage, ClearColor, ColorAttachment, ColorTargetState,
    CullMode, GpuDevice, GpuError, IndexFormat, NegotiationPolicy, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, ResourceTableMode, ShaderDesc, ShaderStages, TextureDesc,
    TextureFormat, TextureSlotHandle, TextureTable, TextureTableDesc, TextureUsage,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 32;

const SLOT_RED: [u8; 4] = [232, 64, 64, 255];
const SLOT_GREEN: [u8; 4] = [48, 216, 96, 255];
const SLOT_BLUE: [u8; 4] = [48, 128, 240, 255];
const SLOT_REPLACED_YELLOW: [u8; 4] = [244, 224, 48, 255];
const ERR_MAGENTA: [u8; 4] = [255, 0, 255, 255];
const ERR_BLACK: [u8; 4] = [0, 0, 0, 255];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QuadVert {
    pos: [f32; 2],
    uv: [f32; 2],
    tex_index: u32,
}

/// Portable WGSL for `CompatBatched` and `WebGpuBounded` (one `texture_2d` per bind group).
const BOUNDED_TABLE_WGSL: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tex_index: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(v.pos, 0.0, 1.0);
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

/// Native modern WGSL for `NativeBindingArray` (`Tier3NativeModern` only!).
const NATIVE_ARRAY_TABLE_WGSL: &str = r#"
enable wgpu_binding_array;

@group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 8>;
@group(0) @binding(1) var samp: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tex_index: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_index: u32,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(v.pos, 0.0, 1.0);
    out.uv = v.uv;
    out.tex_index = v.tex_index;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(textures[in.tex_index], samp, in.uv);
}
"#;

fn make_solid_texture(
    gpu: &mut GpuDevice,
    label: &str,
    rgba: [u8; 4],
) -> engine_gpu::TextureHandle {
    let tex = gpu
        .create_texture(&TextureDesc {
            label: label.to_owned(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })
        .unwrap();
    let mut bytes = Vec::with_capacity(16);
    for _ in 0..4 {
        bytes.extend_from_slice(&rgba);
    }
    gpu.write_texture_2d(tex, &bytes).unwrap();
    tex
}

fn quad_verts_for_strip(slot_idx: u32, x0: f32, x1: f32) -> ([QuadVert; 4], [u16; 6]) {
    (
        [
            QuadVert {
                pos: [x0, -1.0],
                uv: [0.0, 1.0],
                tex_index: slot_idx,
            },
            QuadVert {
                pos: [x1, -1.0],
                uv: [1.0, 1.0],
                tex_index: slot_idx,
            },
            QuadVert {
                pos: [x1, 1.0],
                uv: [1.0, 0.0],
                tex_index: slot_idx,
            },
            QuadVert {
                pos: [x0, 1.0],
                uv: [0.0, 0.0],
                tex_index: slot_idx,
            },
        ],
        [0, 1, 2, 0, 2, 3],
    )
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

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = usize::try_from((y * width + x) * 4).unwrap();
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn render_three_slots(
    gpu: &mut GpuDevice,
    table: &TextureTable,
    slots: [TextureSlotHandle; 3],
) -> Vec<u8> {
    let wgsl = match table.mode() {
        ResourceTableMode::NativeBindingArray => NATIVE_ARRAY_TABLE_WGSL,
        ResourceTableMode::CompatBatched | ResourceTableMode::WebGpuBounded => BOUNDED_TABLE_WGSL,
        _ => unreachable!(),
    };
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: format!("table_shader_{:?}", table.mode()),
            wgsl: wgsl.to_owned(),
        })
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "table_target".to_owned(),
            width: WIDTH,
            height: HEIGHT,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();

    let vlayout = VertexBufferLayout {
        array_stride: u64::try_from(std::mem::size_of::<QuadVert>()).unwrap(),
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
                format: VertexFormat::Float32x2,
            },
            VertexAttribute {
                offset: 16,
                shader_location: 2,
                format: VertexFormat::Uint32,
            },
        ],
    };
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "table_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![table.bind_group_layout()],
            vertex_buffers: vec![vlayout],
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

    let strips = [
        (-1.0f32, -1.0 / 3.0),
        (-1.0 / 3.0, 1.0 / 3.0),
        (1.0 / 3.0, 1.0),
    ];
    let mut draw_items = Vec::new();
    for (slot_handle, (x0, x1)) in slots.into_iter().zip(strips) {
        let resolved = table.resolve_or_error(slot_handle);
        let (verts, indices) = quad_verts_for_strip(resolved.shader_index, x0, x1);
        let vb = gpu
            .create_buffer_init(
                "strip_vb",
                BufferUsage::VERTEX,
                bytemuck::cast_slice(&verts),
            )
            .unwrap();
        let ib = gpu
            .create_buffer_init(
                "strip_ib",
                BufferUsage::INDEX,
                bytemuck::cast_slice(&indices),
            )
            .unwrap();
        draw_items.push((resolved.bind_group, vb, ib));
    }

    let mut enc = gpu.create_encoder("texture_table_draw");
    enc.render_pass(
        gpu,
        None,
        &RenderPassDesc {
            label: "table_pass".to_owned(),
            color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
            depth_attachment: None,
        },
        |pass| {
            pass.set_pipeline(pipe)?;
            for &(bg, vb, ib) in &draw_items {
                pass.set_bind_group(0, bg)?;
                pass.set_vertex_buffer(0, vb)?;
                pass.set_index_buffer(ib, IndexFormat::Uint16)?;
                pass.draw_indexed(0..6, 0, 0..1);
            }
            Ok(())
        },
    )
    .unwrap();
    gpu.submit(enc);
    gpu.readback_rgba8(target).unwrap()
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU resource table proof"
)]
fn texture_table_lowerings_match_pixels_and_enforce_error_slot_retirement_and_hot_replace() {
    let Some(mut gpu) = gpu_or_skip(
        "texture_table_lowerings_match_pixels_and_enforce_error_slot_retirement_and_hot_replace",
        &NegotiationPolicy::default(),
    ) else {
        return;
    };

    let red_tex = make_solid_texture(&mut gpu, "red", SLOT_RED);
    let green_tex = make_solid_texture(&mut gpu, "green", SLOT_GREEN);
    let blue_tex = make_solid_texture(&mut gpu, "blue", SLOT_BLUE);
    let yellow_tex = make_solid_texture(&mut gpu, "yellow", SLOT_REPLACED_YELLOW);

    let mut modes = vec![
        ResourceTableMode::CompatBatched,
        ResourceTableMode::WebGpuBounded,
    ];
    // Capability ruling R3 (hub #4409, option (a)): binding arrays are required on the
    // expected vulkan run (CI pins Mesa lavapipe); elsewhere their absence must be refused.
    let caps = gpu.capabilities().clone();
    if caps.has_texture_binding_arrays {
        modes.push(ResourceTableMode::NativeBindingArray);
    } else {
        let expected = expected_backend();
        assert!(
            expected.as_deref() != Some("vulkan"),
            "[gpu_required] texture table lowerings: expected capability texture_binding_arrays \
             on the vulkan run, got it unsupported (tier {}, backend {:?}, adapter {:?}, \
             fallback_reason {:?}; max_binding_array_elements={} is the value engine_gpu reports \
             whenever binding arrays are unavailable, not the adapter's limit). Fix: check the \
             Vulkan ICD is lavapipe (VK_ICD_FILENAMES); diagnostic report:\n{}",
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
        let refused = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: "proof_native_refused".to_owned(),
                max_slots: 8,
                retirement_frames: 2,
                force_mode: Some(ResourceTableMode::NativeBindingArray),
                ..TextureTableDesc::default()
            },
        );
        match refused {
            Err(GpuError::UnsupportedCapability {
                capability: "texture_binding_arrays",
                ..
            }) => {}
            Err(other) => panic!(
                "[capability_refusal] texture table lowerings: expected \
                 Err(GpuError::UnsupportedCapability {{ capability: \"texture_binding_arrays\", .. }}) \
                 from a forced NativeBindingArray table on {:?}, got Err({other}). Fix: \
                 TextureTable::new must refuse the mode before creating resources",
                caps.backend
            ),
            Ok(_) => panic!(
                "[capability_refusal] texture table lowerings: expected \
                 Err(GpuError::UnsupportedCapability {{ capability: \"texture_binding_arrays\", .. }}) \
                 from a forced NativeBindingArray table on {:?}, got Ok. Fix: \
                 TextureTable::new must refuse the mode when has_texture_binding_arrays is false",
                caps.backend
            ),
        }
    }

    let mut golden_baseline: Option<Vec<u8>> = None;
    for mode in modes {
        let mut table = TextureTable::new(
            &mut gpu,
            &TextureTableDesc {
                label: format!("proof_{mode:?}"),
                max_slots: 8,
                retirement_frames: 2,
                force_mode: Some(mode),
                ..TextureTableDesc::default()
            },
        )
        .unwrap();
        assert_eq!(table.mode(), mode);

        let s_red = table.insert(&mut gpu, red_tex).unwrap();
        let s_green = table.insert(&mut gpu, green_tex).unwrap();
        let s_blue = table.insert(&mut gpu, blue_tex).unwrap();
        assert_eq!(table.live_count(), 3);

        let pixels = render_three_slots(&mut gpu, &table, [s_red, s_green, s_blue]);
        assert_eq!(pixel_at(&pixels, WIDTH, 16, 16), SLOT_RED);
        assert_eq!(pixel_at(&pixels, WIDTH, 48, 16), SLOT_GREEN);
        assert_eq!(pixel_at(&pixels, WIDTH, 80, 16), SLOT_BLUE);

        if let Some(ref baseline) = golden_baseline {
            assert_eq!(
                &pixels, baseline,
                "lowering {mode:?} diverged from baseline golden pixels"
            );
        } else {
            golden_baseline = Some(pixels);
        }

        // Hot-replace green slot with yellow behind the EXACT SAME handle!
        table.replace(&mut gpu, s_green, yellow_tex).unwrap();
        let replaced = render_three_slots(&mut gpu, &table, [s_red, s_green, s_blue]);
        assert_eq!(pixel_at(&replaced, WIDTH, 48, 16), SLOT_REPLACED_YELLOW);

        // Remove s_blue -> stale handle rejected, resolve_or_error renders reserved slot-0 error checker!
        table.remove(&mut gpu, s_blue).unwrap();
        assert!(matches!(
            table.resolve(s_blue),
            Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                ..
            })
        ));
        assert_eq!(table.pending_retired_count(), 1);
        let with_error = render_three_slots(&mut gpu, &table, [s_red, s_green, s_blue]);
        // Slot 2 (right third: x 64..96) draws 2x2 magenta/black error checkerboard:
        // top-left quarter of right strip (x=70, y=8) = magenta; top-right (x=88, y=8) = black.
        assert_eq!(pixel_at(&with_error, WIDTH, 70, 8), ERR_MAGENTA);
        assert_eq!(pixel_at(&with_error, WIDTH, 88, 8), ERR_BLACK);

        // Deferred retirement: slot is NOT reclaimed on frame 1, IS reclaimed on frame 2.
        assert_eq!(table.begin_frame(&mut gpu).unwrap(), 0);
        assert_eq!(table.pending_retired_count(), 1);
        assert_eq!(table.begin_frame(&mut gpu).unwrap(), 1);
        assert_eq!(table.pending_retired_count(), 0);

        // Fill remaining capacity and verify PoolExhausted cleanly.
        let mut filler = Vec::new();
        while table.live_count() < table.max_slots() - 1 {
            filler.push(table.insert(&mut gpu, red_tex).unwrap());
        }
        assert!(matches!(
            table.insert(&mut gpu, red_tex),
            Err(GpuError::PoolExhausted {
                kind: "texture_table",
                ..
            })
        ));
        let _ = filler;
    }
}

#[test]
#[cfg_attr(
    not(engine_gpu_tests),
    ignore = "set ENGINE_GPU_TESTS=1 to run live GPU device-loss recovery proof"
)]
fn simulated_device_loss_rebuilds_all_resources_behind_unchanged_handles() {
    let Some(mut gpu) = gpu_or_skip(
        "simulated_device_loss_rebuilds_all_resources_behind_unchanged_handles",
        &NegotiationPolicy::default(),
    ) else {
        return;
    };

    let tex = make_solid_texture(&mut gpu, "recoverable_tex", SLOT_GREEN);
    let sampler = gpu
        .create_sampler(&engine_gpu::SamplerDesc::default())
        .unwrap();
    let bgl = gpu
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: "rec_bgl".to_owned(),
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
            label: "rec_bg".to_owned(),
            layout: bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(sampler),
                },
            ],
        })
        .unwrap();
    let shader = gpu
        .create_shader(&ShaderDesc {
            label: "rec_shader".to_owned(),
            wgsl: BOUNDED_TABLE_WGSL.to_owned(),
        })
        .unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "rec_target".to_owned(),
            width: 32,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
        .unwrap();
    let (verts, indices) = quad_verts_for_strip(0, -1.0, 1.0);
    let vb = gpu
        .create_buffer_init("rec_vb", BufferUsage::VERTEX, bytemuck::cast_slice(&verts))
        .unwrap();
    let ib = gpu
        .create_buffer_init("rec_ib", BufferUsage::INDEX, bytemuck::cast_slice(&indices))
        .unwrap();
    let pipe = gpu
        .create_render_pipeline(&RenderPipelineDesc {
            label: "rec_pipe".to_owned(),
            shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![bgl],
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<QuadVert>()).unwrap(),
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
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 2,
                        format: VertexFormat::Uint32,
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

    assert!(gpu.retained_cpu_bytes() > 0);

    let render_once = |gpu: &GpuDevice| -> Vec<u8> {
        let mut enc = gpu.create_encoder("rec_draw");
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "rec_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(target, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |pass| {
                pass.set_pipeline(pipe)?;
                pass.set_bind_group(0, bg)?;
                pass.set_vertex_buffer(0, vb)?;
                pass.set_index_buffer(ib, IndexFormat::Uint16)?;
                pass.draw_indexed(0..6, 0, 0..1);
                Ok(())
            },
        )
        .unwrap();
        gpu.try_submit(enc).unwrap();
        gpu.readback_rgba8(target).unwrap()
    };

    // Frame 1 before loss.
    let before = render_once(&gpu);
    assert_eq!(pixel_at(&before, 32, 16, 16), SLOT_GREEN);

    // Simulate device loss: try_submit MUST reject cleanly without panicking.
    gpu.simulate_device_loss();
    assert!(gpu.is_device_lost());
    let lost_enc = gpu.create_encoder("should_reject");
    assert!(matches!(
        gpu.try_submit(lost_enc),
        Err(GpuError::DeviceLost { .. })
    ));

    // Recover behind the exact same handles!
    let report = gpu.recreate_device_blocking().unwrap();
    assert!(!gpu.is_device_lost());
    assert_eq!(report.recovery_epoch, 1);
    assert_eq!(report.recreated_buffers, 2);
    assert_eq!(report.restored_buffer_uploads, 2);
    assert_eq!(report.recreated_textures, 2);
    assert_eq!(report.restored_texture_uploads, 1);
    assert_eq!(report.recreated_bind_groups, 1);
    assert_eq!(report.recreated_render_pipelines, 1);

    // Frame 2 using the EXACT SAME UNCHANGED HANDLES must match bit-for-bit!
    let after = render_once(&gpu);
    assert_eq!(after, before);

    // Dropping retained CPU texture copy reduces retained_cpu_bytes cleanly.
    let freed = gpu.drop_retained_texture_copy(tex).unwrap();
    assert_eq!(freed, 16);
}
