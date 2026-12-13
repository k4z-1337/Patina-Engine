//! Phase-12 ([`crate::RenderPhase2d::DebugOverlay`]) GPU diagnostics HUD overlay pass
//! ([`DiagnosticsHudOverlay2d`]) built on [`engine_gpu::diagnostics_hud_panel_rgba8`]
//! (`ADR-0011` `S1` clean-capture compliant, `#![forbid(unsafe_code)]`, pointer-width clean,
//! zero GPU allocations when unused or omitted on clean captures).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferDesc, BufferHandle,
    BufferUsage, ColorAttachment, ColorTarget, ColorTargetState, CullMode, DynamicBufferRing,
    FrameBudgetPolicy, FrameEncoder, GpuDevice, GpuDiagnosticsSnapshot, GpuError, HudOverlaySpec,
    LoadOp, PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, RenderPipelineHandle,
    ShaderDesc, ShaderHandle, ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle,
    TextureUsage, diagnostics_hud_panel_rgba8,
};

use crate::look_passes2d::OverlayPass2d;

/// 32-byte uniform block for [`DIAGNOSTICS_HUD_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DiagnosticsHudUniform2d {
    /// Physical output target dimensions `[width, height]` in pixels.
    pub target_size_px: [f32; 2],
    /// Top-left HUD panel anchor `[x, y]` in physical target pixels.
    pub anchor_px: [f32; 2],
    /// Physical HUD panel dimensions `[panel_w, panel_h]` in pixels.
    pub panel_size_px: [f32; 2],
    /// Explicit 16-byte struct alignment padding.
    pub _pad: [f32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<DiagnosticsHudUniform2d>() == 32);
};

/// `ShaderTier::WebGl2Compat` (`#version 300 es`) textured HUD panel overlay shader (`textureLoad`
/// nearest-texel fetch, zero samplers, dedicated `fs_hud_linear` and `fs_hud_srgb_target` entry points).
pub const DIAGNOSTICS_HUD_2D_WGSL: &str = r#"
struct DiagnosticsHudUniform2d {
    target_size_px: vec2<f32>,
    anchor_px: vec2<f32>,
    panel_size_px: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> hud_u: DiagnosticsHudUniform2d;
@group(0) @binding(1) var hud_tex: texture_2d<f32>;

struct HudVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
};

@vertex
fn vs_hud(@builtin(vertex_index) vid: u32) -> HudVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let target_wh = max(hud_u.target_size_px, vec2<f32>(1.0, 1.0));
    let px = hud_u.anchor_px + c * hud_u.panel_size_px;
    let ndc = vec2<f32>(
        (px.x / target_wh.x) * 2.0 - 1.0,
        1.0 - (px.y / target_wh.y) * 2.0,
    );
    var out: HudVsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_px = c * hud_u.panel_size_px;
    return out;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(c.r),
        srgb_to_linear_ch(c.g),
        srgb_to_linear_ch(c.b),
    );
}

@fragment
fn fs_hud_linear(in: HudVsOut) -> @location(0) vec4<f32> {
    let dims_i = max(vec2<i32>(textureDimensions(hud_tex)), vec2<i32>(1, 1));
    let texel = clamp(vec2<i32>(floor(in.local_px)), vec2<i32>(0, 0), dims_i - vec2<i32>(1, 1));
    let c = textureLoad(hud_tex, texel, 0);
    if (c.a <= 0.0) {
        discard;
    }
    return c;
}

@fragment
fn fs_hud_srgb_target(in: HudVsOut) -> @location(0) vec4<f32> {
    let dims_i = max(vec2<i32>(textureDimensions(hud_tex)), vec2<i32>(1, 1));
    let texel = clamp(vec2<i32>(floor(in.local_px)), vec2<i32>(0, 0), dims_i - vec2<i32>(1, 1));
    let c = textureLoad(hud_tex, texel, 0);
    if (c.a <= 0.0) {
        discard;
    }
    return vec4<f32>(srgb_to_linear(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0))), c.a);
}
"#;

#[derive(Debug, Clone)]
struct HudFrameData2d {
    snapshot: GpuDiagnosticsSnapshot,
    history_ns: Vec<u64>,
    budget: FrameBudgetPolicy,
    spec: HudOverlaySpec,
}

#[derive(Debug)]
struct HudGpuResources2d {
    ubo: BufferHandle,
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
    panel_tex: Option<(TextureHandle, [u32; 2])>,
    panel_bg: Option<BindGroupHandle>,
    retired_textures: Vec<TextureHandle>,
    retired_bgs: Vec<BindGroupHandle>,
}

/// Lazy Phase-12 ([`crate::RenderPhase2d::DebugOverlay`]) GPU diagnostics HUD overlay pass.
///
/// Allocates **zero** GPU buffers, textures, shaders, or pipelines until [`OverlayPass2d::encode_overlay`]
/// executes with active frame data (`ADR-0011` `S1` clean-capture runs with
/// `include_debug_overlay = false` incur zero GPU allocations and zero draws).
#[derive(Debug, Default)]
pub struct DiagnosticsHudOverlay2d {
    frame_data: Option<HudFrameData2d>,
    gpu_res: Option<HudGpuResources2d>,
}

impl DiagnosticsHudOverlay2d {
    /// Creates an unallocated [`DiagnosticsHudOverlay2d`] (`0` GPU resources until [`OverlayPass2d::encode_overlay`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the rolling diagnostics snapshot, frame-time sparkline history, budget policy, and
    /// placement spec rendered on subsequent [`OverlayPass2d::encode_overlay`] calls.
    pub fn set_frame_data(
        &mut self,
        snapshot: GpuDiagnosticsSnapshot,
        history_ns: Vec<u64>,
        budget: FrameBudgetPolicy,
        spec: HudOverlaySpec,
    ) {
        self.frame_data = Some(HudFrameData2d {
            snapshot,
            history_ns,
            budget,
            spec,
        });
    }

    /// Clears staged frame data so subsequent [`OverlayPass2d::encode_overlay`] calls become no-ops.
    pub fn clear_frame_data(&mut self) {
        self.frame_data = None;
    }

    /// Currently staged [`GpuDiagnosticsSnapshot`], if any.
    #[must_use]
    pub fn snapshot(&self) -> Option<&GpuDiagnosticsSnapshot> {
        self.frame_data.as_ref().map(|d| &d.snapshot)
    }

    /// Returns `true` once lazy GPU resources have been allocated by an active [`OverlayPass2d::encode_overlay`] call.
    #[must_use]
    pub const fn has_gpu_resources(&self) -> bool {
        self.gpu_res.is_some()
    }

    /// Validates [`DIAGNOSTICS_HUD_2D_WGSL`] against `ShaderTier::WebGl2Compat` (`#version 300 es`)
    /// when `naga-validate` is enabled.
    pub fn validate_webgl2_contract() -> Result<(), String> {
        #[cfg(feature = "naga-validate")]
        {
            use engine_gpu::{
                EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
            };
            validate_contract(&ShaderContract {
                name: "diagnostics_hud_2d_wgsl".to_owned(),
                tier: ShaderTier::WebGl2Compat,
                wgsl: DIAGNOSTICS_HUD_2D_WGSL.to_owned(),
                entry_points: vec![
                    EntryPointSpec::new(ShaderStage::Vertex, "vs_hud"),
                    EntryPointSpec::new(ShaderStage::Fragment, "fs_hud_linear"),
                    EntryPointSpec::new(ShaderStage::Fragment, "fs_hud_srgb_target"),
                ],
                ..ShaderContract::default()
            })
            .map(|_| ())
            .map_err(|e| e.to_string())
        }
        #[cfg(not(feature = "naga-validate"))]
        {
            Ok(())
        }
    }

    fn ensure_base_resources(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if self.gpu_res.is_some() {
            return Ok(());
        }
        let ubo = gpu.create_buffer(&BufferDesc {
            label: "diagnostics_hud_2d_ubo".to_owned(),
            size_bytes: u64::try_from(std::mem::size_of::<DiagnosticsHudUniform2d>()).unwrap_or(32),
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        let bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "diagnostics_hud_2d_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        }) {
            Ok(l) => l,
            Err(err) => {
                let _ = gpu.destroy_buffer(ubo);
                return Err(err);
            }
        };
        let shader = match gpu.create_shader(&ShaderDesc {
            label: "diagnostics_hud_2d_wgsl".to_owned(),
            wgsl: DIAGNOSTICS_HUD_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = gpu.destroy_buffer(ubo);
                return Err(err);
            }
        };
        self.gpu_res = Some(HudGpuResources2d {
            ubo,
            bgl,
            shader,
            pipelines: Vec::new(),
            panel_tex: None,
            panel_bg: None,
            retired_textures: Vec::new(),
            retired_bgs: Vec::new(),
        });
        Ok(())
    }

    /// Destroys all lazy GPU resources owned by this [`DiagnosticsHudOverlay2d`].
    pub fn destroy(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let Some(mut res) = self.gpu_res.take() else {
            return Ok(());
        };
        let mut first_err = None;
        for (_, pipe) in res.pipelines {
            if let Err(e) = gpu.destroy_render_pipeline(pipe)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        for bg in res.retired_bgs.drain(..) {
            if let Err(e) = gpu.destroy_bind_group(bg)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        if let Some(bg) = res.panel_bg.take()
            && let Err(e) = gpu.destroy_bind_group(bg)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        for tex in res.retired_textures.drain(..) {
            if let Err(e) = gpu.destroy_texture(tex)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        if let Some((tex, _)) = res.panel_tex.take()
            && let Err(e) = gpu.destroy_texture(tex)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Err(e) = gpu.destroy_shader(res.shader)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Err(e) = gpu.destroy_bind_group_layout(res.bgl)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Err(e) = gpu.destroy_buffer(res.ubo)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

impl OverlayPass2d for DiagnosticsHudOverlay2d {
    fn encode_overlay(
        &mut self,
        device: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        _ring: Option<&mut DynamicBufferRing>,
        output_target: TextureHandle,
        output_format: TextureFormat,
        output_size: [u32; 2],
    ) -> Result<u32, GpuError> {
        let Some(data) = self.frame_data.clone() else {
            return Ok(0);
        };
        if output_size[0] == 0
            || output_size[1] == 0
            || data.spec.anchor_px[0] >= output_size[0]
            || data.spec.anchor_px[1] >= output_size[1]
        {
            return Ok(0);
        }

        let panel =
            diagnostics_hud_panel_rgba8(&data.snapshot, &data.history_ns, &data.budget, &data.spec);
        if panel.width == 0 || panel.height == 0 {
            return Ok(0);
        }

        self.ensure_base_resources(device)?;
        let res = self.gpu_res.as_mut().ok_or(GpuError::InvalidDescriptor {
            field: "DiagnosticsHudOverlay2d::encode_overlay",
            detail: "base HUD GPU resources unexpectedly missing".to_owned(),
        })?;

        for old_bg in res.retired_bgs.drain(..) {
            let _ = device.destroy_bind_group(old_bg);
        }
        for old_tex in res.retired_textures.drain(..) {
            let _ = device.destroy_texture(old_tex);
        }

        let need_new_tex = match res.panel_tex {
            Some((_, sz)) => sz != [panel.width, panel.height],
            None => true,
        };
        if need_new_tex {
            let new_tex = device.create_texture(&TextureDesc {
                label: "diagnostics_hud_2d_panel_tex".to_owned(),
                width: panel.width,
                height: panel.height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            let new_bg = match device.create_bind_group(&BindGroupDesc {
                label: "diagnostics_hud_2d_panel_bg".to_owned(),
                layout: res.bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: res.ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(new_tex),
                    },
                ],
            }) {
                Ok(bg) => bg,
                Err(err) => {
                    let _ = device.destroy_texture(new_tex);
                    return Err(err);
                }
            };
            if let Some(prev_bg) = res.panel_bg.replace(new_bg) {
                res.retired_bgs.push(prev_bg);
            }
            if let Some((prev_tex, _)) = res
                .panel_tex
                .replace((new_tex, [panel.width, panel.height]))
            {
                res.retired_textures.push(prev_tex);
            }
        }

        let (panel_tex, _) = res.panel_tex.ok_or(GpuError::InvalidDescriptor {
            field: "DiagnosticsHudOverlay2d::panel_tex",
            detail: "HUD panel texture missing".to_owned(),
        })?;
        let panel_bg = res.panel_bg.ok_or(GpuError::InvalidDescriptor {
            field: "DiagnosticsHudOverlay2d::panel_bg",
            detail: "HUD panel bind group missing".to_owned(),
        })?;

        device.write_texture_2d(panel_tex, &panel.rgba8)?;

        #[allow(clippy::cast_precision_loss)]
        let ubo_val = DiagnosticsHudUniform2d {
            target_size_px: [output_size[0] as f32, output_size[1] as f32],
            anchor_px: [data.spec.anchor_px[0] as f32, data.spec.anchor_px[1] as f32],
            panel_size_px: [panel.width as f32, panel.height as f32],
            _pad: [0.0, 0.0],
        };
        device.write_buffer(res.ubo, 0, bytemuck::bytes_of(&ubo_val))?;

        let pipe = if let Some(&(_, p)) = res.pipelines.iter().find(|&&(f, _)| f == output_format) {
            p
        } else {
            let frag_entry = if output_format.is_srgb() {
                "fs_hud_srgb_target"
            } else {
                "fs_hud_linear"
            };
            let created = device.create_render_pipeline(&RenderPipelineDesc {
                label: format!("diagnostics_hud_2d_pipe_{output_format:?}"),
                shader: res.shader,
                vertex_entry: "vs_hud".to_owned(),
                fragment_entry: Some(frag_entry.to_owned()),
                bind_group_layouts: vec![res.bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: output_format,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            res.pipelines.push((output_format, created));
            created
        };

        let pass_desc = RenderPassDesc {
            label: "diagnostics_hud_overlay_2d".to_owned(),
            color_attachments: vec![ColorAttachment {
                target: ColorTarget::Texture(output_target),
                resolve_target: None,
                load: LoadOp::Load,
                store: StoreOp::Store,
            }],
            depth_attachment: None,
        };
        encoder.render_pass(device, None, &pass_desc, |pass| {
            pass.set_pipeline(pipe)?;
            pass.set_bind_group(0, panel_bg)?;
            pass.draw(0..6, 0..1);
            Ok(())
        })?;
        Ok(1)
    }
}
