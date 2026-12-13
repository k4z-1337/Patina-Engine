//! Encoder-native GPU 2D screen transition pass (`Transition2dPass`) executing built-in
//! [`ScreenTransition2d`] (`Fade`, `Wipe`, `Mosaic`, WCAG-gated `Flash`) and programmable
//! `Stage::Post*` custom transition materials on `scene_target` after `LightingAndGrade` and
//! strictly before `Composite`, `POST_STACK`, and `RenderPhase2d::Ui`
//! (`origin/main:engine_render::transitions` parity, `#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;

use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferRingDesc, BufferUsage,
    ColorAttachment, ColorTarget, ColorTargetState, CullMode, DynamicBufferRing, FrameEncoder,
    GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc, RenderPipelineDesc,
    RenderPipelineHandle, ShaderDesc, ShaderHandle, ShaderStages, StoreOp, TextureDesc,
    TextureFormat, TextureHandle, TextureUsage,
};
use engine_material::Parameter;
use serde::{Deserialize, Serialize};

use crate::look2d::{
    FlashLimiter2d, SCREEN_TRANSITION_2D_WGSL, ScreenTransition2d, TransitionKind2d,
    TransitionUniformGpu,
};
use crate::material2d::{MaterialLibrary2d, PostMaterialView2d};

/// Pre-composite 2D screen transition request executed in `RenderPhase2d::Transition`
/// on `scene_target` (pixel-art texel resolution, preserving letterbox bars and crisp native UI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionRequest2d {
    /// Built-in deterministic transition (`Fade`, `Wipe`, `Mosaic { block_px }`, or WCAG-gated `Flash`).
    BuiltIn {
        /// Deterministic transition state (`u64` nanosecond clock).
        transition: ScreenTransition2d,
        /// Monotonic presentation timestamp in nanoseconds for [`FlashLimiter2d`] (`<= 3` onsets/sec).
        now_ns: u64,
        /// Accessibility photosensitivity preference (`false` suppresses `Flash` transitions).
        flash_enabled: bool,
    },
    /// Authored `Stage::Post*` WGSL transition material registered in [`MaterialLibrary2d`].
    ///
    /// Receives `progress` in `PostMaterialView2d::progress` (`effect.extra[0].w`) and automatically
    /// populates uniform `"progress"` when the material declares a scalar `progress` parameter and
    /// `overrides` omits it.
    CustomMaterial {
        /// Registered material ID in [`MaterialLibrary2d`].
        material_id: String,
        /// Transition coverage/progress in `[0.0, 1.0]` (`<= 0.0` skips with zero GPU cost).
        progress: f32,
        /// Optional parameter overrides.
        #[serde(default)]
        overrides: BTreeMap<String, Parameter>,
    },
}

/// Lazy, ring-backed encoder-native executor for `RenderPhase2d::Transition`.
pub struct Transition2dPass {
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipeline: RenderPipelineHandle,
    ubo_ring: DynamicBufferRing,
    snapshot_tex: Option<(TextureHandle, [u32; 2])>,
    in_flight_bgs: [Vec<BindGroupHandle>; 3],
    in_flight_textures: [Vec<TextureHandle>; 3],
    frame_slot: usize,
    flash_limiter: FlashLimiter2d,
}

impl Transition2dPass {
    /// Compiles `SCREEN_TRANSITION_2D_WGSL` (`snapshot_tex` remains lazy until an active built-in
    /// transition executes).
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "transition_2d_bgl".to_owned(),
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
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let shader = match gpu.create_shader(&ShaderDesc {
            label: "transition_2d_shader".to_owned(),
            wgsl: SCREEN_TRANSITION_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_bind_group_layout(bgl);
                return Err(err);
            }
        };
        let pipeline = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "transition_2d_pipeline".to_owned(),
            shader,
            vertex_entry: "vs_transition".to_owned(),
            fragment_entry: Some("fs_transition".to_owned()),
            bind_group_layouts: vec![bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                return Err(err);
            }
        };
        let ubo_ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "transition_2d_ubo_ring".to_owned(),
                bytes_per_frame: 4096,
                frames_in_flight: 3,
                usage: BufferUsage::UNIFORM,
            },
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(pipeline);
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                return Err(err);
            }
        };

        Ok(Self {
            bgl,
            shader,
            pipeline,
            ubo_ring,
            snapshot_tex: None,
            in_flight_bgs: [Vec::new(), Vec::new(), Vec::new()],
            in_flight_textures: [Vec::new(), Vec::new(), Vec::new()],
            frame_slot: 0,
            flash_limiter: FlashLimiter2d::new(),
        })
    }

    /// Mutable access to the sliding-window WCAG [`FlashLimiter2d`].
    pub const fn flash_limiter_mut(&mut self) -> &mut FlashLimiter2d {
        &mut self.flash_limiter
    }

    /// Advances the dynamic uniform ring and reclaims retired transient bind groups.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        self.frame_slot = (self.frame_slot + 1) % 3;
        for bg in self.in_flight_bgs[self.frame_slot].drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
        for tex in self.in_flight_textures[self.frame_slot].drain(..) {
            let _ = gpu.destroy_texture(tex);
        }
        self.ubo_ring.begin_frame();
    }

    /// Releases the lazy scene-snapshot scratch texture when transitions are inactive
    /// (retiring it safely across 3 in-flight frames so open encoders remain valid).
    pub fn release_snapshot(&mut self, _gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((tex, _)) = self.snapshot_tex.take() {
            self.in_flight_textures[self.frame_slot].push(tex);
        }
        Ok(())
    }

    /// Returns `true` when the lazy scene-snapshot scratch texture is currently allocated.
    #[must_use]
    pub const fn has_snapshot(&self) -> bool {
        self.snapshot_tex.is_some()
    }

    fn ensure_snapshot(
        &mut self,
        gpu: &mut GpuDevice,
        size: [u32; 2],
    ) -> Result<TextureHandle, GpuError> {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if let Some((tex, sz)) = self.snapshot_tex
            && sz == [w, h]
        {
            return Ok(tex);
        }
        let tex = gpu.create_texture(&TextureDesc {
            label: "transition_2d_snapshot".to_owned(),
            width: w,
            height: h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Some((old_tex, _)) = self.snapshot_tex.replace((tex, [w, h])) {
            self.in_flight_textures[self.frame_slot].push(old_tex);
        }
        Ok(tex)
    }

    /// Encodes `request` onto `scene_target` (`[scene_w, scene_h]`, optional active inner `rect_px`
    /// excluding sub-texel margins if desired), returning `Ok(true)` iff GPU transition commands were
    /// recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        scene_target: TextureHandle,
        scene_size: [u32; 2],
        rect_px: Option<[u32; 4]>,
        reduced_motion: bool,
        request: &TransitionRequest2d,
        materials: Option<&mut MaterialLibrary2d>,
        mut view: PostMaterialView2d,
    ) -> Result<bool, GpuError> {
        let [sw, sh] = scene_size;
        if sw == 0 || sh == 0 {
            return Ok(false);
        }

        match request {
            TransitionRequest2d::BuiltIn {
                transition,
                now_ns,
                flash_enabled,
            } => {
                let cov = transition.coverage();
                if !cov.is_finite() || cov <= 0.0 {
                    if !matches!(transition.kind, TransitionKind2d::Flash) {
                        self.flash_limiter.interrupt();
                    }
                    return Ok(false);
                }
                if matches!(transition.kind, TransitionKind2d::Flash) {
                    let allow = !reduced_motion
                        && self
                            .flash_limiter
                            .allow(transition.id, cov, *now_ns, *flash_enabled);
                    if !allow {
                        return Ok(false);
                    }
                } else {
                    self.flash_limiter.interrupt();
                }

                let [rx, ry, rw, rh] = rect_px.unwrap_or([0, 0, sw, sh]);
                if rx >= sw || ry >= sh || rw == 0 || rh == 0 {
                    return Ok(false);
                }
                let cw = rw.min(sw - rx);
                let ch = rh.min(sh - ry);
                if cw == 0 || ch == 0 {
                    return Ok(false);
                }

                let (mode_f, block_f) = match transition.kind {
                    TransitionKind2d::Fade | TransitionKind2d::Flash => (0.0_f32, 1.0_f32),
                    TransitionKind2d::Wipe => (1.0_f32, 1.0_f32),
                    TransitionKind2d::Mosaic { block_px } => {
                        #[allow(clippy::cast_precision_loss)]
                        let bf = block_px.clamp(1, 1024) as f32;
                        (2.0_f32, bf)
                    }
                };
                let clean_c = transition.color_rgba.map(|c| {
                    if c.is_finite() {
                        c.clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                });
                #[allow(clippy::cast_precision_loss)]
                let u = TransitionUniformGpu {
                    color: clean_c,
                    mode_strength_block_pad: [mode_f, cov.clamp(0.0, 1.0), block_f, 0.0],
                    rect: [rx as f32, ry as f32, cw as f32, ch as f32],
                };
                let ubo_size =
                    u64::try_from(std::mem::size_of::<TransitionUniformGpu>()).unwrap_or(48);
                let slice = self.ubo_ring.write_pod(gpu, &u)?;
                let snap = self.ensure_snapshot(gpu, [sw, sh])?;
                let bg = gpu.create_bind_group(&BindGroupDesc {
                    label: "transition_2d_bg".to_owned(),
                    layout: self.bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: slice.buffer,
                                offset: slice.offset,
                                size: Some(ubo_size),
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(snap),
                        },
                    ],
                })?;
                self.in_flight_bgs[self.frame_slot].push(bg);

                enc.copy_texture_to_texture_mip(gpu, scene_target, 0, snap, 0, sw, sh)?;
                let pipe = self.pipeline;
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "transition_2d_pass".to_owned(),
                        color_attachments: vec![ColorAttachment {
                            target: ColorTarget::Texture(scene_target),
                            resolve_target: None,
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }],
                        depth_attachment: None,
                    },
                    |rp| {
                        rp.set_scissor_rect(rx, ry, cw, ch);
                        rp.set_pipeline(pipe)?;
                        rp.set_bind_group(0, bg)?;
                        rp.draw(0..3, 0..1);
                        Ok(())
                    },
                )?;
                Ok(true)
            }
            TransitionRequest2d::CustomMaterial {
                material_id,
                progress,
                overrides,
            } => {
                self.flash_limiter.interrupt();
                if !progress.is_finite() || *progress <= 0.0 {
                    return Ok(false);
                }
                let Some(lib) = materials else {
                    return Err(GpuError::InvalidDescriptor {
                        field: "TransitionRequest2d::CustomMaterial",
                        detail: format!(
                            "custom transition material `{material_id}` requires a MaterialLibrary2d"
                        ),
                    });
                };
                let p = progress.clamp(0.0, 1.0);
                view.progress = p;
                let mut eff_overrides = overrides.clone();
                if !eff_overrides.contains_key("progress")
                    && lib.definition(material_id).is_some_and(|d| {
                        d.uniforms.iter().any(|u| {
                            u.name == "progress" && matches!(u.default, Parameter::Float(_))
                        })
                    })
                {
                    eff_overrides.insert("progress".to_owned(), Parameter::Float(p));
                }
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    material_id,
                    &eff_overrides,
                    scene_target,
                    rect_px,
                    view,
                )?;
                Ok(true)
            }
        }
    }

    /// Releases all GPU resources owned by this [`Transition2dPass`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((tex, _)) = self.snapshot_tex.take() {
            gpu.destroy_texture(tex)?;
        }
        for slot in &mut self.in_flight_bgs {
            for bg in slot.drain(..) {
                let _ = gpu.destroy_bind_group(bg);
            }
        }
        for slot in &mut self.in_flight_textures {
            for tex in slot.drain(..) {
                let _ = gpu.destroy_texture(tex);
            }
        }
        self.ubo_ring.destroy(gpu)?;
        let _ = gpu.destroy_render_pipeline(self.pipeline);
        let _ = gpu.destroy_shader(self.shader);
        let _ = gpu.destroy_bind_group_layout(self.bgl);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "naga-validate")]
    #[test]
    fn screen_transition_2d_wgsl_passes_webgl2_es300_contract() {
        use engine_gpu::{ShaderContract, ShaderTier, validate_contract};

        use crate::look2d::SCREEN_TRANSITION_2D_WGSL;

        let v = validate_contract(&ShaderContract {
            name: "screen_transition_2d".to_owned(),
            contract_version: 1,
            tier: ShaderTier::WebGl2Compat,
            wgsl: SCREEN_TRANSITION_2D_WGSL.to_owned(),
            entry_points: Vec::new(),
            fallback_shader: None,
        })
        .expect("SCREEN_TRANSITION_2D_WGSL must pass WebGL2 ES 3.00 contract");
        assert!(!v.glsl_es300_sources.is_empty());
    }
}
