//! Lean `engine_gpu`-backed 2D authored WGSL material runtime bridging [`engine_material`]
//! (`Stage::Surface` and `Stage::Post*`, `Blend::{Replace, Alpha, Add}`, typed `Parameter`
//! overrides, and up to 2 auxiliary `@group(1)` `Rgba8Unorm` textures) with **zero direct `wgpu`
//! dependency**.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendComponent, BlendFactor, BlendMode,
    BlendOperation, BlendState, BufferDesc, BufferHandle, BufferUsage, ColorAttachment,
    ColorTargetState, CullMode, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineHandle, ShaderDesc, ShaderHandle, ShaderStages, StoreOp,
    TextureDesc, TextureFormat, TextureHandle, TextureUsage,
};
pub use engine_material::{
    Blend, HookSource, MaterialDef, MaterialInstance2d, Parameter, Stage, TextureDef,
    TileSurfaceFilter, UniformDef, logical_path,
};

/// 560-byte `Effect` uniform buffer layout matching `engine_material`'s `host.wgsl` and
/// `surface.wgsl` (`color`, `values`, `rect`, and 32 `vec4<f32>` auxiliary/contact lanes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MaterialEffectUniform2d {
    /// Second 4-float parameter bank (`param_*` at scalar offsets `4..8`).
    pub color: [f32; 4],
    /// First 4-float parameter bank (`param_*` at scalar offsets `0..4`).
    pub values: [f32; 4],
    /// Sub-rectangle `[x, y, width, height]` in target/atlas pixels.
    pub rect: [f32; 4],
    /// Extra 32 `vec4<f32>` lanes (`extra[0] = [palette_row_or_neg1, blend_code, 0, 0]` on `Stage::Surface`).
    pub extra: [[f32; 4]; 32],
}

impl Default for MaterialEffectUniform2d {
    fn default() -> Self {
        Self {
            color: [0.0; 4],
            values: [0.0; 4],
            rect: [0.0, 0.0, 1.0, 1.0],
            extra: [[0.0; 4]; 32],
        }
    }
}

/// Tightly packed `Rgba8Unorm` auxiliary texture supplied for a [`TextureDef`] in [`MaterialDef::textures`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialImage2d {
    /// Width in pixels (`>= 1`).
    pub width: u32,
    /// Height in pixels (`>= 1`).
    pub height: u32,
    /// Tightly packed `width * height * 4` RGBA8 bytes.
    pub rgba8: Vec<u8>,
}

impl MaterialImage2d {
    /// Constructs a validated `Rgba8Unorm` material image descriptor.
    #[must_use]
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Self {
        Self {
            width,
            height,
            rgba8,
        }
    }
}

struct CompiledMaterial2d {
    def: MaterialDef,
    shader: ShaderHandle,
    pipeline: RenderPipelineHandle,
    aux_textures: Vec<TextureHandle>,
    aux_bgl: Option<BindGroupLayoutHandle>,
    aux_bg: Option<BindGroupHandle>,
    revision: u64,
    content_hash: u64,
}

impl CompiledMaterial2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_render_pipeline(self.pipeline);
        if let Some(bg) = self.aux_bg {
            let _ = gpu.destroy_bind_group(bg);
        }
        if let Some(bgl) = self.aux_bgl {
            let _ = gpu.destroy_bind_group_layout(bgl);
        }
        for tex in self.aux_textures {
            let _ = gpu.destroy_texture(tex);
        }
        let _ = gpu.destroy_shader(self.shader);
    }
}

#[derive(Default)]
struct MaterialRollback2d {
    textures: Vec<TextureHandle>,
    buffers: Vec<BufferHandle>,
    bgls: Vec<BindGroupLayoutHandle>,
    bgs: Vec<BindGroupHandle>,
    shaders: Vec<ShaderHandle>,
    pipelines: Vec<RenderPipelineHandle>,
}

impl MaterialRollback2d {
    fn tex(&mut self, h: TextureHandle) -> TextureHandle {
        self.textures.push(h);
        h
    }
    fn buf(&mut self, h: BufferHandle) -> BufferHandle {
        self.buffers.push(h);
        h
    }
    fn bgl(&mut self, h: BindGroupLayoutHandle) -> BindGroupLayoutHandle {
        self.bgls.push(h);
        h
    }
    fn bg(&mut self, h: BindGroupHandle) -> BindGroupHandle {
        self.bgs.push(h);
        h
    }
    fn shader(&mut self, h: ShaderHandle) -> ShaderHandle {
        self.shaders.push(h);
        h
    }
    fn pipe(&mut self, h: RenderPipelineHandle) -> RenderPipelineHandle {
        self.pipelines.push(h);
        h
    }
    fn rollback(self, gpu: &mut GpuDevice) {
        for h in self.pipelines.into_iter().rev() {
            let _ = gpu.destroy_render_pipeline(h);
        }
        for h in self.bgs.into_iter().rev() {
            let _ = gpu.destroy_bind_group(h);
        }
        for h in self.bgls.into_iter().rev() {
            let _ = gpu.destroy_bind_group_layout(h);
        }
        for h in self.shaders.into_iter().rev() {
            let _ = gpu.destroy_shader(h);
        }
        for h in self.buffers.into_iter().rev() {
            let _ = gpu.destroy_buffer(h);
        }
        for h in self.textures.into_iter().rev() {
            let _ = gpu.destroy_texture(h);
        }
    }
}

fn material_blend_to_gpu_2d(blend: Blend) -> BlendMode {
    match blend {
        Blend::Replace => BlendMode::Opaque,
        Blend::Alpha => BlendMode::AlphaBlend,
        Blend::Add => BlendMode::Custom(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
    }
}

fn surface_blend_code_f32(blend: Blend) -> f32 {
    match blend {
        Blend::Replace => 0.0,
        Blend::Alpha => 1.0,
        Blend::Add => 2.0,
    }
}

#[inline]
fn dim_to_f32_2d(v: u32) -> f32 {
    // Bounded `u32` pixel coordinate converted via `f64` without overflow.
    #[allow(clippy::cast_possible_truncation)]
    {
        f64::from(v) as f32
    }
}

/// GPU runtime and pipeline cache for authored 2D [`MaterialDef`] shaders (`Stage::Surface` and
/// `Stage::Post*`), built purely on [`engine_gpu`].
///
/// Failed registrations or hot-reload edits return a structured [`GpuError`] and roll back any
/// partially allocated handles while keeping any previously installed material for the same ID live.
pub struct MaterialLibrary2d {
    post_bgl: BindGroupLayoutHandle,
    surface_bgl: BindGroupLayoutHandle,
    effect_ubo: BufferHandle,
    dummy_palette_tex: TextureHandle,
    scratch_tex: Option<(TextureHandle, u32, u32)>,
    materials: BTreeMap<String, CompiledMaterial2d>,
    next_revision: u64,
    compile_attempts: u64,
}

impl MaterialLibrary2d {
    /// Creates an empty [`MaterialLibrary2d`] with shared `@group(0)` post/surface layouts and UBO.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let mut rb = MaterialRollback2d::default();
        let built = (|| -> Result<Self, GpuError> {
            let post_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "material2d_post_bgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?);
            let surface_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "material2d_surface_bgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                ],
            })?);
            let effect_ubo =
                rb.buf(
                    gpu.create_buffer(&BufferDesc {
                        label: "material2d_effect_ubo".to_owned(),
                        size_bytes: u64::try_from(std::mem::size_of::<MaterialEffectUniform2d>())
                            .unwrap_or(560),
                        usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                    })?,
                );
            let dummy_palette_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "material2d_dummy_palette".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?);
            gpu.write_texture_2d(dummy_palette_tex, &[255, 255, 255, 255])?;
            Ok(Self {
                post_bgl,
                surface_bgl,
                effect_ubo,
                dummy_palette_tex,
                scratch_tex: None,
                materials: BTreeMap::new(),
                next_revision: 1,
                compile_attempts: 0,
            })
        })();
        match built {
            Ok(lib) => Ok(lib),
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    /// Number of compilation attempts (including rejected hot-reload edits).
    #[must_use]
    pub const fn compile_count(&self) -> u64 {
        self.compile_attempts
    }

    /// Returns `true` when `id` is compiled and ready to execute.
    #[must_use]
    pub fn ready(&self, id: &str) -> bool {
        self.materials.contains_key(id)
    }

    /// Returns the authored [`MaterialDef`] installed under `id`, if ready.
    #[must_use]
    pub fn definition(&self, id: &str) -> Option<&MaterialDef> {
        self.materials.get(id).map(|m| &m.def)
    }

    ///Deterministic cross-width `u64` FNV-1a digest of registered material IDs, stages, and revisions.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let count_u64 = u64::try_from(self.materials.len()).unwrap_or(0);
        mix(&mut h, &count_u64.to_le_bytes());
        for (id, prog) in &self.materials {
            let len_u64 = u64::try_from(id.len()).unwrap_or(0);
            mix(&mut h, &len_u64.to_le_bytes());
            mix(&mut h, id.as_bytes());
            mix(&mut h, &prog.revision.to_le_bytes());
            mix(&mut h, &prog.content_hash.to_le_bytes());
        }
        h
    }

    /// Validates, composes, and compiles an authored [`MaterialDef`] + WGSL hook + up to 2
    /// [`MaterialImage2d`] auxiliary textures into a cached GPU pipeline.
    ///
    /// On error, rolls back all handles created during this call and preserves any prior installed
    /// revision of `def.id`.
    pub fn register(
        &mut self,
        gpu: &mut GpuDevice,
        def: MaterialDef,
        shader_source: &str,
        images: &[MaterialImage2d],
    ) -> Result<u64, GpuError> {
        self.compile_attempts = self.compile_attempts.saturating_add(1);
        def.validate()
            .map_err(|detail| GpuError::InvalidDescriptor {
                field: "MaterialDef",
                detail,
            })?;
        if images.len() != def.textures.len() {
            return Err(GpuError::InvalidDescriptor {
                field: "MaterialDef.textures",
                detail: format!(
                    "material `{}` declares {} textures, got {} images",
                    def.id,
                    def.textures.len(),
                    images.len()
                ),
            });
        }
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        for (tex_def, img) in def.textures.iter().zip(images.iter()) {
            if img.width == 0 || img.height == 0 {
                return Err(GpuError::InvalidDescriptor {
                    field: "MaterialImage2d",
                    detail: format!(
                        "material `{}` texture `{}` has zero dimensions {}x{}",
                        def.id, tex_def.name, img.width, img.height
                    ),
                });
            }
            if img.width > max_dim || img.height > max_dim {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("{}::{}", def.id, tex_def.name),
                    requested: u64::from(img.width.max(img.height)),
                    limit: u64::from(max_dim),
                });
            }
            let expected = u64::from(img.width)
                .checked_mul(u64::from(img.height))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "MaterialImage2d::rgba8_bytes",
                })?;
            let got = u64::try_from(img.rgba8.len()).unwrap_or(0);
            if got != expected {
                return Err(GpuError::InvalidDescriptor {
                    field: "MaterialImage2d.rgba8",
                    detail: format!(
                        "material `{}` texture `{}` expected {expected} RGBA8 bytes, got {got}",
                        def.id, tex_def.name
                    ),
                });
            }
        }

        #[cfg(feature = "naga-validate")]
        {
            let hook_check = if gpu.capabilities().backend == engine_gpu::BackendKind::Gl {
                def.validate_webgl2_hook(shader_source)
            } else {
                def.validate_hook(shader_source)
            };
            hook_check.map_err(|detail| GpuError::ShaderValidation {
                name: def.id.clone(),
                detail,
            })?;
        }

        let composed = def
            .compose(shader_source)
            .map_err(|detail| GpuError::ShaderValidation {
                name: def.id.clone(),
                detail,
            })?;

        let group0_bgl = if def.stage == Stage::Surface {
            self.surface_bgl
        } else {
            self.post_bgl
        };
        let revision = self.next_revision;
        self.next_revision = self.next_revision.saturating_add(1);

        let mut rb = MaterialRollback2d::default();
        let built = (|| -> Result<CompiledMaterial2d, GpuError> {
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: format!("material2d_{}", def.id),
                wgsl: composed.wgsl,
            })?);

            let mut aux_textures = Vec::with_capacity(images.len());
            for (tex_def, img) in def.textures.iter().zip(images.iter()) {
                let th = rb.tex(gpu.create_texture(&TextureDesc {
                    label: format!("material2d_{}_{}", def.id, tex_def.name),
                    width: img.width,
                    height: img.height,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                    ..TextureDesc::default()
                })?);
                gpu.write_texture_2d(th, &img.rgba8)?;
                aux_textures.push(th);
            }

            let (aux_bgl, aux_bg) = if aux_textures.is_empty() {
                (None, None)
            } else {
                let mut bgl_entries = Vec::with_capacity(aux_textures.len());
                let mut bg_entries = Vec::with_capacity(aux_textures.len());
                for (i, &th) in aux_textures.iter().enumerate() {
                    let binding = u32::try_from(i).unwrap_or(0);
                    bgl_entries.push(BindGroupLayoutEntry {
                        binding,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    });
                    bg_entries.push(BindGroupEntry {
                        binding,
                        resource: BindingResource::Texture(th),
                    });
                }
                let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: format!("material2d_{}_aux_bgl", def.id),
                    entries: bgl_entries,
                })?);
                let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: format!("material2d_{}_aux_bg", def.id),
                    layout: bgl,
                    entries: bg_entries,
                })?);
                (Some(bgl), Some(bg))
            };

            let mut bgls = vec![group0_bgl];
            if let Some(bgl1) = aux_bgl {
                bgls.push(bgl1);
            }
            let blend = if def.stage == Stage::Surface {
                BlendMode::Opaque
            } else {
                material_blend_to_gpu_2d(def.blend)
            };
            let pipeline = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: format!("material2d_{}_pipeline", def.id),
                shader,
                vertex_entry: "vs_fullscreen".to_owned(),
                fragment_entry: Some("fs_material".to_owned()),
                bind_group_layouts: bgls,
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?);

            let content_hash = {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                let mix = |state: &mut u64, bytes: &[u8]| {
                    for &b in bytes {
                        *state ^= u64::from(b);
                        *state = state.wrapping_mul(0x0100_0000_01b3);
                    }
                };
                if let Ok(def_json) = serde_json::to_vec(&def) {
                    let jl = u64::try_from(def_json.len()).unwrap_or(0);
                    mix(&mut h, &jl.to_le_bytes());
                    mix(&mut h, &def_json);
                }
                let sl = u64::try_from(shader_source.len()).unwrap_or(0);
                mix(&mut h, &sl.to_le_bytes());
                mix(&mut h, shader_source.as_bytes());
                let il = u64::try_from(images.len()).unwrap_or(0);
                mix(&mut h, &il.to_le_bytes());
                for img in images {
                    mix(&mut h, &img.width.to_le_bytes());
                    mix(&mut h, &img.height.to_le_bytes());
                    let bl = u64::try_from(img.rgba8.len()).unwrap_or(0);
                    mix(&mut h, &bl.to_le_bytes());
                    mix(&mut h, &img.rgba8);
                }
                h
            };

            Ok(CompiledMaterial2d {
                def,
                shader,
                pipeline,
                aux_textures,
                aux_bgl,
                aux_bg,
                revision,
                content_hash,
            })
        })();

        match built {
            Ok(prog) => {
                let id = prog.def.id.clone();
                if let Some(old) = self.materials.insert(id, prog) {
                    old.destroy(gpu);
                }
                Ok(revision)
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    /// Removes and destroys a registered material by `id`. Returns `true` if `id` existed.
    pub fn unregister(&mut self, gpu: &mut GpuDevice, id: &str) -> bool {
        if let Some(old) = self.materials.remove(id) {
            old.destroy(gpu);
            true
        } else {
            false
        }
    }

    fn ensure_scratch(
        &mut self,
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
    ) -> Result<TextureHandle, GpuError> {
        if let Some((tex, w, h)) = self.scratch_tex
            && w == width
            && h == height
        {
            return Ok(tex);
        }
        let new_tex = gpu.create_texture(&TextureDesc {
            label: "material2d_post_scratch".to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Some((old_tex, _, _)) = self.scratch_tex.replace((new_tex, width, height)) {
            let _ = gpu.destroy_texture(old_tex);
        }
        Ok(new_tex)
    }

    /// Applies an installed `Stage::Post*` material (`PostLights`, `PostContactShadows`,
    /// `PostBloom`, `PostDepthOfField`, or `PostFog`) in place onto `target_tex`
    /// (`TextureFormat::Rgba8Unorm`, requiring `RENDER_ATTACHMENT | COPY_SRC`).
    ///
    /// Pass `rect_px = None` for the full `[0, 0, width, height]` aperture or `Some([x, y, w, h])`
    /// for a sub-aperture scissor rectangle.
    pub fn apply_post_material(
        &mut self,
        gpu: &mut GpuDevice,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
        target_tex: TextureHandle,
        rect_px: Option<[u32; 4]>,
    ) -> Result<Stage, GpuError> {
        let (target_w, target_h) = gpu.texture_dimensions(target_tex)?;
        let prog = self
            .materials
            .get(id)
            .ok_or_else(|| GpuError::InvalidDescriptor {
                field: "MaterialLibrary2d::apply_post_material",
                detail: format!("material `{id}` is not registered"),
            })?;
        if prog.def.stage == Stage::Surface {
            return Err(GpuError::InvalidDescriptor {
                field: "MaterialDef.stage",
                detail: format!(
                    "material `{id}` has Stage::Surface; call shade_surface_frame instead"
                ),
            });
        }
        let [values, color] =
            prog.def
                .parameters(overrides)
                .map_err(|detail| GpuError::InvalidDescriptor {
                    field: "MaterialInstance2d.overrides",
                    detail,
                })?;
        let pipeline = prog.pipeline;
        let aux_bg = prog.aux_bg;
        let stage = prog.def.stage;

        let [rx, ry, rw, rh] = rect_px.unwrap_or([0, 0, target_w, target_h]);
        if rx >= target_w || ry >= target_h || rw == 0 || rh == 0 {
            return Ok(stage);
        }
        let cw = rx.saturating_add(rw).min(target_w).saturating_sub(rx);
        let ch = ry.saturating_add(rh).min(target_h).saturating_sub(ry);
        if cw == 0 || ch == 0 {
            return Ok(stage);
        }
        let scratch = self.ensure_scratch(gpu, target_w, target_h)?;

        let uniform = MaterialEffectUniform2d {
            color,
            values,
            rect: [
                dim_to_f32_2d(rx),
                dim_to_f32_2d(ry),
                dim_to_f32_2d(cw),
                dim_to_f32_2d(ch),
            ],
            extra: [[0.0; 4]; 32],
        };
        gpu.write_buffer(self.effect_ubo, 0, bytemuck::bytes_of(&uniform))?;

        let bg0 = gpu.create_bind_group(&BindGroupDesc {
            label: "material2d_post_bg0".to_owned(),
            layout: self.post_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(scratch),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: self.effect_ubo,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        })?;

        let mut enc = gpu.create_encoder("material2d_post");
        if let Err(err) =
            enc.copy_texture_to_texture_mip(gpu, target_tex, 0, scratch, 0, target_w, target_h)
        {
            let _ = gpu.destroy_bind_group(bg0);
            return Err(err);
        }
        let pass_res = enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: format!("material2d_post_{id}"),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(target_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |pass| {
                pass.set_scissor_rect(rx, ry, cw, ch);
                pass.set_pipeline(pipeline)?;
                pass.set_bind_group(0, bg0)?;
                if let Some(bg1) = aux_bg {
                    pass.set_bind_group(1, bg1)?;
                }
                pass.draw(0..3, 0..1);
                Ok(())
            },
        );
        if let Err(err) = pass_res {
            let _ = gpu.destroy_bind_group(bg0);
            return Err(err);
        }
        let submit_res = gpu.try_submit(enc);
        let _ = gpu.destroy_bind_group(bg0);
        submit_res?;
        Ok(stage)
    }

    /// Executes an installed `Stage::Surface` material (`surface.wgsl` + `surface_entries.wgsl`)
    /// reading sub-frame `source_rect_px = [src_x, src_y, width, height]` from `source_tex`
    /// (with optional indexed `palette_tex` + `palette_row`) and writing shaded frame albedo into
    /// `dst_origin_px = [dst_x, dst_y]` of `out_tex` (`Rgba8Unorm`, `RENDER_ATTACHMENT`).
    #[allow(clippy::too_many_arguments)]
    pub fn shade_surface_frame(
        &mut self,
        gpu: &mut GpuDevice,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
        source_tex: TextureHandle,
        palette_tex: Option<TextureHandle>,
        palette_row: Option<u16>,
        source_rect_px: [u32; 4],
        dst_origin_px: [u32; 2],
        out_tex: TextureHandle,
    ) -> Result<(), GpuError> {
        let [sx, sy, fw, fh] = source_rect_px;
        let [dx, dy] = dst_origin_px;
        if fw == 0 || fh == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "source_rect_px",
                detail: "Stage::Surface frame width and height must be non-zero".to_owned(),
            });
        }
        let (src_w, src_h) = gpu.texture_dimensions(source_tex)?;
        if sx.checked_add(fw).is_none_or(|ex| ex > src_w)
            || sy.checked_add(fh).is_none_or(|ey| ey > src_h)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "source_rect_px",
                detail: format!(
                    "Stage::Surface source_rect_px [{sx}, {sy}, {fw}, {fh}] exceeds source {src_w}x{src_h}"
                ),
            });
        }
        let (out_w, out_h) = gpu.texture_dimensions(out_tex)?;
        if dx.checked_add(fw).is_none_or(|ex| ex > out_w)
            || dy.checked_add(fh).is_none_or(|ey| ey > out_h)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "dst_origin_px",
                detail: format!(
                    "Stage::Surface destination [{dx}, {dy}, {fw}, {fh}] exceeds output {out_w}x{out_h}"
                ),
            });
        }

        let prog = self
            .materials
            .get(id)
            .ok_or_else(|| GpuError::InvalidDescriptor {
                field: "MaterialLibrary2d::shade_surface_frame",
                detail: format!("material `{id}` is not registered"),
            })?;
        if prog.def.stage != Stage::Surface {
            return Err(GpuError::InvalidDescriptor {
                field: "MaterialDef.stage",
                detail: format!(
                    "material `{id}` has {:?}; expected Stage::Surface",
                    prog.def.stage
                ),
            });
        }
        let [values, color] =
            prog.def
                .parameters(overrides)
                .map_err(|detail| GpuError::InvalidDescriptor {
                    field: "MaterialInstance2d.overrides",
                    detail,
                })?;

        let mut extra = [[0.0_f32; 4]; 32];
        extra[0] = [
            if palette_tex.is_some() {
                palette_row.map_or(-1.0, f32::from)
            } else {
                -1.0
            },
            surface_blend_code_f32(prog.def.blend),
            0.0,
            0.0,
        ];
        let uniform = MaterialEffectUniform2d {
            color,
            values,
            rect: [
                dim_to_f32_2d(sx),
                dim_to_f32_2d(sy),
                dim_to_f32_2d(fw),
                dim_to_f32_2d(fh),
            ],
            extra,
        };
        gpu.write_buffer(self.effect_ubo, 0, bytemuck::bytes_of(&uniform))?;

        let pipeline = prog.pipeline;
        let aux_bg = prog.aux_bg;
        let pal_handle = palette_tex.unwrap_or(self.dummy_palette_tex);

        let bg0 = gpu.create_bind_group(&BindGroupDesc {
            label: "material2d_surface_bg0".to_owned(),
            layout: self.surface_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(source_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: self.effect_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(pal_handle),
                },
            ],
        })?;

        let mut enc = gpu.create_encoder("material2d_surface");
        let pass_res = enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: format!("material2d_surface_{id}"),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(out_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |pass| {
                pass.set_viewport(
                    dim_to_f32_2d(dx),
                    dim_to_f32_2d(dy),
                    dim_to_f32_2d(fw),
                    dim_to_f32_2d(fh),
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(dx, dy, fw, fh);
                pass.set_pipeline(pipeline)?;
                pass.set_bind_group(0, bg0)?;
                if let Some(bg1) = aux_bg {
                    pass.set_bind_group(1, bg1)?;
                }
                pass.draw(0..3, 0..1);
                Ok(())
            },
        );
        if let Err(err) = pass_res {
            let _ = gpu.destroy_bind_group(bg0);
            return Err(err);
        }
        let submit_res = gpu.try_submit(enc);
        let _ = gpu.destroy_bind_group(bg0);
        submit_res
    }

    /// Destroys all GPU pipelines, shaders, textures, layouts, and buffers owned by this library.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for (_, prog) in std::mem::take(&mut self.materials) {
            prog.destroy(gpu);
        }
        if let Some((scratch, _, _)) = self.scratch_tex.take() {
            gpu.destroy_texture(scratch)?;
        }
        gpu.destroy_texture(self.dummy_palette_tex)?;
        gpu.destroy_buffer(self.effect_ubo)?;
        gpu.destroy_bind_group_layout(self.surface_bgl)?;
        gpu.destroy_bind_group_layout(self.post_bgl)?;
        Ok(())
    }
}
