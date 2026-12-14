//! Lean `engine_gpu`-backed 2D authored WGSL material runtime bridging [`engine_material`]
//! (`Stage::Surface` and `Stage::Post*`, `Blend::{Replace, Alpha, Add}`, typed `Parameter`
//! overrides, and up to 2 auxiliary `@group(1)` `Rgba8Unorm` textures) with **zero direct `wgpu`
//! dependency**.

use std::collections::BTreeMap;

use crate::encode_copies::free_finished;
use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendComponent, BlendFactor, BlendMode,
    BlendOperation, BlendState, BufferDesc, BufferHandle, BufferRingDesc, BufferUsage,
    ColorAttachment, ColorTargetState, CullMode, DynamicBufferRing, EncoderLifecycleToken,
    FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineHandle, RingSlice, ShaderDesc, ShaderHandle, ShaderStages,
    StoreOp, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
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

/// Camera, clock, and transition-progress context for encoder-native `Stage::Post*` material draws
/// (`+100 km` safe via `f64` modulo `65_536.0` wrapping before `f32` uniform upload).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostMaterialView2d {
    /// Double-precision world-pixel camera origin (`f64` wrapped mod `65_536.0` into `extra[0].xy`).
    pub camera_origin_world_px: [f64; 2],
    /// Zoomed texels-per-world-pixel scale (`>= 1.0`, uploaded into `extra[1].x`).
    pub zoom: f32,
    /// Deterministic simulation clock in seconds (`f64` wrapped mod `65_536.0` into `extra[0].z`).
    pub time_sec: f64,
    /// Frame delta time in seconds (`>= 0.0`, uploaded into `extra[1].y`).
    pub dt_sec: f32,
    /// `[0.0, 1.0]` transition progress (`0.0` for normal post passes, uploaded into `extra[0].w`).
    pub progress: f32,
}

impl Default for PostMaterialView2d {
    fn default() -> Self {
        Self {
            camera_origin_world_px: [0.0, 0.0],
            zoom: 1.0,
            time_sec: 0.0,
            dt_sec: 0.0,
            progress: 0.0,
        }
    }
}

impl PostMaterialView2d {
    fn pack_extra_lanes(self) -> [[f32; 4]; 32] {
        let wrap_f64 = |v: f64| -> f32 {
            if v.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    v.rem_euclid(65_536.0) as f32
                }
            } else {
                0.0
            }
        };
        let mut extra = [[0.0_f32; 4]; 32];
        extra[0] = [
            wrap_f64(self.camera_origin_world_px[0]),
            wrap_f64(self.camera_origin_world_px[1]),
            wrap_f64(self.time_sec),
            if self.progress.is_finite() {
                self.progress.clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        extra[1] = [
            if self.zoom.is_finite() && self.zoom > 0.0 {
                self.zoom
            } else {
                1.0
            },
            if self.dt_sec.is_finite() && self.dt_sec > 0.0 {
                self.dt_sec
            } else {
                0.0
            },
            0.0,
            0.0,
        ];
        extra
    }
}

/// Request descriptor for encoder-native [`MaterialLibrary2d::encode_surface_request`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceShadeRequest2d<'a> {
    /// Registered `Stage::Surface` material identifier.
    pub material_id: &'a str,
    /// Per-instance uniform overrides.
    pub overrides: &'a BTreeMap<String, Parameter>,
    /// Source RGBA8 or `R8Unorm` indexed sprite sheet texture.
    pub source_tex: TextureHandle,
    /// Optional `Rgba8Unorm` palette strip texture for indexed sprites.
    pub palette_tex: Option<TextureHandle>,
    /// Optional palette row index (`0..palette_h`) when `palette_tex.is_some()`.
    pub palette_row: Option<u16>,
    /// Sub-frame `[src_x, src_y, width, height]` inside `source_tex`.
    pub source_rect_px: [u32; 4],
    /// Destination `[dst_x, dst_y]` inside the output surface page texture.
    pub dst_origin_px: [u32; 2],
}

/// Pure-Rust CPU reference evaluator for `Stage::Surface` materials (`surface.wgsl` +
/// `surface_entries.wgsl` parity across `Blend::{Replace, Alpha, Add}` on straight-alpha RGBA8 or
/// indexed `R8Unorm` + `Rgba8Unorm` palette rows).
///
/// Validates `overrides` through the registered [`MaterialDef`] under `material_id`, passes
/// `([px, py], [u, v], base_rgba, [values, color])` to `fragment_hook`, applies `Stage::Surface`
/// blend rules identically to `surface_entries.wgsl`, and quantizes to `width * height * 4` RGBA8 bytes.
#[allow(clippy::too_many_arguments)]
pub fn shade_surface_frame_cpu_2d<F>(
    materials: &MaterialLibrary2d,
    material_id: &str,
    overrides: &BTreeMap<String, Parameter>,
    source_bytes: &[u8],
    source_size_px: [u32; 2],
    source_rect_px: [u32; 4],
    palette_rgba8: Option<(&[u8], [u32; 2], u16)>,
    fragment_hook: F,
) -> Result<Vec<u8>, GpuError>
where
    F: Fn([i32; 2], [f32; 2], [f32; 4], [[f32; 4]; 2]) -> [f32; 4],
{
    let prog = materials
        .materials
        .get(material_id)
        .ok_or_else(|| GpuError::InvalidDescriptor {
            field: "shade_surface_frame_cpu_2d::material_id",
            detail: format!("material `{material_id}` is not registered"),
        })?;
    if prog.def.stage != Stage::Surface {
        return Err(GpuError::InvalidDescriptor {
            field: "MaterialDef.stage",
            detail: format!(
                "material `{material_id}` has {:?}; expected Stage::Surface",
                prog.def.stage
            ),
        });
    }
    let lanes = prog
        .def
        .parameters(overrides)
        .map_err(|detail| GpuError::InvalidDescriptor {
            field: "MaterialInstance2d.overrides",
            detail,
        })?;

    let [sx, sy, fw, fh] = source_rect_px;
    let [src_w, src_h] = source_size_px;
    if fw == 0 || fh == 0 || src_w == 0 || src_h == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "source_rect_px",
            detail: "Stage::Surface dimensions must be non-zero".to_owned(),
        });
    }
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
    let bpp: u64 = if palette_rgba8.is_some() { 1 } else { 4 };
    let expected_src = u64::from(src_w)
        .checked_mul(u64::from(src_h))
        .and_then(|px| px.checked_mul(bpp))
        .ok_or(GpuError::ArithmeticOverflow {
            context: "shade_surface_frame_cpu_2d::expected_src",
        })?;
    if u64::try_from(source_bytes.len()).unwrap_or(0) < expected_src {
        return Err(GpuError::InvalidDescriptor {
            field: "source_bytes",
            detail: format!(
                "source payload too short: expected >= {expected_src} bytes, got {}",
                source_bytes.len()
            ),
        });
    }
    if let Some((pal_bytes, [pw, ph], _)) = palette_rgba8 {
        if pw == 0 || ph == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "palette_rgba8",
                detail: "palette dimensions must be non-zero".to_owned(),
            });
        }
        let exp_pal = u64::from(pw)
            .checked_mul(u64::from(ph))
            .and_then(|px| px.checked_mul(4))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "shade_surface_frame_cpu_2d::exp_pal",
            })?;
        if u64::try_from(pal_bytes.len()).unwrap_or(0) < exp_pal {
            return Err(GpuError::InvalidDescriptor {
                field: "palette_rgba8",
                detail: "palette RGBA8 buffer shorter than pw * ph * 4".to_owned(),
            });
        }
    }

    let out_len = u64::from(fw)
        .checked_mul(u64::from(fh))
        .and_then(|px| px.checked_mul(4))
        .and_then(|b| usize::try_from(b).ok())
        .ok_or(GpuError::ArithmeticOverflow {
            context: "shade_surface_frame_cpu_2d::out_len",
        })?;
    let mut out = vec![0_u8; out_len];
    let blend = prog.def.blend;
    let fw_f = dim_to_f32_2d(fw);
    let fh_f = dim_to_f32_2d(fh);
    let quant_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
        }
    };

    for py in 0..fh {
        let uv_y = (dim_to_f32_2d(py) + 0.5) / fh_f;
        for px in 0..fw {
            let uv_x = (dim_to_f32_2d(px) + 0.5) / fw_f;
            let src_x = sx + px;
            let src_y = sy + py;
            let base = if let Some((pal_bytes, [pw, ph], row)) = palette_rgba8 {
                let idx_off =
                    usize::try_from(u64::from(src_y) * u64::from(src_w) + u64::from(src_x))
                        .unwrap_or(0);
                let slot_x = u32::from(source_bytes[idx_off]).min(pw - 1);
                let slot_y = u32::from(row).min(ph - 1);
                let pal_off =
                    usize::try_from((u64::from(slot_y) * u64::from(pw) + u64::from(slot_x)) * 4)
                        .unwrap_or(0);
                [
                    f32::from(pal_bytes[pal_off]) / 255.0,
                    f32::from(pal_bytes[pal_off + 1]) / 255.0,
                    f32::from(pal_bytes[pal_off + 2]) / 255.0,
                    f32::from(pal_bytes[pal_off + 3]) / 255.0,
                ]
            } else {
                let off =
                    usize::try_from((u64::from(src_y) * u64::from(src_w) + u64::from(src_x)) * 4)
                        .unwrap_or(0);
                [
                    f32::from(source_bytes[off]) / 255.0,
                    f32::from(source_bytes[off + 1]) / 255.0,
                    f32::from(source_bytes[off + 2]) / 255.0,
                    f32::from(source_bytes[off + 3]) / 255.0,
                ]
            };

            let p_i32 = [
                i32::try_from(px).unwrap_or(i32::MAX),
                i32::try_from(py).unwrap_or(i32::MAX),
            ];
            let raw_c = fragment_hook(p_i32, [uv_x, uv_y], base, lanes);
            let color = raw_c.map(|c| {
                if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });

            let resolved = match blend {
                Blend::Replace => color,
                Blend::Alpha => {
                    let alpha = color[3] + base[3] * (1.0 - color[3]);
                    if alpha <= 0.0 {
                        [0.0; 4]
                    } else {
                        [
                            (color[0] * color[3] + base[0] * base[3] * (1.0 - color[3])) / alpha,
                            (color[1] * color[3] + base[1] * base[3] * (1.0 - color[3])) / alpha,
                            (color[2] * color[3] + base[2] * base[3] * (1.0 - color[3])) / alpha,
                            alpha,
                        ]
                    }
                }
                Blend::Add => {
                    let alpha = color[3] + base[3] * (1.0 - color[3]);
                    if alpha <= 0.0 {
                        [0.0; 4]
                    } else {
                        [
                            (base[0] + color[0] * color[3]).min(1.0),
                            (base[1] + color[1] * color[3]).min(1.0),
                            (base[2] + color[2] * color[3]).min(1.0),
                            alpha,
                        ]
                    }
                }
            };

            let dst_off =
                usize::try_from((u64::from(py) * u64::from(fw) + u64::from(px)) * 4).unwrap_or(0);
            out[dst_off] = quant_u8(resolved[0]);
            out[dst_off + 1] = quant_u8(resolved[1]);
            out[dst_off + 2] = quant_u8(resolved[2]);
            out[dst_off + 3] = quant_u8(resolved[3]);
        }
    }
    Ok(out)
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
    ubo_ring: Option<DynamicBufferRing>,
    /// Rings replaced by a grown one, with the encoders that may still read them (as for textures).
    in_flight_rings: [Vec<(Vec<EncoderLifecycleToken>, DynamicBufferRing)>; 3],
    in_flight_bgs: [Vec<BindGroupHandle>; 3],
    /// Retired scratch textures, with the encoders that may still use them: each is destroyed when
    /// its slot comes round again and all of those encoders have finished.
    in_flight_textures: [Vec<(Vec<EncoderLifecycleToken>, TextureHandle)>; 3],
    /// Programs replaced or removed, with the encoders that may still use them (as for textures).
    in_flight_programs: [Vec<(Vec<EncoderLifecycleToken>, CompiledMaterial2d)>; 3],
    frame_slot: usize,
    /// Encoders a material was recorded into that may still be open. While any is,
    /// [`Self::begin_frame`] keeps the uniform ring's partition, whose slots those encoders read.
    open_encoders: Vec<EncoderLifecycleToken>,
    dummy_palette_tex: TextureHandle,
    scratch_tex: Option<(TextureHandle, u32, u32)>,
    post_scratch_pool: Vec<(TextureHandle, u32, u32, bool)>,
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
                ubo_ring: None,
                in_flight_rings: [Vec::new(), Vec::new(), Vec::new()],
                in_flight_bgs: [Vec::new(), Vec::new(), Vec::new()],
                in_flight_textures: [Vec::new(), Vec::new(), Vec::new()],
                in_flight_programs: [Vec::new(), Vec::new(), Vec::new()],
                frame_slot: 0,
                open_encoders: Vec::new(),
                dummy_palette_tex,
                scratch_tex: None,
                post_scratch_pool: Vec::new(),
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

    /// Returns the monotonic compiled revision number of `id`, if ready (`SurfaceCache2d` key).
    #[must_use]
    pub fn revision(&self, id: &str) -> Option<u64> {
        self.materials.get(id).map(|m| m.revision)
    }

    /// Advances the per-frame dynamic uniform ring, reclaims 3-frame-retired transient bind groups
    /// and overgrown rings, and resets per-draw post-process snapshot scratch slots.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        self.frame_slot = (self.frame_slot + 1) % 3;
        for bg in self.in_flight_bgs[self.frame_slot].drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
        free_finished(&mut self.in_flight_rings[self.frame_slot], |ring| {
            let _ = ring.destroy(gpu);
        });
        free_finished(&mut self.in_flight_textures[self.frame_slot], |tex| {
            let _ = gpu.destroy_texture(tex);
        });
        free_finished(&mut self.in_flight_programs[self.frame_slot], |prog| {
            prog.destroy(gpu);
        });
        self.open_encoders.retain(|t| !t.is_finished());
        if self.open_encoders.is_empty()
            && let Some(ring) = &mut self.ubo_ring
        {
            ring.begin_frame();
        }
        for slot in &mut self.post_scratch_pool {
            slot.3 = false;
        }
    }

    /// Records that `enc` uses this library's ring, scratch textures and programs.
    fn note_encoder(&mut self, enc: &FrameEncoder) {
        let token = enc.lifecycle_token();
        if !self.open_encoders.iter().any(|t| t.same_encoder(&token)) {
            self.open_encoders.push(token);
        }
    }

    /// The encoders a material was recorded into that are still open: what something retired now
    /// must outlive.
    fn open_users(&mut self) -> Vec<EncoderLifecycleToken> {
        self.open_encoders.retain(|t| !t.is_finished());
        self.open_encoders.clone()
    }

    fn write_effect_ring(
        &mut self,
        gpu: &mut GpuDevice,
        uniform: &MaterialEffectUniform2d,
    ) -> Result<RingSlice, GpuError> {
        let ubo_bytes = bytemuck::bytes_of(uniform);
        let needed = u64::try_from(ubo_bytes.len()).unwrap_or(560);
        let align = u64::from(
            gpu.capabilities()
                .min_uniform_buffer_offset_alignment
                .max(256),
        );
        let min_step = needed.div_ceil(align).saturating_mul(align).max(1024);
        if self.ubo_ring.is_none() {
            self.ubo_ring = Some(DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "material2d_effect_ubo_ring".to_owned(),
                    bytes_per_frame: 65_536,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?);
        }
        let ring = self.ubo_ring.as_mut().expect("ubo_ring ensured");
        if ring.used_in_frame().saturating_add(min_step) > ring.bytes_per_frame() {
            let next_bpf = ring
                .bytes_per_frame()
                .saturating_mul(2)
                .max(min_step.saturating_mul(8));
            let new_ring = DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "material2d_effect_ubo_ring_grown".to_owned(),
                    bytes_per_frame: next_bpf,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?;
            let old_ring = std::mem::replace(ring, new_ring);
            let users = self.open_users();
            self.in_flight_rings[self.frame_slot].push((users, old_ring));
        }
        self.ubo_ring
            .as_mut()
            .expect("ubo_ring ensured")
            .write_bytes(gpu, ubo_bytes)
    }

    fn acquire_post_scratch_for_draw(
        &mut self,
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
    ) -> Result<TextureHandle, GpuError> {
        for slot in &mut self.post_scratch_pool {
            if !slot.3 && slot.1 == width && slot.2 == height {
                slot.3 = true;
                return Ok(slot.0);
            }
        }
        if let Some(idx) = self.post_scratch_pool.iter().position(|s| !s.3) {
            let new_tex = gpu.create_texture(&TextureDesc {
                label: format!("material2d_post_pool_{idx}"),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            let old = std::mem::replace(
                &mut self.post_scratch_pool[idx],
                (new_tex, width, height, true),
            );
            let users = self.open_users();
            self.in_flight_textures[self.frame_slot].push((users, old.0));
            return Ok(new_tex);
        }
        let idx = self.post_scratch_pool.len();
        let new_tex = gpu.create_texture(&TextureDesc {
            label: format!("material2d_post_pool_{idx}"),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        self.post_scratch_pool.push((new_tex, width, height, true));
        Ok(new_tex)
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
                    let users = self.open_users();
                    self.in_flight_programs[self.frame_slot].push((users, old));
                }
                Ok(revision)
            }
            Err(err) => {
                rb.rollback(gpu);
                Err(err)
            }
        }
    }

    /// Removes and retires a registered material by `id`. Returns `true` if `id` existed.
    pub fn unregister(&mut self, _gpu: &mut GpuDevice, id: &str) -> bool {
        if let Some(old) = self.materials.remove(id) {
            let users = self.open_users();
            self.in_flight_programs[self.frame_slot].push((users, old));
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
            let users = self.open_users();
            self.in_flight_textures[self.frame_slot].push((users, old_tex));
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

    /// Encodes an installed `Stage::Post*` material onto an existing [`FrameEncoder`] using the
    /// per-frame dynamic uniform ring and an unaliased snapshot scratch texture (zero mid-frame
    /// `gpu.try_submit`, scissored strictly to `rect_px` so letterbox bars stay untouched).
    pub fn encode_post_material(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
        target_tex: TextureHandle,
        rect_px: Option<[u32; 4]>,
    ) -> Result<Stage, GpuError> {
        self.encode_post_material_with_view(
            gpu,
            enc,
            id,
            overrides,
            target_tex,
            rect_px,
            PostMaterialView2d::default(),
        )
    }

    /// Encodes an installed `Stage::Post*` material onto `enc` with explicit `+100 km`-safe
    /// [`PostMaterialView2d`] camera/time/progress lanes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_post_material_with_view(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
        target_tex: TextureHandle,
        rect_px: Option<[u32; 4]>,
        view: PostMaterialView2d,
    ) -> Result<Stage, GpuError> {
        self.note_encoder(enc);
        let (target_w, target_h) = gpu.texture_dimensions(target_tex)?;
        let (pipeline, aux_bg, stage, values, color) = {
            let prog = self
                .materials
                .get(id)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "MaterialLibrary2d::encode_post_material",
                    detail: format!("material `{id}` is not registered"),
                })?;
            if prog.def.stage == Stage::Surface {
                return Err(GpuError::InvalidDescriptor {
                    field: "MaterialDef.stage",
                    detail: format!(
                        "material `{id}` has Stage::Surface; call encode_surface_frame instead"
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
            (prog.pipeline, prog.aux_bg, prog.def.stage, values, color)
        };

        let [rx, ry, rw, rh] = rect_px.unwrap_or([0, 0, target_w, target_h]);
        if rx >= target_w || ry >= target_h || rw == 0 || rh == 0 {
            return Ok(stage);
        }
        let cw = rx.saturating_add(rw).min(target_w).saturating_sub(rx);
        let ch = ry.saturating_add(rh).min(target_h).saturating_sub(ry);
        if cw == 0 || ch == 0 {
            return Ok(stage);
        }

        let scratch = self.acquire_post_scratch_for_draw(gpu, target_w, target_h)?;
        let uniform = MaterialEffectUniform2d {
            color,
            values,
            rect: [
                dim_to_f32_2d(rx),
                dim_to_f32_2d(ry),
                dim_to_f32_2d(cw),
                dim_to_f32_2d(ch),
            ],
            extra: view.pack_extra_lanes(),
        };
        let ubo_size = u64::try_from(std::mem::size_of::<MaterialEffectUniform2d>()).unwrap_or(560);
        let slice = self.write_effect_ring(gpu, &uniform)?;
        let bg0 = gpu.create_bind_group(&BindGroupDesc {
            label: format!("material2d_enc_post_bg0_{id}"),
            layout: self.post_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(scratch),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: slice.buffer,
                        offset: slice.offset,
                        size: Some(ubo_size),
                    },
                },
            ],
        })?;
        self.in_flight_bgs[self.frame_slot].push(bg0);

        enc.copy_texture_to_texture_mip(gpu, target_tex, 0, scratch, 0, target_w, target_h)?;
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: format!("material2d_enc_post_{id}"),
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
        )?;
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

    /// Encodes a `Stage::Surface` repaint onto an existing [`FrameEncoder`] using the per-frame
    /// dynamic uniform ring (zero mid-frame `gpu.try_submit`, supporting arbitrary distinct surface
    /// draws per frame inside [`LookPasses2d`](crate::LookPasses2d)).
    pub fn encode_surface_request(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        request: &SurfaceShadeRequest2d<'_>,
        out_tex: TextureHandle,
    ) -> Result<(), GpuError> {
        self.encode_surface_frame(
            gpu,
            enc,
            request.material_id,
            request.overrides,
            request.source_tex,
            request.palette_tex,
            request.palette_row,
            request.source_rect_px,
            request.dst_origin_px,
            out_tex,
        )
    }

    /// Encodes an installed `Stage::Surface` material onto `enc` using the per-frame dynamic
    /// uniform ring without submitting mid-frame.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_surface_frame(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
        source_tex: TextureHandle,
        palette_tex: Option<TextureHandle>,
        palette_row: Option<u16>,
        source_rect_px: [u32; 4],
        dst_origin_px: [u32; 2],
        out_tex: TextureHandle,
    ) -> Result<(), GpuError> {
        self.note_encoder(enc);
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

        let (pipeline, aux_bg, blend, values, color) = {
            let prog = self
                .materials
                .get(id)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "MaterialLibrary2d::encode_surface_frame",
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
            (prog.pipeline, prog.aux_bg, prog.def.blend, values, color)
        };

        let mut extra = [[0.0_f32; 4]; 32];
        extra[0] = [
            if palette_tex.is_some() {
                palette_row.map_or(-1.0, f32::from)
            } else {
                -1.0
            },
            surface_blend_code_f32(blend),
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
        let ubo_size = u64::try_from(std::mem::size_of::<MaterialEffectUniform2d>()).unwrap_or(560);
        let slice = self.write_effect_ring(gpu, &uniform)?;
        let pal_handle = palette_tex.unwrap_or(self.dummy_palette_tex);
        let bg0 = gpu.create_bind_group(&BindGroupDesc {
            label: format!("material2d_enc_surface_bg0_{id}"),
            layout: self.surface_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(source_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: slice.buffer,
                        offset: slice.offset,
                        size: Some(ubo_size),
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(pal_handle),
                },
            ],
        })?;
        self.in_flight_bgs[self.frame_slot].push(bg0);

        let clear_full_page = dx == 0 && dy == 0 && fw == out_w && fh == out_h;
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: format!("material2d_enc_surface_{id}"),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(out_tex),
                    resolve_target: None,
                    load: if clear_full_page {
                        LoadOp::Clear(engine_gpu::ClearColor::TRANSPARENT)
                    } else {
                        LoadOp::Load
                    },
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
        )
    }

    /// Destroys all GPU pipelines, shaders, textures, layouts, and buffers owned by this library.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for slot in &mut self.in_flight_bgs {
            for bg in slot.drain(..) {
                let _ = gpu.destroy_bind_group(bg);
            }
        }
        for slot in &mut self.in_flight_rings {
            for (_, ring) in slot.drain(..) {
                let _ = ring.destroy(gpu);
            }
        }
        for slot in &mut self.in_flight_textures {
            for (_, tex) in slot.drain(..) {
                let _ = gpu.destroy_texture(tex);
            }
        }
        for slot in &mut self.in_flight_programs {
            for (_, prog) in slot.drain(..) {
                prog.destroy(gpu);
            }
        }
        if let Some(ring) = self.ubo_ring.take() {
            ring.destroy(gpu)?;
        }
        for (tex, _, _, _) in self.post_scratch_pool.drain(..) {
            let _ = gpu.destroy_texture(tex);
        }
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
