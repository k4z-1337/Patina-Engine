//! 3D-LUT colour grade of the internal scene or the combined native 3D frame.
//!
//! LUT strip: an [`ImageAsset`] `N*N` wide, `N` tall (`2 <= N <= 45`, so the strip stays within
//! the 2048 px WebGL2 downlevel texture limit; default 32 = 1024x32). Texel `(b*N + r, g)`
//! (row 0 on top) holds the output for input node `(r, g, b)`; node `i` sits at byte
//! [`grade_lut_node`]`(i, N)`. Grading maps raw sRGB bytes to bytes, trilinear between the 8
//! surrounding nodes at their byte positions (identity and affine strips are exact).

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};
use engine_assets::{AssetServer, Handle, ImageAsset};
use glam::UVec2;

use crate::gpu::GpuContext;
use crate::look::GradeSettings;
use crate::scene_cache::{PerSlot, SlotMask, SlotRef};
use crate::scene_target::SceneTarget;
use crate::sprite_batch::{GpuTexture, upload_texture};

pub(crate) const GRADE_WGSL: &str = concat!(
    include_str!("shaders/fullscreen.wgsl"),
    "\n",
    include_str!("shaders/grade.wgsl")
);
/// Default cube size (32^3, a 1024x32 strip).
pub const GRADE_LUT_DEFAULT_SIZE: u32 = 32;
/// Largest accepted cube size: `45 * 45 = 2025` keeps the strip within the 2048 px texture
/// limit that WebGL2 guarantees (ADR-0002 §1).
pub const GRADE_LUT_MAX_SIZE: u32 = 45;

/// Byte value of node `i` on an `n`-node axis: `round(i * 255 / (n - 1))`, ties up.
pub fn grade_lut_node(i: u32, n: u32) -> u8 {
    ((i * 510 + (n - 1)) / (2 * (n - 1))) as u8
}

/// `Some(N)` when `lut` is a valid `N*N x N` RGBA8 strip.
pub fn grade_lut_size(lut: &ImageAsset) -> Option<u32> {
    let n = lut.height;
    ((2..=GRADE_LUT_MAX_SIZE).contains(&n)
        && lut.width == n * n
        && lut.rgba8.len() == (n * n * n * 4) as usize)
        .then_some(n)
}

/// Bakes an `n`-node strip from `f` evaluated at every node (`f` sees raw sRGB bytes).
pub fn grade_lut_from_fn(n: u32, f: impl Fn([u8; 3]) -> [u8; 3]) -> ImageAsset {
    assert!(
        (2..=GRADE_LUT_MAX_SIZE).contains(&n),
        "grade LUT size {n} outside 2..={GRADE_LUT_MAX_SIZE}"
    );
    let mut rgba8 = Vec::with_capacity((n * n * n * 4) as usize);
    for g in 0..n {
        for b in 0..n {
            for r in 0..n {
                let [or, og, ob] = f([
                    grade_lut_node(r, n),
                    grade_lut_node(g, n),
                    grade_lut_node(b, n),
                ]);
                rgba8.extend_from_slice(&[or, og, ob, 255]);
            }
        }
    }
    ImageAsset {
        width: n * n,
        height: n,
        rgba8,
    }
}

/// The neutral strip (a starting point for artist-edited LUTs).
pub fn grade_lut_identity(n: u32) -> ImageAsset {
    grade_lut_from_fn(n, |rgb| rgb)
}

/// Outdoor daylight `meadow_day` grade curve (warm highlights, cool shadows, contrast ×1.08).
/// Byte-exact with Pillow's Rec. 601 `RGB -> L`, `Image.composite` DIV255 blend, and contrast curve
/// across all `2^24` sRGB inputs.
pub fn meadow_day_rgb([r, g, b]: [u8; 3]) -> [u8; 3] {
    // Pillow RGB->L: Rec. 601 in 16-bit fixed point, rounded.
    let luma = (u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471 + 0x8000) >> 16;
    // Warm weight: 255 above luma 120, else int(L*2.1): a soft ramp, not a hard switch.
    let m = if luma > 120 {
        255
    } else {
        (f64::from(luma) * 2.1) as u32
    };
    let lin = |v: u8, k: f64, add: f64| ((f64::from(v) * k + add) as u32).min(255);
    let warm = [lin(r, 1.04, 4.0), lin(g, 1.02, 2.0), lin(b, 0.96, 0.0)];
    let cool = [lin(r, 0.90, 0.0), lin(g, 0.95, 0.0), lin(b, 1.06, 6.0)];
    // Image.composite(warm, cool, mask): Pillow's rounded DIV255 blend.
    let mix = |c: u32, w: u32| {
        let x = c * (255 - m) + w * m + 128;
        ((x >> 8) + x) >> 8
    };
    let contrast = |v: u32| (((f64::from(v) - 128.0) * 1.08 + 128.0) as i32).clamp(0, 255) as u8;
    [0, 1, 2].map(|k| contrast(mix(cool[k], warm[k])))
}

/// CPU mirror of one LUT lookup (same maths as `fs_grade`).
pub fn grade_lut_lookup(lut: &ImageAsset, rgb: [u8; 3]) -> Option<[u8; 3]> {
    grade_apply(lut, None, 0.0, 1.0, rgb)
}

/// CPU mirror of `fs_grade`. `lut_b` is ignored unless `blend > 0` and it has the same `N`.
#[doc(hidden)]
pub fn grade_apply(
    lut_a: &ImageAsset,
    lut_b: Option<&ImageAsset>,
    blend: f32,
    strength: f32,
    rgb: [u8; 3],
) -> Option<[u8; 3]> {
    let n = grade_lut_size(lut_a)?;
    let blend = blend.clamp(0.0, 1.0);
    let lut_b = lut_b.filter(|b| blend > 0.0 && grade_lut_size(b) == Some(n));
    let n = n as i32;
    let v = rgb.map(i32::from);
    let axes = [lut_axis(v[0], n), lut_axis(v[1], n), lut_axis(v[2], n)];
    let mut graded = trilinear(lut_a, n, axes);
    if let Some(b) = lut_b {
        graded = lerp3(graded, trilinear(b, n, axes), blend);
    }
    let mixed = lerp3(
        v.map(|c| c as f32 / 255.0),
        graded,
        strength.clamp(0.0, 1.0),
    );
    Some(mixed.map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8))
}

fn lut_axis(v: i32, n: i32) -> (i32, f32) {
    let i0 = (v * (n - 1) / 255).min(n - 2);
    let node = |i: i32| (i * 510 + (n - 1)) / (2 * (n - 1));
    let (x0, x1) = (node(i0), node(i0 + 1));
    (i0, (v - x0) as f32 / (x1 - x0) as f32)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] * (1.0 - t) + b[k] * t)
}

fn trilinear(lut: &ImageAsset, n: i32, [(r, fr), (g, fg), (b, fb)]: [(i32, f32); 3]) -> [f32; 3] {
    let at = |r: i32, g: i32, b: i32| {
        let i = (g as usize * lut.width as usize + (b * n + r) as usize) * 4;
        [0, 1, 2].map(|k| f32::from(lut.rgba8[i + k]) / 255.0)
    };
    let c00 = lerp3(at(r, g, b), at(r + 1, g, b), fr);
    let c10 = lerp3(at(r, g + 1, b), at(r + 1, g + 1, b), fr);
    let c01 = lerp3(at(r, g, b + 1), at(r + 1, g, b + 1), fr);
    let c11 = lerp3(at(r, g + 1, b + 1), at(r + 1, g + 1, b + 1), fr);
    lerp3(lerp3(c00, c10, fg), lerp3(c01, c11, fg), fb)
}

/// Uniform of `grade.wgsl` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct GradeUniform {
    pub blend: f32,
    pub strength: f32,
    pub lut_size: u32,
    pub bypass: f32,
}

#[derive(Debug)]
struct LutTexture {
    texture: GpuTexture,
    size: u32,
}

/// A slot's scratch copy and its bind group, keyed by the two LUT ids.
/// Both match the dimensions of the input to this grade.
#[derive(Debug)]
struct GradeSlot {
    /// The slot id (`SlotRef::id`) the entry was built for.
    id: u64,
    size: UVec2,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    share: Option<wgpu::TextureView>,
    bind_group: Option<((u64, u64), wgpu::BindGroup)>,
}

/// GPU state of the grade (created lazily by `LookPasses`).
#[derive(Debug)]
pub(crate) struct GradePass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    slots: PerSlot<GradeSlot>,
    current: usize,
    luts: HashMap<u64, LutTexture>,
    rejected: HashSet<u64>,
    ready: bool,
    bypass: f32,
    allocations: u64,
}

impl GradePass {
    pub(crate) fn new(gpu: &GpuContext) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grade_shader"),
            source: wgpu::ShaderSource::Wgsl(GRADE_WGSL.into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                texture(1), // scratch copy of the scene
                texture(2), // lut_a
                texture(3), // lut_b (lut_a again when unused)
                texture(4), // lamp share in Lit; unused at bypass zero
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grade_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("grade_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_grade"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SceneTarget::COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade_uniform"),
            size: std::mem::size_of::<GradeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            uniform,
            slots: PerSlot::default(),
            current: 0,
            luts: HashMap::new(),
            rejected: HashSet::new(),
            ready: false,
            bypass: 0.0,
            allocations: 0,
        }
    }

    /// Drops a cached LUT (called through `LookPasses::invalidate_image`).
    pub(crate) fn invalidate_image(&mut self, image: u64) {
        self.luts.remove(&image);
        self.rejected.remove(&image);
        for slot in self.slots.iter_mut() {
            if slot
                .bind_group
                .as_ref()
                .is_some_and(|((a, b), _)| *a == image || *b == image)
            {
                slot.bind_group = None;
            }
        }
    }

    /// Drops the scratch textures and bind groups of the evicted scene-cache slots.
    pub(crate) fn evict_slots(&mut self, mask: SlotMask) {
        self.slots.evict(mask);
    }

    /// Scratch textures and bind groups created so far.
    pub(crate) fn allocations(&self) -> u64 {
        self.allocations
    }

    /// Bytes of the scratch and lamp-share textures held, in all slots.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn target_bytes(&self) -> u64 {
        use crate::gpu::texture_bytes;
        self.slots
            .iter()
            .map(|slot| {
                texture_bytes(&slot.texture)
                    + slot
                        .share
                        .as_ref()
                        .map_or(0, |view| texture_bytes(view.texture()))
            })
            .sum()
    }

    fn ensure_lut(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<ImageAsset>,
        assets: &AssetServer,
    ) -> Option<u32> {
        let id = handle.id().raw();
        if let Some(lut) = self.luts.get(&id) {
            return Some(lut.size);
        }
        if self.rejected.contains(&id) {
            return None;
        }
        let asset = assets.get(handle)?; // not loaded yet: retry next frame
        let uploaded = grade_lut_size(asset).and_then(|n| {
            upload_texture(
                gpu,
                "grade_lut",
                UVec2::new(asset.width, asset.height),
                wgpu::TextureFormat::Rgba8Unorm,
                &asset.rgba8,
            )
            .map(|t| (n, t))
        });
        let Some((size, texture)) = uploaded else {
            log::warn!(
                "engine_render: grade LUT {id} is not an N*N x N RGBA8 strip (2 <= N <= {GRADE_LUT_MAX_SIZE}) within the texture limit; grade skipped"
            );
            self.rejected.insert(id);
            return None;
        };
        self.luts.insert(id, LutTexture { texture, size });
        Some(size)
    }

    /// Prepare the scratch copy at the actual input texture size.
    pub(crate) fn prepare(
        &mut self,
        gpu: &GpuContext,
        #[cfg(not(feature = "mesh3d"))] scene: &SceneTarget,
        #[cfg(feature = "mesh3d")] size: UVec2,
        slot: SlotRef,
        s: &GradeSettings,
        assets: &AssetServer,
        bypass: f32,
    ) -> bool {
        self.ready = false;
        self.bypass = bypass.clamp(0.0, 1.0);
        self.current = slot.index;
        let Some(lut_a) = s.lut.as_ref() else {
            return false;
        };
        let Some(n) = self.ensure_lut(gpu, lut_a, assets) else {
            return false;
        };
        let a_id = lut_a.id().raw();
        let blend = s.blend.clamp(0.0, 1.0);
        let b_id = match s.lut_b.as_ref().filter(|_| blend > 0.0) {
            Some(h) => match self.ensure_lut(gpu, h, assets) {
                Some(nb) if nb == n => Some(h.id().raw()),
                Some(_) => {
                    log::warn!("engine_render: grade lut_b size differs from lut; ignored");
                    None
                }
                None => None,
            },
            None => None,
        };
        #[cfg(not(feature = "mesh3d"))]
        let size = scene.size();
        let stale = self
            .slots
            .get(slot.index)
            .is_none_or(|g| g.id != slot.id || g.size != size);
        if stale {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("grade_scratch"),
                size: wgpu::Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SceneTarget::COLOR_FORMAT,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.slots.set(
                slot.index,
                GradeSlot {
                    id: slot.id,
                    size,
                    texture,
                    view,
                    share: None,
                    bind_group: None,
                },
            );
            self.allocations += 1;
        }
        let (key, luts) = ((a_id, b_id.unwrap_or(a_id)), &self.luts);
        let Some(entry) = self.slots.get_mut(slot.index) else {
            return false;
        };
        if self.bypass > 0.0 && entry.share.is_none() {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("lit_grade_share"),
                size: wgpu::Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            entry.share = Some(texture.create_view(&Default::default()));
            entry.bind_group = None;
            self.allocations += 1;
        }
        if entry.bind_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let scratch_view = &entry.view;
            let view = |id: u64| &luts[&id].texture.view;
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grade_bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scratch_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(view(key.0)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(view(key.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            entry.share.as_ref().unwrap_or_else(|| view(key.0)),
                        ),
                    },
                ],
            });
            entry.bind_group = Some((key, bind_group));
            self.allocations += 1;
        }
        let uniform = GradeUniform {
            blend: if b_id.is_some() { blend } else { 0.0 },
            strength: s.strength.clamp(0.0, 1.0),
            lut_size: n,
            bypass: self.bypass,
        };
        gpu.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        // Keep only the strips in use (128 KiB each at N=32); region/period switches re-upload once.
        // Keep the configured lut_b resident even while unused (blend 0 or size mismatch); evicting it
        // here would re-upload it, and re-log the mismatch warning, every frame.
        let keep_b = s.lut_b.as_ref().map(|h| h.id().raw());
        self.luts.retain(|id, _| *id == a_id || Some(*id) == keep_b);
        self.ready = true;
        true
    }

    pub fn release_lamp_shares(&mut self) {
        for slot in self.slots.iter_mut() {
            if slot.share.take().is_some() {
                slot.bind_group = None;
            }
        }
        self.bypass = 0.0;
    }
    pub fn share_view(&self) -> Option<&wgpu::TextureView> {
        if self.ready && self.bypass > 0.0 {
            self.slots.get(self.current)?.share.as_ref()
        } else {
            None
        }
    }

    /// Records copy(scene -> scratch) + `grade_pass` (scratch -> scene). Returns draw calls.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, scene: &SceneTarget) -> u32 {
        let Some(GradeSlot {
            size,
            texture: scratch,
            bind_group: Some((_, bind_group)),
            ..
        }) = self.slots.get(self.current).filter(|_| self.ready)
        else {
            return 0;
        };
        encoder.copy_texture_to_texture(
            scene.color_texture().as_image_copy(),
            scratch.as_image_copy(),
            wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("grade_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene.color_view(),
                depth_slice: None,
                resolve_target: None,
                // Every texel is rewritten (no blend, no discard): Clear avoids a tile load on mobile.
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
        1
    }

    /// The resolved PostTarget uses the same raw RGBA8 format as SceneTarget.
    /// Keep the full-size viewport for the LUT's 1:1 source lookup and load the
    /// existing bars outside the aperture instead of running their colour through it.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn encode_native(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &crate::post::PostTarget,
        scissor: [u32; 4],
    ) -> u32 {
        let Some(GradeSlot {
            size,
            texture: scratch,
            bind_group: Some((_, bind_group)),
            ..
        }) = self.slots.get(self.current).filter(|_| self.ready)
        else {
            return 0;
        };
        if *size != target.size() || scissor[2] == 0 || scissor[3] == 0 {
            return 0;
        }
        encoder.copy_texture_to_texture(
            target.texture().as_image_copy(),
            scratch.as_image_copy(),
            target.texture().size(),
        );
        crate::post::fullscreen_pass(
            encoder,
            "native_grade_pass",
            target.view(),
            wgpu::LoadOp::Load,
            &self.pipeline,
            &[bind_group],
            Some(scissor),
        );
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<GradeUniform>(), 16);
        assert_eq!(std::mem::offset_of!(GradeUniform, blend), 0);
        assert_eq!(std::mem::offset_of!(GradeUniform, strength), 4);
        assert_eq!(std::mem::offset_of!(GradeUniform, lut_size), 8);
        assert_eq!(std::mem::offset_of!(GradeUniform, bypass), 12);
    }

    #[test]
    fn lut_nodes_bracket_every_byte() {
        for n in 2..=GRADE_LUT_MAX_SIZE {
            assert_eq!(grade_lut_node(0, n), 0);
            assert_eq!(grade_lut_node(n - 1, n), 255);
            for i in 0..n - 1 {
                assert!(grade_lut_node(i, n) < grade_lut_node(i + 1, n));
            }
            for v in 0..=255i32 {
                let (i0, f) = lut_axis(v, n as i32);
                let x0 = i32::from(grade_lut_node(i0 as u32, n));
                let x1 = i32::from(grade_lut_node(i0 as u32 + 1, n));
                assert!(x0 <= v && v <= x1, "n={n}, v={v}: x0={x0}, x1={x1}");
                assert!((0.0..=1.0).contains(&f), "n={n}, v={v}: f={f}");
            }
        }
    }

    #[test]
    fn strip_layout_is_b_major_columns() {
        let strip = grade_lut_from_fn(4, |c| c);
        assert_eq!((strip.width, strip.height), (16, 4));
        for g in 0..4u32 {
            for b in 0..4u32 {
                for r in 0..4u32 {
                    let i = ((g * 16 + b * 4 + r) * 4) as usize;
                    assert_eq!(
                        &strip.rgba8[i..i + 4],
                        &[
                            grade_lut_node(r, 4),
                            grade_lut_node(g, 4),
                            grade_lut_node(b, 4),
                            255
                        ]
                    );
                }
            }
        }
    }

    #[test]
    fn identity_and_affine_luts_are_exact() {
        for n in [32u32, 2] {
            let id = grade_lut_identity(n);
            let perm = grade_lut_from_fn(n, |[r, g, b]| [b, 255 - r, g]);
            for r in (0..=255u8).step_by(5) {
                for g in (0..=255u8).step_by(7) {
                    for b in (0..=255u8).step_by(11) {
                        let c = [r, g, b];
                        assert_eq!(grade_lut_lookup(&id, c), Some(c), "id n={n} {c:?}");
                        assert_eq!(
                            grade_lut_lookup(&perm, c),
                            Some([b, 255 - r, g]),
                            "perm n={n} {c:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn size_validation() {
        let make = |w: u32, h: u32, len: usize| ImageAsset {
            width: w,
            height: h,
            rgba8: vec![0; len],
        };
        assert_eq!(grade_lut_size(&make(30, 30, 30 * 30 * 4)), None);
        assert_eq!(grade_lut_size(&make(1, 1, 4)), None);
        assert_eq!(grade_lut_size(&make(2116, 46, 2116 * 46 * 4)), None);
        assert_eq!(grade_lut_size(&make(1024, 32, 1024 * 32 * 4 - 4)), None);
        assert_eq!(grade_lut_size(&make(1024, 32, 1024 * 32 * 4)), Some(32));
        assert_eq!(grade_lut_size(&make(2025, 45, 2025 * 45 * 4)), Some(45));
    }

    #[test]
    fn blend_strength_endpoints() {
        let lut_a = grade_lut_from_fn(8, |[r, g, b]| [255 - r, g, b]);
        let lut_b = grade_lut_from_fn(8, |[r, g, b]| [r, 255 - g, 255 - b]);
        let wrong_size = grade_lut_identity(4);
        let c = [40, 100, 210];
        // strength 0 -> ungraded input
        assert_eq!(grade_apply(&lut_a, Some(&lut_b), 0.5, 0.0, c), Some(c));
        // blend 0 -> pure lut_a
        assert_eq!(
            grade_apply(&lut_a, Some(&lut_b), 0.0, 1.0, c),
            Some([215, 100, 210])
        );
        // blend 1 -> pure lut_b
        assert_eq!(
            grade_apply(&lut_a, Some(&lut_b), 1.0, 1.0, c),
            Some([40, 155, 45])
        );
        // mismatched lut_b size -> ignored, falls back to lut_a
        assert_eq!(
            grade_apply(&lut_a, Some(&wrong_size), 1.0, 1.0, c),
            Some([215, 100, 210])
        );
    }

    #[test]
    fn meadow_day_matches_reference_samples_and_pinned_strip() {
        let samples: &[([u8; 3], [u8; 3])] = &[
            ([0, 0, 0], [0, 0, 0]),
            ([255, 255, 255], [255, 255, 253]),
            ([26, 22, 38], [16, 12, 37]),
            ([120, 120, 120], [128, 123, 113]),
            ([121, 121, 121], [129, 124, 115]),
            ([126, 185, 83], [135, 194, 75]),
            ([218, 177, 108], [238, 186, 101]),
            ([120, 90, 70], [123, 88, 65]),
            ([255, 0, 0], [254, 0, 0]),
        ];
        for &(inp, want) in samples {
            assert_eq!(meadow_day_rgb(inp), want, "sample {inp:?}");
        }

        let strip = grade_lut_from_fn(GRADE_LUT_DEFAULT_SIZE, meadow_day_rgb);
        assert_eq!((strip.width, strip.height), (1024, 32));
        let checksum: u64 = strip
            .rgba8
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u64 + 1) * u64::from(b))
            .sum();
        assert_eq!(checksum, 1_483_411_827_710);
        assert_eq!(grade_lut_lookup(&strip, [26, 22, 38]), Some([16, 12, 36]));

        // Reference budget across grid {0, 4, ..., 252, 255}^3: max <= 3, mean < 0.28.
        let mut grid: Vec<u8> = (0..=252).step_by(4).collect();
        grid.push(255);
        let mut max_err = 0u32;
        let mut sum_err = 0u64;
        let mut count = 0u64;
        for &r in &grid {
            for &g in &grid {
                for &b in &grid {
                    let exact = meadow_day_rgb([r, g, b]);
                    let approx = grade_lut_lookup(&strip, [r, g, b]).unwrap();
                    for k in 0..3 {
                        let d = exact[k].abs_diff(approx[k]) as u32;
                        max_err = max_err.max(d);
                        sum_err += u64::from(d);
                        count += 1;
                    }
                }
            }
        }
        let mean_err = sum_err as f64 / count as f64;
        assert!(max_err <= 3, "max_err={max_err}");
        assert!(mean_err < 0.28, "mean_err={mean_err}");
    }
}
