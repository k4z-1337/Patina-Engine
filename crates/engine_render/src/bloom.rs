//! `PostBloom`: dual-filter Kawase bloom on the world grid or native output pixels.

use bytemuck::{Pod, Zeroable};
use glam::{IVec2, UVec2, Vec2};

use crate::gpu::GpuContext;
use crate::look::BloomSettings;
use crate::post::{PostTarget, fullscreen_pass, fullscreen_pipeline, next_generation};
use crate::scene_cache::{PerSlot, SlotMask, SlotRef};

#[cfg(not(feature = "mesh3d"))]
pub(crate) const BLOOM_WGSL: &str = concat!(
    include_str!("shaders/fullscreen.wgsl"),
    "\n",
    include_str!("shaders/post_common.wgsl"),
    "\n",
    include_str!("shaders/bloom.wgsl")
);

/// World-aligned grid anchor in `SceneTarget` texels (`rem_euclid` against `density << (levels - 1)`).
pub fn bloom_anchor(target_origin_texels: IVec2, density: u32, levels: u32) -> IVec2 {
    let p = (density.max(1) << (levels.clamp(1, 6) - 1)) as i32;
    target_origin_texels.rem_euclid(IVec2::splat(p))
}

/// Level sizes; L0 is sized for the worst-case anchor so it never reallocates while scrolling.
pub fn bloom_level_sizes(scene_target_size: UVec2, density: u32, levels: u32) -> Vec<UVec2> {
    let d = density.max(1);
    let n = levels.clamp(1, 6);
    let p = d << (n - 1);
    let mut s = UVec2::new(
        (scene_target_size.x + p).div_ceil(d),
        (scene_target_size.y + p).div_ceil(d),
    );
    let mut out = vec![s];
    for _ in 1..n {
        s = UVec2::new(s.x.div_ceil(2), s.y.div_ceil(2)).max(UVec2::ONE);
        out.push(s);
    }
    out
}

/// `struct BloomParams` in `bloom.wgsl` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BloomUniform {
    pub anchor: [i32; 2],
    pub density: i32,
    pub threshold: f32,
    pub down_offset: f32,
    pub up_offset: f32,
    pub _pad: [f32; 2],
}

/// CPU mirror of `fs_bloom_bright`.
#[doc(hidden)]
pub fn bloom_bright_cpu(
    l0_size: UVec2,
    density: u32,
    anchor: IVec2,
    threshold: f32,
    scene: impl Fn(IVec2) -> Option<[f32; 3]>,
) -> Vec<[f32; 3]> {
    let d = density.max(1) as i32;
    let inv = 1.0 / (d * d) as f32;
    let mut out = Vec::with_capacity((l0_size.x * l0_size.y) as usize);
    for jy in 0..l0_size.y as i32 {
        for jx in 0..l0_size.x as i32 {
            let mut sum = [0.0f32; 3];
            for dy in 0..d {
                for dx in 0..d {
                    let t = IVec2::new(jx * d - anchor.x + dx, jy * d - anchor.y + dy);
                    if let Some(c) = scene(t) {
                        let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                        if luma > threshold {
                            sum[0] += c[0];
                            sum[1] += c[1];
                            sum[2] += c[2];
                        }
                    }
                }
            }
            out.push([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
        }
    }
    out
}

fn quantize_u8(buf: &mut [[f32; 3]]) {
    for px in buf {
        *px = px.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() / 255.0);
    }
}

/// Bilinear sample with `ClampToEdge` at texel-space coordinate `texel` (centres at `i + 0.5`).
#[doc(hidden)]
pub fn bloom_sample_cpu(glow: &[[f32; 3]], size: UVec2, texel: Vec2) -> [f32; 3] {
    let (w, h) = (size.x.max(1), size.y.max(1));
    let sx = (texel.x - 0.5).clamp(0.0, (w - 1) as f32);
    let sy = (texel.y - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
    let at = |x: u32, y: u32| glow[(y * w + x) as usize];
    let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    [0, 1, 2].map(|k| {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bot = c[k] * (1.0 - fx) + d[k] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// CPU mirror of the dual-filter downsample + upsample chain (`quantize` rounds each pass to `u8`).
#[doc(hidden)]
pub fn bloom_blur_cpu(
    l0: &[[f32; 3]],
    sizes: &[UVec2],
    down_offset: f32,
    up_offset: f32,
    quantize: bool,
) -> Vec<[f32; 3]> {
    if sizes.is_empty() {
        return Vec::new();
    }
    let mut chain: Vec<Vec<[f32; 3]>> = Vec::with_capacity(sizes.len());
    let mut first = l0.to_vec();
    if quantize {
        quantize_u8(&mut first);
    }
    chain.push(first);

    for i in 0..sizes.len() - 1 {
        let src = &chain[i];
        let src_sz = sizes[i];
        let dst_sz = sizes[i + 1];
        let o = down_offset;
        let mut dst = Vec::with_capacity((dst_sz.x * dst_sz.y) as usize);
        for y in 0..dst_sz.y {
            for x in 0..dst_sz.x {
                let c = Vec2::new((x as f32 + 0.5) * 2.0, (y as f32 + 0.5) * 2.0);
                let t0 = bloom_sample_cpu(src, src_sz, c);
                let t1 = bloom_sample_cpu(src, src_sz, c + Vec2::new(-o, -o));
                let t2 = bloom_sample_cpu(src, src_sz, c + Vec2::new(o, -o));
                let t3 = bloom_sample_cpu(src, src_sz, c + Vec2::new(-o, o));
                let t4 = bloom_sample_cpu(src, src_sz, c + Vec2::new(o, o));
                dst.push([0, 1, 2].map(|k| (4.0 * t0[k] + t1[k] + t2[k] + t3[k] + t4[k]) / 8.0));
            }
        }
        if quantize {
            quantize_u8(&mut dst);
        }
        chain.push(dst);
    }

    for i in (0..sizes.len() - 1).rev() {
        let src_sz = sizes[i + 1];
        let dst_sz = sizes[i];
        let u = up_offset;
        let mut dst = Vec::with_capacity((dst_sz.x * dst_sz.y) as usize);
        {
            let src = &chain[i + 1];
            for y in 0..dst_sz.y {
                for x in 0..dst_sz.x {
                    let c = Vec2::new((x as f32 + 0.5) * 0.5, (y as f32 + 0.5) * 0.5);
                    let a0 = bloom_sample_cpu(src, src_sz, c + Vec2::new(-2.0 * u, 0.0));
                    let a1 = bloom_sample_cpu(src, src_sz, c + Vec2::new(2.0 * u, 0.0));
                    let a2 = bloom_sample_cpu(src, src_sz, c + Vec2::new(0.0, -2.0 * u));
                    let a3 = bloom_sample_cpu(src, src_sz, c + Vec2::new(0.0, 2.0 * u));
                    let d0 = bloom_sample_cpu(src, src_sz, c + Vec2::new(-u, -u));
                    let d1 = bloom_sample_cpu(src, src_sz, c + Vec2::new(u, -u));
                    let d2 = bloom_sample_cpu(src, src_sz, c + Vec2::new(-u, u));
                    let d3 = bloom_sample_cpu(src, src_sz, c + Vec2::new(u, u));
                    dst.push([0, 1, 2].map(|k| {
                        (a0[k] + a1[k] + a2[k] + a3[k] + 2.0 * (d0[k] + d1[k] + d2[k] + d3[k]))
                            / 12.0
                    }));
                }
            }
        }
        if quantize {
            quantize_u8(&mut dst);
        }
        chain[i] = dst;
    }

    chain.swap_remove(0)
}

#[derive(Debug)]
struct BloomLevel {
    size: UVec2,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    src_bg: wgpu::BindGroup,
}

/// The level chain of one scene-cache slot (its sizes follow the slot's scene size).
#[derive(Debug)]
struct BloomLevels {
    /// The slot id (`SlotRef::id`) the chain was built for.
    id: u64,
    spec: (UVec2, u32, u32),
    levels: Vec<BloomLevel>,
    /// Process-wide unique; keys the post resolve bind group that reads level 0.
    generation: u64,
}

#[derive(Debug)]
pub(crate) struct BloomChain {
    globals_bgl: wgpu::BindGroupLayout,
    src_bgl: wgpu::BindGroupLayout,
    bright_pipeline: wgpu::RenderPipeline,
    #[cfg(feature = "mesh3d")]
    native: native::NativeBright,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    globals_bg: Option<wgpu::BindGroup>,
    post_src_bg: Option<(u64, wgpu::BindGroup)>,
    slots: PerSlot<BloomLevels>,
    current: usize,
    allocations: u64,
}

impl BloomChain {
    pub(crate) fn new(gpu: &GpuContext) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post_bloom_shader"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_globals_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(96),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
            ],
        });
        let src_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_src_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layouts = [Some(&globals_bgl), Some(&src_bgl)];
        let bright_pipeline = fullscreen_pipeline(
            device,
            "bloom_bright_pipeline",
            &shader,
            &layouts,
            "fs_bloom_bright",
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        );
        let down_pipeline = fullscreen_pipeline(
            device,
            "bloom_down_pipeline",
            &shader,
            &layouts,
            "fs_bloom_down",
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        );
        let up_pipeline = fullscreen_pipeline(
            device,
            "bloom_up_pipeline",
            &shader,
            &layouts,
            "fs_bloom_up",
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        );
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_uniform"),
            size: std::mem::size_of::<BloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            globals_bgl,
            src_bgl,
            bright_pipeline,
            #[cfg(feature = "mesh3d")]
            native: native::NativeBright::new(shader),
            down_pipeline,
            up_pipeline,
            uniform,
            globals_bg: None,
            post_src_bg: None,
            slots: PerSlot::default(),
            current: 0,
            allocations: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        gpu: &GpuContext,
        settings: &BloomSettings,
        slot: SlotRef,
        scene_target_size: UVec2,
        density: u32,
        target_origin_texels: IVec2,
        post_target: &PostTarget,
        post_view_buffer: &wgpu::Buffer,
        linear: &wgpu::Sampler,
        #[cfg(feature = "mesh3d")] native_3d: bool,
    ) -> (UVec2, IVec2, u32) {
        let n = settings.levels.clamp(1, 6);
        #[cfg(feature = "mesh3d")]
        let (slot, scene_target_size, target_origin_texels) = self.select_grid(
            gpu,
            native_3d,
            post_target,
            slot,
            scene_target_size,
            target_origin_texels,
        );
        let key = (scene_target_size, density.max(1), n);
        self.current = slot.index;
        if self
            .slots
            .get(slot.index)
            .is_none_or(|s| s.id != slot.id || s.spec != key)
        {
            #[cfg(feature = "mesh3d")]
            let sizes = self.native.sizes(scene_target_size, density, n);
            #[cfg(not(feature = "mesh3d"))]
            let sizes = bloom_level_sizes(scene_target_size, density, n);
            let levels = sizes
                .into_iter()
                .enumerate()
                .map(|(i, sz)| {
                    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("bloom_level"),
                        size: wgpu::Extent3d {
                            width: sz.x,
                            height: sz.y,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let src_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(if i == 0 {
                            "bloom_l0_src_bg"
                        } else {
                            "bloom_level_src_bg"
                        }),
                        layout: &self.src_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(linear),
                            },
                        ],
                    });
                    BloomLevel {
                        size: sz,
                        texture,
                        view,
                        src_bg,
                    }
                })
                .collect();
            self.slots.set(
                slot.index,
                BloomLevels {
                    id: slot.id,
                    spec: key,
                    levels,
                    generation: next_generation(),
                },
            );
            self.allocations += 1;
        }

        if self.globals_bg.is_none() {
            self.globals_bg = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom_globals_bg"),
                layout: &self.globals_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: post_view_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.uniform.as_entire_binding(),
                    },
                ],
            }));
        }

        if self
            .post_src_bg
            .as_ref()
            .is_none_or(|(g, _)| *g != post_target.generation())
        {
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom_post_src_bg"),
                layout: &self.src_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(post_target.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(linear),
                    },
                ],
            });
            self.post_src_bg = Some((post_target.generation(), bg));
        }

        let anchor = bloom_anchor(target_origin_texels, density, n);
        let u = BloomUniform {
            anchor: anchor.to_array(),
            density: density.max(1) as i32,
            threshold: settings.threshold,
            down_offset: settings.down_offset,
            up_offset: settings.up_offset,
            _pad: [0.0; 2],
        };
        gpu.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        let l0 = self.levels().first().map_or(UVec2::ONE, |level| level.size);
        (l0, anchor, n)
    }

    /// The level chain of the last prepared slot.
    fn levels(&self) -> &[BloomLevel] {
        self.slots
            .get(self.current)
            .map_or(&[][..], |s| s.levels.as_slice())
    }

    /// Threshold the selected grid, then downsample and accumulate back into L0.
    /// The dual filter uses the same passes for both grids.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        let (Some(globals_bg), Some((_, post_bg))) = (&self.globals_bg, &self.post_src_bg) else {
            return 0;
        };
        let levels = self.levels();
        if levels.is_empty() {
            return 0;
        }
        let n = levels.len();
        let bright = &self.bright_pipeline;
        #[cfg(feature = "mesh3d")]
        let bright = self.native.pipeline(bright);
        fullscreen_pass(
            encoder,
            "bloom_bright_pass",
            &levels[0].view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            bright,
            &[globals_bg, post_bg],
            None,
        );
        for i in 0..n - 1 {
            fullscreen_pass(
                encoder,
                "bloom_down_pass",
                &levels[i + 1].view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &self.down_pipeline,
                &[globals_bg, &levels[i].src_bg],
                None,
            );
        }
        for i in (0..n - 1).rev() {
            fullscreen_pass(
                encoder,
                "bloom_up_pass",
                &levels[i].view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &self.up_pipeline,
                &[globals_bg, &levels[i + 1].src_bg],
                None,
            );
        }
        // prepare limits the chain to six levels and at most eleven draws.
        (2 * n - 1) as u32
    }

    /// The generation of the last prepared slot's chain (0 before the first `prepare`).
    pub(crate) fn generation(&self) -> u64 {
        self.slots.get(self.current).map_or(0, |s| s.generation)
    }

    pub(crate) fn level0_view(&self) -> Option<&wgpu::TextureView> {
        self.levels().first().map(|l| &l.view)
    }

    pub(crate) fn level0_texture(&self) -> Option<&wgpu::Texture> {
        self.levels().first().map(|l| &l.texture)
    }

    /// Drops the level chains of the evicted scene-cache slots.
    pub(crate) fn evict_slots(&mut self, mask: SlotMask) {
        self.slots.evict(mask);
    }

    /// Level chains (textures and their bind groups) created so far.
    pub(crate) fn allocations(&self) -> u64 {
        self.allocations
    }

    /// The bind group holds the previous colour view alive even while
    /// bloom is disabled. A new surface has a different target generation.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn retain_source(&mut self, generation: u64) {
        if self
            .post_src_bg
            .as_ref()
            .is_some_and(|(id, _)| *id != generation)
        {
            self.post_src_bg = None;
        }
    }
}

#[cfg(feature = "mesh3d")]
mod native;

// Build one shader module in either configuration. Only a native 3D frame
// compiles the extra bright-pass pipeline.
#[cfg(feature = "mesh3d")]
pub(crate) const BLOOM_NATIVE_WGSL: &str = concat!(
    include_str!("shaders/fullscreen.wgsl"),
    "\n",
    include_str!("shaders/post_common.wgsl"),
    "\n",
    include_str!("shaders/bloom.wgsl"),
    "\n",
    include_str!("shaders/bloom_native.wgsl")
);

#[cfg(feature = "mesh3d")]
pub(crate) use BLOOM_NATIVE_WGSL as BLOOM_WGSL;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_uniform_is_32_bytes() {
        assert_eq!(std::mem::size_of::<BloomUniform>(), 32);
        assert_eq!(std::mem::offset_of!(BloomUniform, anchor), 0);
        assert_eq!(std::mem::offset_of!(BloomUniform, density), 8);
        assert_eq!(std::mem::offset_of!(BloomUniform, threshold), 12);
        assert_eq!(std::mem::offset_of!(BloomUniform, down_offset), 16);
        assert_eq!(std::mem::offset_of!(BloomUniform, up_offset), 20);
    }

    #[test]
    fn bloom_level_sizes_cover_the_anchored_scene() {
        assert_eq!(
            bloom_level_sizes(UVec2::new(642, 362), 1, 3),
            vec![
                UVec2::new(646, 366),
                UVec2::new(323, 183),
                UVec2::new(162, 92)
            ]
        );
        assert_eq!(
            bloom_level_sizes(UVec2::new(1282, 722), 2, 3),
            vec![
                UVec2::new(645, 365),
                UVec2::new(323, 183),
                UVec2::new(162, 92)
            ]
        );
    }

    #[test]
    fn bloom_anchor_aligns_to_world() {
        assert_eq!(bloom_anchor(IVec2::new(-1, -1), 1, 3), IVec2::new(3, 3));
        assert_eq!(bloom_anchor(IVec2::new(5, 6), 1, 3), IVec2::new(1, 2));
        assert_eq!(bloom_anchor(IVec2::new(-1, -1), 2, 3), IVec2::new(7, 7));
    }

    fn gauss_sigma5_2d(src: &[f32], w: usize, h: usize) -> Vec<f32> {
        let mut k = [0.0f32; 41];
        let mut ksum = 0.0f32;
        for (i, kv) in k.iter_mut().enumerate() {
            let d = i as f32 - 20.0;
            *kv = (-0.5 * d * d / 25.0).exp();
            ksum += *kv;
        }
        for kv in &mut k {
            *kv /= ksum;
        }
        let mut tmp = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (i, &kv) in k.iter().enumerate() {
                    let sx = (x as isize + i as isize - 20).clamp(0, w as isize - 1) as usize;
                    acc += src[y * w + sx] * kv;
                }
                tmp[y * w + x] = acc;
            }
        }
        let mut out = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (i, &kv) in k.iter().enumerate() {
                    let sy = (y as isize + i as isize - 20).clamp(0, h as isize - 1) as usize;
                    acc += tmp[sy * w + x] * kv;
                }
                out[y * w + x] = acc;
            }
        }
        out
    }

    #[test]
    fn bloom_blur_matches_gaussian_sigma_5() {
        let sz = UVec2::new(160, 160);
        let sizes = bloom_level_sizes(UVec2::new(156, 156), 1, 3);
        assert_eq!(sizes[0], sz);

        // 1. Unit impulse at (80, 80): sum == 1 +- 1e-3, sigma in [4.75, 4.85], support <= 18 px.
        let mut impulse = vec![[0.0f32; 3]; (160 * 160) as usize];
        impulse[80 * 160 + 80] = [1.0, 1.0, 1.0];
        let resp = bloom_blur_cpu(&impulse, &sizes, 2.0, 0.5625, false);
        let sum: f32 = resp.iter().map(|c| c[0]).sum();
        assert!((sum - 1.0).abs() <= 1e-3, "sum={sum}");
        let cx: f32 = resp
            .iter()
            .enumerate()
            .map(|(i, c)| (i % 160) as f32 * c[0])
            .sum::<f32>()
            / sum;
        let var_x: f32 = resp
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let d = (i % 160) as f32 - cx;
                d * d * c[0]
            })
            .sum::<f32>()
            / sum;
        let sigma = var_x.sqrt();
        assert!(
            (4.75..=4.85).contains(&sigma),
            "expected sigma in 4.75..=4.85, got {sigma}"
        );
        for y in 0..160i32 {
            for x in 0..160i32 {
                if (x - 80).abs() > 18 || (y - 80).abs() > 18 {
                    assert_eq!(resp[(y * 160 + x) as usize][0], 0.0, "({x},{y})");
                }
            }
        }

        // 2. Blocks match sampled Gaussian sigma=5 within <= 2.0 LSB at intensity 0.35.
        for (bw, bh) in [(2usize, 2usize), (4, 4), (8, 8), (16, 6), (40, 20)] {
            for phi in [0usize, 1, 3] {
                let mut l0 = vec![[0.0f32; 3]; 160 * 160];
                let mut flat = vec![0.0f32; 160 * 160];
                let x0 = 80 - bw / 2 + phi;
                let y0 = 80 - bh / 2 + phi;
                for y in y0..y0 + bh {
                    for x in x0..x0 + bw {
                        l0[y * 160 + x] = [1.0; 3];
                        flat[y * 160 + x] = 1.0;
                    }
                }
                let chain = bloom_blur_cpu(&l0, &sizes, 2.0, 0.5625, false);
                let gauss = gauss_sigma5_2d(&flat, 160, 160);
                let max_lsb = chain
                    .iter()
                    .zip(&gauss)
                    .map(|(c, &g)| 0.35 * 255.0 * (c[0] - g).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_lsb <= 2.0,
                    "block {bw}x{bh} phi={phi}: max_lsb={max_lsb}"
                );
            }
        }
    }

    #[test]
    fn bloom_glow_is_world_anchored() {
        let scene_size = UVec2::new(82, 62);
        let sizes = bloom_level_sizes(scene_size, 1, 3);
        let render_at = |origin: i32| {
            let orig = IVec2::splat(origin);
            let anchor = bloom_anchor(orig, 1, 3);
            // Bright 4x4 block at world texels 40..44, 30..34.
            let l0 = bloom_bright_cpu(sizes[0], 1, anchor, 0.5, |t| {
                if t.x < 0 || t.y < 0 || t.x >= scene_size.x as i32 || t.y >= scene_size.y as i32 {
                    return None;
                }
                let w = orig + t;
                let on = (40..44).contains(&w.x) && (30..34).contains(&w.y);
                Some(if on { [1.0; 3] } else { [0.0; 3] })
            });
            let glow = bloom_blur_cpu(&l0, &sizes, 2.0, 0.5625, false);
            let mut samples = Vec::new();
            for wy in 22..42 {
                for wx in 32..52 {
                    let s = Vec2::new((wx - origin) as f32 + 0.5, (wy - origin) as f32 + 0.5);
                    let l = s + anchor.as_vec2();
                    samples.push(bloom_sample_cpu(&glow, sizes[0], l)[0]);
                }
            }
            samples
        };
        let base = render_at(0);
        for origin in [1, 3, 4, 7, 13] {
            let cur = render_at(origin);
            for (a, b) in base.iter().zip(&cur) {
                assert!((a - b).abs() <= 1e-4, "origin={origin}: {a} vs {b}");
            }
        }
    }
}
