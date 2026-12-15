//! Collapse compatible, already ordered RGBA runs into one instanced draw.
//! Retain the original run boundaries for shadow splits and partial draws.
use super::{GpuImage, SpriteBatch, SpriteInstance, create_sprite_pipeline};
use crate::gpu::SPRITE_ARRAY_SIZE;
use std::collections::HashMap;
use std::num::NonZeroU32;

#[derive(Debug)]
pub(super) struct TextureArray {
    layout: wgpu::BindGroupLayout,
    pub pipeline: wgpu::RenderPipeline,
    slots: HashMap<u64, u16>,
    views: Vec<wgpu::TextureView>,
    runs: Vec<u16>,
    group: Option<wgpu::BindGroup>,
}

impl TextureArray {
    pub fn new(device: &wgpu::Device, camera: &wgpu::BindGroupLayout) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite_array"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: NonZeroU32::new(u32::from(SPRITE_ARRAY_SIZE)),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let source = concat!(
            "enable wgpu_binding_array;\n",
            include_str!("../shaders/sprite.wgsl"),
            "\n",
            include_str!("../shaders/sprite_array.wgsl")
        )
        .replace("TABLE_SIZE", &SPRITE_ARRAY_SIZE.to_string());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite_array"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = create_sprite_pipeline(
            device,
            &shader,
            [camera, &layout],
            "fs_array",
            "sprite_array",
            wgpu::StencilState::default(),
        );
        Self {
            layout,
            pipeline,
            slots: HashMap::new(),
            views: Vec::new(),
            runs: Vec::new(),
            group: None,
        }
    }

    pub fn invalidate(&mut self, image: u64) {
        if self.slots.contains_key(&image) {
            self.views.clear();
            self.slots.clear();
            self.group = None;
        }
    }

    pub fn group(&self) -> Option<&wgpu::BindGroup> {
        self.group.as_ref()
    }

    /// Assign slots by first appearance, never by map iteration. Validate the
    /// whole frame before changing a single instance so fallback is lossless.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        sampler: &wgpu::Sampler,
        images: &HashMap<u64, GpuImage>,
        batches: &[SpriteBatch],
        instances: &mut [SpriteInstance],
    ) -> bool {
        self.slots.clear();
        self.runs.clear();
        let mut changed = false;
        for batch in batches {
            let next = self.slots.len();
            let slot = match self.slots.entry(batch.image) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    // Views may already differ from the bound group: drop both.
                    let Some(image) = images
                        .get(&batch.image)
                        .filter(|i| i.array_compatible && next < usize::from(SPRITE_ARRAY_SIZE))
                    else {
                        self.group = None;
                        self.views.clear();
                        return false;
                    };
                    if self.views.get(next) != Some(&image.view) {
                        self.views.truncate(next);
                        self.views.push(image.view.clone());
                        changed = true;
                    }
                    let slot = u16::try_from(next).expect("slot bounded by SPRITE_ARRAY_SIZE");
                    *e.insert(slot)
                }
            };
            self.runs.push(slot);
        }
        if self.group.is_none() || changed || self.views.len() != self.slots.len() {
            self.views.truncate(self.slots.len());
            let Some(first) = self.views.first() else {
                return false;
            };
            // Fully populate the layout without requiring partially-bound arrays.
            let mut views: Vec<_> = self.views.iter().collect();
            views.resize(usize::from(SPRITE_ARRAY_SIZE), first);
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sprite_array"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureViewArray(&views),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }
        for (batch, &slot) in batches.iter().zip(&self.runs) {
            // The range was built from these instances on this platform.
            let range = usize::try_from(batch.instances.start).expect("instance index")
                ..usize::try_from(batch.instances.end).expect("instance end");
            for instance in &mut instances[range] {
                instance.depth[1] = f32::from(slot);
            }
        }
        true
    }
}
