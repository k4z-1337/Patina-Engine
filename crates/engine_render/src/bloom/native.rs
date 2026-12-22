//! Native bloom keeps the shared filter passes, changing only the source grid.

use super::{
    BloomChain, GpuContext, IVec2, PostTarget, SlotRef, UVec2, bloom_level_sizes,
    fullscreen_pipeline,
};

impl BloomChain {
    /// Bytes of every level chain held, in all slots.
    pub(crate) fn target_bytes(&self) -> u64 {
        self.slots
            .iter()
            .flat_map(|slot| &slot.levels)
            .map(|level| crate::gpu::texture_bytes(&level.texture))
            .sum()
    }

    pub(super) fn select_grid(
        &mut self,
        gpu: &GpuContext,
        native: bool,
        post: &PostTarget,
        slot: SlotRef,
        size: UVec2,
        origin: IVec2,
    ) -> (SlotRef, UVec2, IVec2) {
        self.native
            .select(native, &gpu.device, &self.globals_bgl, &self.src_bgl);
        if native {
            // The targets share a generation counter. Rebuild the unpadded grid
            // even when a route change leaves the nominal dimensions unchanged.
            (
                SlotRef {
                    id: post.generation(),
                    ..slot
                },
                post.size(),
                IVec2::ZERO,
            )
        } else {
            (slot, size, origin)
        }
    }
}

/// Native L0 matches PostTarget exactly. No scene margin or scroll padding,
/// even if the surface is at the device's maximum texture dimension.
fn level_sizes(surface: UVec2, levels: u32) -> Vec<UVec2> {
    let mut size = surface.max(UVec2::ONE);
    let mut sizes = vec![size];
    for _ in 1..levels.clamp(1, 6) {
        size = UVec2::new(size.x.div_ceil(2), size.y.div_ceil(2));
        sizes.push(size);
    }
    sizes
}

#[derive(Debug)]
pub(super) struct NativeBright {
    shader: wgpu::ShaderModule,
    active: bool,
    pipeline: Option<wgpu::RenderPipeline>,
}

impl NativeBright {
    pub(super) fn new(shader: wgpu::ShaderModule) -> Self {
        Self {
            shader,
            active: false,
            pipeline: None,
        }
    }

    pub(super) fn sizes(&self, size: UVec2, density: u32, levels: u32) -> Vec<UVec2> {
        if self.active {
            level_sizes(size, levels)
        } else {
            bloom_level_sizes(size, density, levels)
        }
    }

    fn select(
        &mut self,
        active: bool,
        device: &wgpu::Device,
        globals: &wgpu::BindGroupLayout,
        source: &wgpu::BindGroupLayout,
    ) {
        self.active = active;
        if active {
            self.pipeline.get_or_insert_with(|| {
                fullscreen_pipeline(
                    device,
                    "bloom_bright_native_pipeline",
                    &self.shader,
                    &[Some(globals), Some(source)],
                    "fs_bloom_bright_native",
                    PostTarget::FORMAT,
                    None,
                )
            });
        }
    }

    pub(super) fn pipeline<'a>(
        &'a self,
        world: &'a wgpu::RenderPipeline,
    ) -> &'a wgpu::RenderPipeline {
        self.pipeline
            .as_ref()
            .filter(|_| self.active)
            .unwrap_or(world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_levels_fit_the_exact_surface_and_keep_odd_edge_pixels() {
        assert_eq!(level_sizes(UVec2::new(2048, 1), 1), [UVec2::new(2048, 1)]);
        assert_eq!(
            level_sizes(UVec2::new(7, 3), 6),
            [
                UVec2::new(7, 3),
                UVec2::new(4, 2),
                UVec2::new(2, 1),
                UVec2::ONE,
                UVec2::ONE,
                UVec2::ONE
            ]
        );
    }
}
