//! Cache authored frame-space albedo, then let the normal sprite, palette and tile
//! ordering, shadow and lighting passes consume it using the original atlas coordinates.
use super::{MaterialLibrary, Parameter, Stage, SurfaceParams};
use crate::{ExtractedSprite, GpuContext, SpriteBatcher, post_registry::PostPassRegistry};
use engine_assets::{AssetServer, Handle, ImageAsset};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

/// Resolved shader version and uniform parameters. Equal applications can share an atlas.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SurfaceBinding {
    program: Arc<str>,
    version: u64,
    params: SurfaceParams,
}
impl MaterialLibrary {
    pub fn surface(
        &self,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
    ) -> Result<SurfaceBinding, String> {
        let reports = self.reports.lock().unwrap();
        let entry = reports
            .entries
            .get(id)
            .ok_or_else(|| format!("{id} is not ready"))?;
        let def = entry
            .installed
            .as_ref()
            .filter(|d| d.stage == Stage::Surface)
            .ok_or_else(|| format!("{id} is not a ready surface material"))?;
        Ok(SurfaceBinding {
            program: format!("material/{id}").into(),
            version: entry.generation,
            params: SurfaceParams::new(def, overrides)?,
        })
    }
    pub fn entity_surface(&self, entity: engine_core::Entity) -> Option<&SurfaceBinding> {
        self.surface_entities.get(&entity.to_bits().get())
    }
}
/// Contiguous spans in the extracted sprite list. Tilemaps record one span when every
/// tile uses the same material. Indices follow extraction order, before painter sorting.
#[derive(Default)]
pub struct ExtractedSurfaces {
    spans: Vec<(Range<usize>, SurfaceBinding)>,
}
impl ExtractedSurfaces {
    pub(super) fn uses(&self, name: &str, revision: u64) -> bool {
        self.spans
            .iter()
            .any(|(_, b)| &*b.program == name && b.version == revision)
    }
    pub fn clear(&mut self) {
        self.spans.clear();
    }
    pub fn bind(&mut self, range: Range<usize>, binding: &SurfaceBinding) {
        if range.is_empty() {
            return;
        }
        if let Some((last, old)) = self.spans.last_mut()
            && old == binding
            && last.end == range.start
        {
            last.end = range.end;
        } else {
            self.spans.push((range, binding.clone()));
        }
    }
}
/// Maximum bytes of GPU-only authored albedo per renderer. A frame beyond budget falls back
/// to the source image. Existing CPU images and the normal asset cache are separately owned.
pub struct SurfaceBudget(pub u64);
impl Default for SurfaceBudget {
    fn default() -> Self {
        Self(64 << 20)
    }
}

// A regular atlas grid shares one page, including adjacent tile types. Two frame rectangles
// with this extent and origin remainder are disjoint or identical.
#[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
struct PageKey {
    material: SurfaceBinding,
    source: u64,
    palette: Option<(u64, u32)>,
    grain: [u32; 4],
    revision: [u64; 2],
}
struct Page {
    image: Handle<ImageAsset>,
    view: wgpu::TextureView,
    painted: BTreeSet<[u32; 2]>,
    bytes: u64,
}
#[derive(Default)]
pub(crate) struct SurfaceCache {
    pages: BTreeMap<PageKey, Page>,
    warned_budget: bool,
    pub(crate) draws: u32,
}
impl SurfaceCache {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        gpu: &GpuContext,
        registry: &PostPassRegistry,
        batcher: &mut SpriteBatcher,
        assets: &AssetServer,
        sprites: &[ExtractedSprite],
        surfaces: Option<&ExtractedSurfaces>,
        mut budget: u64,
    ) -> Option<Vec<ExtractedSprite>> {
        self.draws = 0;
        let mut previous = std::mem::take(&mut self.pages);
        let mut held: u64 = previous.values().map(|p| p.bytes).sum();
        let mut output = None;
        let mut encoder = None;
        let mut exceeded = false;
        for (span, binding) in surfaces.into_iter().flat_map(|s| &s.spans) {
            let Some((layout, program)) =
                registry.surface_program(&binding.program, binding.version)
            else {
                continue;
            };
            for i in span.start..span.end.min(sprites.len()) {
                let sprite = &sprites[i];
                let Some(source) = assets.get(&sprite.image) else {
                    continue;
                };
                let size = glam::UVec2::new(source.width, source.height);
                if size.max_element() > gpu.max_texture_dimension() {
                    continue;
                }
                let Some(rect) = crate::instance::resolve_source_rect(sprite.source_rect, size)
                else {
                    continue;
                };
                let key = PageKey {
                    material: binding.clone(),
                    source: sprite.image.id().raw(),
                    palette: sprite
                        .palette
                        .as_ref()
                        .map(|p| (p.palette.id().raw(), p.row)),
                    grain: [
                        rect.width,
                        rect.height,
                        rect.x % rect.width,
                        rect.y % rect.height,
                    ],
                    revision: [
                        assets.revision(&sprite.image).unwrap_or(0),
                        sprite
                            .palette
                            .as_ref()
                            .and_then(|p| assets.revision(&p.palette))
                            .unwrap_or(0),
                    ],
                };
                let page = match self.pages.entry(key.clone()) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let bytes = u64::from(size.x) * u64::from(size.y) * 4;
                        let Some(left) = budget.checked_sub(bytes) else {
                            exceeded = true;
                            continue;
                        };
                        // Validate and upload both source channels before allocating the output.
                        if !previous.contains_key(&key)
                            && batcher.surface_inputs(gpu, assets, sprite).is_none()
                        {
                            continue;
                        }
                        budget = left;
                        let page = if let Some(page) = previous.remove(&key) {
                            held -= page.bytes;
                            page
                        } else {
                            while held > left
                                && let Some((_, old)) = previous.pop_last()
                            {
                                held -= old.bytes;
                                batcher.invalidate_image(old.image.id().raw());
                            }
                            let image = assets.gpu_image_handle();
                            let view = batcher.surface_page(
                                gpu,
                                &image,
                                size,
                                (key.source, key.palette.map(|(id, _)| id)),
                            );
                            Page {
                                image,
                                view,
                                painted: BTreeSet::new(),
                                bytes,
                            }
                        };
                        e.insert(page)
                    }
                };
                if !page.painted.contains(&[rect.x, rect.y]) {
                    let Some((input, palette)) = batcher.surface_inputs(gpu, assets, sprite) else {
                        continue;
                    };
                    let encoder = encoder.get_or_insert_with(|| {
                        gpu.device.create_command_encoder(&Default::default())
                    });
                    super::shade::paint(
                        &gpu.device,
                        encoder,
                        layout,
                        program,
                        &binding.params,
                        rect,
                        sprite.palette.as_ref().map(|p| p.row),
                        [&input, &palette],
                        &page.view,
                    );
                    page.painted.insert([rect.x, rect.y]);
                    self.draws += 1;
                }
                let out = output.get_or_insert_with(|| sprites.to_vec());
                out[i].image = page.image.clone();
                out[i].palette = None;
            }
        }
        if let Some(encoder) = encoder {
            gpu.queue.submit(Some(encoder.finish()));
        }
        for page in previous.into_values() {
            batcher.invalidate_image(page.image.id().raw());
        }
        if exceeded && !self.warned_budget {
            log::warn!(
                "surface material atlas budget exceeded; remaining sprites draw their original art"
            );
        }
        self.warned_budget = exceeded;
        output
    }
}
