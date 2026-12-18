//! Surface materials (`engine.material2d` with a `surface` stage material) in the authoring
//! viewport, shaded by the game's own path: [`engine_render::material::SurfaceShader`] compiles
//! the material and paints each drawn frame into a page the size of its source image, as the
//! game's renderer does, and the quad then draws from that page.
//!
//! Studio keeps its sprite art in `Rgba8UnormSrgb` textures, while the game shades the art's
//! stored bytes (`Rgba8Unorm`). So the source is copied into a `Rgba8Unorm` texture, painted
//! into the shared page format, and the painted rectangle is copied into an `Rgba8UnormSrgb`
//! texture that the quad pipeline samples like any other art. Each copy keeps the bytes.
//!
//! Entity tilemaps shade every tile by default. A tile surface filter can select a subset
//! or target a painted layer's own tileset instead. Both use the same surface pages as
//! sprites. Post-stage materials belong to the scene's post chain.
use super::{AtlasUv, ExternalTextureGpu, Markers, ViewportStats, WgpuViewportRenderer};
use engine_render::SpriteRect;
use engine_render::material::{
    MaterialDef, MaterialInstance2d, SURFACE_PAGE_FORMAT, SurfaceParams, SurfaceProgram,
    SurfaceShader,
};
use engine_scene::material::project::{ProjectMaterial, validate_in_project};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

/// How often a material's files are looked at again for changes.
const RECHECK: Duration = Duration::from_millis(500);
/// Frames a page or source survives without being drawn.
const KEEP_FRAMES: u64 = 3;

/// A material loaded from the project and compiled for the viewport's device.
struct Program {
    /// The files read, with their modification times, to notice edits.
    files: Vec<(PathBuf, Option<SystemTime>)>,
    checked: Instant,
    /// Bumped on every reload, so pages painted by an older program are repainted.
    generation: u64,
    loaded: Result<(MaterialDef, Arc<SurfaceProgram>), String>,
}

/// Studio's art copied into the program's source format.
struct Source {
    /// The Studio texture it was copied from; a reload replaces that texture.
    from: wgpu::Texture,
    view: wgpu::TextureView,
    used: u64,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PageKey {
    material: String,
    generation: u64,
    params: SurfaceParams,
    /// The Studio texture drawn from: `None` for the built-in atlas.
    source: Option<String>,
}

struct Page {
    page: wgpu::Texture,
    view: wgpu::TextureView,
    /// The `external_textures` key the shaded quads draw from.
    display: String,
    painted: HashSet<[u32; 4]>,
    used: u64,
}

/// The viewport's surface materials: programs, source copies and shaded pages.
#[derive(Default)]
pub(super) struct Surfaces {
    shader: Option<SurfaceShader>,
    /// The project the programs were loaded from.
    root: PathBuf,
    programs: BTreeMap<String, Program>,
    sources: HashMap<Option<String>, Source>,
    pages: HashMap<PageKey, Page>,
    frame: u64,
    next_page: u64,
    /// Materials whose failure was already logged, so it is logged once.
    reported: HashSet<String>,
}

impl Program {
    fn load(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shader: &SurfaceShader,
        root: &Path,
        material: &str,
        generation: u64,
    ) -> Self {
        let mut files = vec![root.join(material)];
        let loaded = (|| {
            let document = ProjectMaterial::open(root, material)?;
            let def = document
                .definition()
                .ok_or_else(|| format!("{material} does not exist"))?
                .clone();
            files.push(root.join(&def.shader));
            validate_in_project(
                &MaterialInstance2d {
                    material: material.to_owned(),
                    overrides: BTreeMap::new(),
                },
                root,
            )?;
            let source = document
                .source()?
                .ok_or_else(|| format!("{material} has no shader"))?;
            let mut images = Vec::new();
            for texture in &def.textures {
                let path = root.join(&texture.path);
                files.push(path.clone());
                let (width, height, rgba8) =
                    super::decode_rgba_png(&path, device.limits().max_texture_dimension_2d)
                        .ok_or_else(|| format!("{}: cannot read {}", def.id, texture.path))?;
                images.push(engine_assets::ImageAsset {
                    width,
                    height,
                    rgba8,
                });
            }
            let backend = device.adapter_info().backend;
            let program = pollster::block_on(
                shader.compile(device, queue, backend, &def, &source, &images)?,
            )?;
            Ok((def, Arc::new(program)))
        })();
        Self {
            files: files.iter().map(|p| (p.clone(), modified(p))).collect(),
            checked: Instant::now(),
            generation,
            loaded,
        }
    }

    fn stale(&mut self) -> bool {
        if self.checked.elapsed() < RECHECK {
            return false;
        }
        self.checked = Instant::now();
        self.files.iter().any(|(p, t)| modified(p) != *t)
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The pixel rectangle of `texture` (`size`) that `uv` draws, whichever way it is flipped.
/// UVs are made by dividing whole pixels by the texture's size, so rounding recovers them.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to the texture's own u32 size before the cast"
)]
fn pixel_rect(uv: &AtlasUv, size: (u32, u32)) -> Option<[u32; 4]> {
    let edge = |a: f32, b: f32, side: u32| {
        let side = f64::from(side);
        let lo = (f64::from(a.min(b)) * side).round().clamp(0., side) as u32;
        let hi = (f64::from(a.max(b)) * side).round().clamp(0., side) as u32;
        (lo, hi)
    };
    let (x0, x1) = edge(uv.min[0], uv.max[0], size.0);
    let (y0, y1) = edge(uv.min[1], uv.max[1], size.1);
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
}

fn copy(
    encoder: &mut wgpu::CommandEncoder,
    from: &wgpu::Texture,
    to: &wgpu::Texture,
    [x, y, width, height]: [u32; 4],
) {
    let at = wgpu::Origin3d { x, y, z: 0 };
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: from,
            mip_level: 0,
            origin: at,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: to,
            mip_level: 0,
            origin: at,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// One frame's shading work, submitted before the viewport's own pass.
pub(super) struct Shading<'a> {
    encoder: Option<wgpu::CommandEncoder>,
    markers: Option<&'a Markers>,
    stats: ViewportStats,
}

impl Shading<'_> {
    /// A cached page alone issues no GPU work and needs no timestamps.
    fn encoder(&mut self, device: &wgpu::Device) -> &mut wgpu::CommandEncoder {
        self.encoder.get_or_insert_with(|| {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("patina_studio_surface_materials"),
            });
            if let Some(markers) = self.markers {
                markers.begin_surfaces(&mut encoder);
            }
            encoder
        })
    }
}

impl WgpuViewportRenderer {
    /// Starts a frame of surface shading.
    pub(super) fn begin_surfaces<'a>(&mut self, markers: Option<&'a Markers>) -> Shading<'a> {
        self.surfaces.frame += 1;
        Shading {
            encoder: None,
            markers,
            stats: ViewportStats::new(),
        }
    }

    /// Submits the frame's shading and forgets pages and sources no longer drawn.
    pub(super) fn finish_surfaces(
        &mut self,
        queue: &wgpu::Queue,
        mut shading: Shading<'_>,
    ) -> ViewportStats {
        if let Some(mut encoder) = shading.encoder {
            if let Some(markers) = shading.markers {
                markers.end_surfaces(&mut encoder);
            }
            queue.submit(Some(encoder.finish()));
            shading.stats.surface_submission = true;
        }
        let frame = self.surfaces.frame;
        let textures = &mut self.external_textures;
        self.surfaces.pages.retain(|_, page| {
            let keep = frame - page.used < KEEP_FRAMES;
            if !keep {
                textures.remove(&page.display);
            }
            keep
        });
        self.surfaces
            .sources
            .retain(|_, source| frame - source.used < KEEP_FRAMES);
        shading.stats
    }

    /// The `external_textures` key to draw `uv` of `atlas_key` (`None`: the built-in atlas)
    /// from, shaded with `instance`'s surface material, or `None` to draw the art unshaded:
    /// the material is missing, fails to load or compile, is not a surface material, or the
    /// art is not loaded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn shade_quad(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shading: &mut Shading<'_>,
        root: &Path,
        instance: &MaterialInstance2d,
        atlas_key: Option<&str>,
        uv: &AtlasUv,
    ) -> Option<String> {
        let frame = self.surfaces.frame;
        if self.surfaces.root != root {
            // Another project: nothing loaded from the last one applies.
            for page in self.surfaces.pages.values() {
                self.external_textures.remove(&page.display);
            }
            self.surfaces.pages.clear();
            self.surfaces.sources.clear();
            self.surfaces.programs.clear();
            self.surfaces.reported.clear();
            root.clone_into(&mut self.surfaces.root);
        }
        let shader = self
            .surfaces
            .shader
            .get_or_insert_with(|| SurfaceShader::new(device));
        let known = self
            .surfaces
            .programs
            .get_mut(&instance.material)
            .map(|p| (p.stale(), p.generation));
        let program = match known {
            Some((false, _)) => self.surfaces.programs.get_mut(&instance.material)?,
            known => {
                let generation = known.map_or(0, |(_, g)| g + 1);
                let program =
                    Program::load(device, queue, shader, root, &instance.material, generation);
                self.surfaces.reported.remove(&instance.material);
                self.surfaces
                    .programs
                    .insert(instance.material.clone(), program);
                self.surfaces.programs.get_mut(&instance.material)?
            }
        };
        let generation = program.generation;
        let (def, compiled) = match &program.loaded {
            Ok((def, compiled)) => (def, Arc::clone(compiled)),
            Err(error) => {
                if self.surfaces.reported.insert(instance.material.clone()) {
                    log::warn!(
                        "Studio viewport draws {} unshaded: {error}",
                        instance.material
                    );
                }
                return None;
            }
        };
        let params = SurfaceParams::new(def, &instance.overrides).ok()?;

        // The art, and its copy in the program's source format.
        let (from, size) = match atlas_key {
            None => (&self.atlas_texture, (super::ATLAS_W, super::ATLAS_H)),
            Some(key) => {
                let texture = self.external_textures.get(key)?.as_ref()?;
                (&texture.texture, (texture.width, texture.height))
            }
        };
        let rect = pixel_rect(uv, size)?;
        let key = atlas_key.map(str::to_owned);
        let fresh = self
            .surfaces
            .sources
            .get(&key)
            .is_none_or(|s| s.from != *from);
        if fresh {
            let texels = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("patina_studio_surface_source"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SURFACE_PAGE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            copy(
                shading.encoder(device),
                from,
                &texels,
                [0, 0, size.0, size.1],
            );
            let view = texels.create_view(&wgpu::TextureViewDescriptor::default());
            self.surfaces.sources.insert(
                key.clone(),
                Source {
                    from: from.clone(),
                    view,
                    used: frame,
                },
            );
            // Pages painted from the old art are painted again.
            let textures = &mut self.external_textures;
            self.surfaces.pages.retain(|k, page| {
                let keep = k.source != key;
                if !keep {
                    textures.remove(&page.display);
                }
                keep
            });
        }
        let source = self.surfaces.sources.get_mut(&key)?;
        source.used = frame;

        let page_key = PageKey {
            material: instance.material.clone(),
            generation,
            params,
            source: key,
        };
        if !self.surfaces.pages.contains_key(&page_key) {
            let page = SurfaceShader::page(device, glam::UVec2::new(size.0, size.1));
            let view = page.create_view(&wgpu::TextureViewDescriptor::default());
            let shown = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("patina_studio_surface_page"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.surfaces.next_page += 1;
            let display = format!("surface::{}", self.surfaces.next_page);
            let bind_group = self.texture_bind_group(device, &shown);
            self.external_textures.insert(
                display.clone(),
                Some(ExternalTextureGpu {
                    texture: shown,
                    bind_group,
                    width: size.0,
                    height: size.1,
                    rgba: Vec::new(),
                    visible_foot_pivot: glam::Vec2::ZERO,
                    aseprite: None,
                }),
            );
            self.surfaces.pages.insert(
                page_key.clone(),
                Page {
                    page,
                    view,
                    display,
                    painted: HashSet::new(),
                    used: frame,
                },
            );
        }
        let page = self.surfaces.pages.get_mut(&page_key)?;
        page.used = frame;
        if page.painted.insert(rect) {
            let [x, y, width, height] = rect;
            let source = &self.surfaces.sources[&page_key.source];
            self.surfaces.shader.as_ref()?.paint(
                device,
                shading.encoder(device),
                &compiled,
                &params,
                SpriteRect {
                    x,
                    y,
                    width,
                    height,
                },
                None,
                [&source.view, &source.view],
                &page.view,
            );
            shading.stats.draw(1);
            let shown = &self.external_textures.get(&page.display)?.as_ref()?.texture;
            copy(shading.encoder(device), &page.page, shown, rect);
        }
        Some(page.display.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quads_pixel_rect_comes_back_from_its_uvs_flipped_or_not() {
        // Pixels 96..112 by 32..64 of a 512 x 256 page.
        let (lo, hi) = ([96. / 512., 32. / 256.], [112. / 512., 64. / 256.]);
        let plain = AtlasUv {
            min: lo,
            max: hi,
            px_size: [16, 32],
        };
        let flipped = AtlasUv {
            min: [hi[0], lo[1]],
            max: [lo[0], hi[1]],
            px_size: [16, 32],
        };
        let empty = AtlasUv {
            min: lo,
            max: [lo[0], hi[1]],
            px_size: [0, 32],
        };
        assert_eq!(pixel_rect(&plain, (512, 256)), Some([96, 32, 16, 32]));
        assert_eq!(pixel_rect(&flipped, (512, 256)), Some([96, 32, 16, 32]));
        assert_eq!(pixel_rect(&empty, (512, 256)), None);
    }
}
