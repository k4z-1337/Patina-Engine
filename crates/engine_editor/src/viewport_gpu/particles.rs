//! Keep the game's particle pool, layer order and motion. Only the final
//! expansion into the viewport's existing quad batches happens here.
use super::{AtlasUv, ExternalProbe, WgpuViewportRenderer, atlas_uvs, imported};
use crate::state::LivePieRuntime;
use engine_render::particles::{ParticleBlend, ParticleTextures, visit_particles};
use glam::{Mat2, Vec2, Vec4};
use std::{collections::HashMap, path::Path, time::SystemTime};

impl WgpuViewportRenderer {
    pub(super) fn particle_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        root: &Path,
        file: &str,
    ) -> Option<String> {
        let scope = root.display().to_string();
        self.set_external_scope(&scope);
        // Particle paths are project-relative. Never perform the scene-relative
        // fallback or basename search used for LDtk and starter art.
        let key = format!("particle/{scope}::{file}");
        if self.external_needs_load(&key) {
            let read_at = SystemTime::now();
            let mut files = Vec::new();
            let loaded = match engine_sprite::project::export::particle_image(root, file) {
                Ok(image) => {
                    let limit = device.limits().max_texture_dimension_2d;
                    let path = root.join(file);
                    files.push((path.clone(), imported::stamp(&path)));
                    if !(1..=limit).contains(&image.width) || !(1..=limit).contains(&image.height) {
                        log::warn!(
                            "Particle texture {file} exceeds the GPU limit of {limit}px per side"
                        );
                        None
                    } else {
                        self.upload_external(device, queue, image, Vec2::ZERO, None)
                            .map(|mut texture| {
                                texture.rgba = Vec::new();
                                texture
                            })
                    }
                }
                Err(why) => {
                    log::warn!("Cannot draw particle image {file}: {why}");
                    None
                }
            };
            self.external_probes.insert(
                key.clone(),
                ExternalProbe {
                    settled: imported::settled(&files, read_at),
                    missing: files.is_empty(),
                    checked: std::time::Instant::now(),
                    files,
                },
            );
            self.external_textures.insert(key.clone(), loaded);
        }
        self.external_textures.get(&key)?.as_ref()?;
        Some(key)
    }

    pub(super) fn draw_live_particles<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        project_root: impl Fn() -> Option<&'a Path>,
        pie: &LivePieRuntime,
    ) {
        let app = &pie.session.app;
        let mut images = HashMap::new();
        if let Some(pages) = app.resources.get::<ParticleTextures>() {
            for (file, handle) in &pages.0 {
                let texture = project_root()
                    .and_then(|root| self.particle_texture(device, queue, root, file));
                images.insert(handle.id().raw(), texture);
            }
        }
        visit_particles(&app.render_world, |style, center, age| {
            let texture = match images.get(&style.image.id().raw()) {
                Some(Some(key)) => Some(key.as_str()),
                Some(None) => return, // The configured image is unavailable.
                None => None,         // Built-in white quad.
            };
            // Match the game's three size and colour keys, including packing
            // the colour stops to normalized 8-bit values before interpolation.
            let phase = (2. * age).clamp(0., 2.);
            let (i, t) = if phase <= 1. {
                (0, phase)
            } else {
                (1, phase - 1.)
            };
            let size = style.sizes[i].lerp(style.sizes[i + 1], t);
            let color = |j: usize| {
                Vec4::from_array(
                    style.colors[j]
                        .to_array()
                        .map(|c| (c.clamp(0., 1.) * 255.).round() / 255.),
                )
            };
            let tint = color(i).lerp(color(i + 1), t);
            self.push_particle(texture, center, size, tint.to_array(), style.blend);
        });
    }

    pub(super) fn push_particle(
        &mut self,
        texture: Option<&str>,
        center: Vec2,
        size: Vec2,
        tint: [f32; 4],
        blend: ParticleBlend,
    ) {
        if !center.is_finite() || !size.is_finite() || size.min_element() <= 0. || tint[3] <= 0. {
            return;
        }
        let uv = if let Some(key) = texture {
            let Some(Some(image)) = self.external_textures.get(key) else {
                return;
            };
            AtlasUv {
                min: [0.; 2],
                max: [1.; 2],
                px_size: [image.width, image.height],
            }
        } else {
            atlas_uvs::SOLID_WHITE
        };
        self.push_uv_shaped_with_atlas(texture, center - size * 0.5, size, uv, tint, 0.);
        if let Some(quad) = self.instances.last_mut() {
            // The game keeps subpixel positions and sizes, including small
            // particles approaching the end of their lifetime.
            quad.set_axes(Mat2::from_diagonal(size));
            if blend == ParticleBlend::Additive {
                quad.shape_flags[2] = 2.;
            }
        }
    }
}
