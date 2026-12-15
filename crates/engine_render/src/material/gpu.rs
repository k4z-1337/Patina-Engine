use super::{MaterialDef, MaterialLibrary};
use crate::{
    GpuContext, PostTarget, post::fullscreen_pipeline, post_registry::CustomProgram,
    sprite_batch::upload_texture_on,
};
use engine_assets::ImageAsset;
use engine_material::Blend;
use glam::UVec2;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// Keep a replaced surface only as long as an already-extracted draw still needs
/// its old parameter layout. The next extraction uses the newly installed revision.
#[derive(Default)]
pub(crate) struct SurfacePrograms {
    current: HashMap<String, (u64, CustomProgram)>,
    replaced: HashMap<String, (u64, CustomProgram)>,
}
impl SurfacePrograms {
    pub(crate) fn get(&self, name: &str, revision: u64) -> Option<&CustomProgram> {
        [self.current.get(name), self.replaced.get(name)]
            .into_iter()
            .flatten()
            .find_map(|(v, p)| (*v == revision).then_some(p))
    }
    pub(crate) fn finish_install(&mut self, active: Option<&super::ExtractedSurfaces>) {
        self.replaced
            .retain(|name, (revision, _)| active.is_some_and(|s| s.uses(name, *revision)));
    }
    fn install(&mut self, name: String, revision: u64, program: CustomProgram) {
        if let Some(old) = self.current.insert(name.clone(), (revision, program)) {
            self.replaced.insert(name, old);
        }
    }
    fn remove(&mut self, name: &str) {
        self.current.remove(name);
        self.replaced.remove(name);
    }
}

struct Completion {
    id: String,
    revision: u64,
    result: Result<CustomProgram, String>,
}
#[derive(Default)]
pub(crate) struct PipelineUpdates {
    seen: HashMap<String, u64>,
    complete: Arc<Mutex<Vec<Completion>>>,
}

impl PipelineUpdates {
    pub(crate) fn update(
        &mut self,
        gpu: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        surface_layout: &wgpu::BindGroupLayout,
        programs: &mut HashMap<String, CustomProgram>,
        surfaces: &mut SurfacePrograms,
        lib: &MaterialLibrary,
    ) {
        self.seen.retain(|id, _| {
            if lib.requests.contains_key(id) {
                return true;
            }
            let name = format!("material/{id}");
            programs.remove(&name);
            surfaces.remove(&name);
            false
        });
        for (id, req) in &lib.requests {
            if self.seen.get(id) == Some(&req.revision) {
                continue;
            }
            self.seen.insert(id.clone(), req.revision);
            lib.reports.lock().unwrap().builds += 1;
            let ready = Arc::clone(&self.complete);
            let id = id.clone();
            let revision = req.revision;
            let group = if req.def.stage == engine_material::Stage::Surface {
                surface_layout
            } else {
                layout
            };
            let result = compile(
                &gpu.device,
                &gpu.queue,
                gpu.backend(),
                group,
                &req.def,
                &req.source,
                &req.images,
            );
            let finish = async move {
                let result = match result {
                    Ok(f) => f.await,
                    Err(e) => Err(e),
                };
                ready.lock().unwrap().push(Completion {
                    id,
                    revision,
                    result,
                });
            };
            #[cfg(not(target_family = "wasm"))]
            pollster::block_on(finish);
            #[cfg(target_family = "wasm")]
            wasm_bindgen_futures::spawn_local(finish);
        }
        for done in self.complete.lock().unwrap().drain(..) {
            let Some(req) = lib
                .requests
                .get(&done.id)
                .filter(|r| r.revision == done.revision)
            else {
                continue;
            };
            let mut reports = lib.reports.lock().unwrap();
            let receipt = reports.entries.entry(done.id.clone()).or_default();
            match done.result {
                Ok(program) => {
                    let name = format!("material/{}", done.id);
                    if req.def.stage == engine_material::Stage::Surface {
                        programs.remove(&name);
                        surfaces.install(name, req.revision, program);
                    } else {
                        surfaces.remove(&name);
                        programs.insert(name, program);
                    }
                    receipt.generation = req.revision;
                    receipt.installed = Some(req.def.clone());
                    receipt.error = None;
                }
                Err(e) => {
                    log::warn!("{e}");
                    receipt.error = Some(e);
                }
            }
        }
    }
}

/// Compiles material `def` with its WGSL hook `source` and textures `images` against `layout`,
/// validating the hook for `backend`. Shared by the game's library and [`super::SurfaceShader`].
pub(super) fn compile(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    backend: wgpu::Backend,
    layout: &wgpu::BindGroupLayout,
    def: &MaterialDef,
    source: &str,
    images: &[ImageAsset],
) -> Result<impl Future<Output = Result<CustomProgram, String>> + use<>, String> {
    if backend == wgpu::Backend::Gl {
        def.validate_webgl2_hook(source)?;
    } else {
        def.validate_hook(source)?;
    }
    let source = def.compose(source)?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&def.id),
        source: wgpu::ShaderSource::Wgsl(source.wgsl.into()),
    });
    let mut textures = Vec::new();
    for (t, img) in def.textures.iter().zip(images) {
        textures.push(
            upload_texture_on(
                device,
                queue,
                &t.name,
                UVec2::new(img.width, img.height),
                wgpu::TextureFormat::Rgba8Unorm,
                &img.rgba8,
            )
            .ok_or_else(|| format!("{}: invalid texture {}", def.id, t.name))?,
        );
    }
    let entries: Vec<_> = textures
        .iter()
        .enumerate()
        .map(|(i, _)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        })
        .collect();
    let image_layout = (!entries.is_empty()).then(|| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&def.id),
            entries: &entries,
        })
    });
    let group = image_layout.as_ref().map(|layout| {
        let images: Vec<_> = textures
            .iter()
            .enumerate()
            .map(|(i, t)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::TextureView(&t.view),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&def.id),
            layout,
            entries: &images,
        })
    });
    let layouts = [Some(layout), image_layout.as_ref()];
    let blend = match def.blend {
        Blend::Replace => None,
        Blend::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
        Blend::Add => Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        }),
    };
    let pipeline = fullscreen_pipeline(
        device,
        &def.id,
        &module,
        &layouts[..1 + usize::from(group.is_some())],
        "fs_material",
        PostTarget::FORMAT,
        if def.stage == engine_material::Stage::Surface {
            None
        } else {
            blend
        },
    );
    let validation = scope.pop();
    let name = format!("{} ({})", def.id, def.shader);
    Ok(async move {
        if let Some(error) = validation.await {
            return Err(format!("{name}: {error}"));
        }
        Ok(CustomProgram {
            pipeline,
            textures: group,
        })
    })
}
